import os
import socket

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from hjepa import config as C
from hjepa.data import ClipDataset, save_source, to_device
from hjepa.envs import fourroom as fr
from hjepa.hierarchy import HJEPA, frames_per_level, min_clip_env_steps
from hjepa.planner import Planner
from hjepa.sigreg import SIGReg

TINY = ["img=32", "encoder.patch=8", "encoder.depth=1", "encoder.proj_hidden=64", "predictor.depth=1",
        "upper.predictor.depth=1", "sigreg.proj=64", "train.batch=8"]


def test_clip_layout_matches_table3():
    assert [frames_per_level(L)[0] for L in (1, 2, 3, 4)] == [4, 7, 13, 25]
    assert [min_clip_env_steps(L) for L in (1, 2, 3, 4)] == [16, 31, 61, 121]
    assert frames_per_level(4) == [25, 13, 7, 4]


def test_sigreg_gaussian_floor_and_collapse():
    torch.manual_seed(0)
    sg = SIGReg(num_proj=256)
    gauss = float(sg(torch.randn(256, 32)))
    collapsed = float(sg(torch.zeros(256, 32) + 0.01 * torch.randn(256, 32)))
    assert 0.7 < gauss < 1.8, gauss          # the paper's floor on target data is 1.04-1.37
    assert collapsed > 20 * gauss


def _shard_worker(rank, world, port, z, q):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    n = len(z) // world
    local = z[rank * n:(rank + 1) * n].clone().requires_grad_(True)
    stat = SIGReg(num_proj=64)(local, seed=7)
    stat.backward()
    q.put((rank, float(stat), local.grad))
    dist.destroy_process_group()


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


@pytest.mark.parametrize("world", [2])
def test_sigreg_is_invariant_to_sharding(world):
    """Table 11: the all-reduced ECF gives the same statistic however a batch is sharded."""
    torch.manual_seed(0)
    z = torch.randn(256, 32, dtype=torch.float64).float()
    full = z.clone().requires_grad_(True)
    ref = SIGReg(num_proj=64)(full, seed=7)
    ref.backward()
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    port = _free_port()
    ps = [ctx.Process(target=_shard_worker, args=(r, world, port, z, q)) for r in range(world)]
    [p.start() for p in ps]
    res = sorted(q.get(timeout=120) for _ in ps)
    [p.join() for p in ps]
    for _, stat, _ in res:
        assert abs(stat - float(ref)) < 1e-4
    # Under DDP each rank's gradient is averaged over ranks: (1/W) sum_r grad_r == full-batch gradient.
    grad = torch.cat([g for _, _, g in res]) / world
    assert torch.allclose(grad, full.grad, atol=1e-5)


def _tiny_data(tmp_path, episodes=8, steps=120):
    d = fr.collect(episodes, steps, seed=0)
    d["probe_ego"] = d["states"][:, :2]
    for name in ("fourroom_train", "fourroom_val", "fourroom_probe"):
        save_source(str(tmp_path / name), d, {"env": "fourroom"})
    return str(tmp_path)


def test_clip_dataset_counts(tmp_path):
    root = _tiny_data(tmp_path, episodes=3, steps=100)
    for L in (1, 2, 3):
        n1 = frames_per_level(L)[0]
        ds = ClipDataset([os.path.join(root, "fourroom_train")], n1, 5)
        assert len(ds) == 3 * (100 - 5 * n1 + 1)
        item = ds[len(ds) - 1]
        assert item["states"].shape == (n1, 4) and item["actions"].shape == (n1 - 1, 10)


def test_fourroom_respects_walls():
    d = fr.collect(64, 300, seed=3)
    doors = d["doors"].astype(bool)
    assert not fr.solid(d["states"][:, :2].astype(float), doors).any()
    assert not fr.solid(d["states"][:, 2:].astype(float), doors).any()
    assert ((~doors[::300]).sum(1) <= 1).all()  # rooms always connected


@pytest.mark.parametrize("model,levels", [("lewm", 1), ("hjepa", 3), ("hwm", 2)])
def test_end_to_end_gradients(tmp_path, model, levels):
    root = _tiny_data(tmp_path)
    cfg = C.load("fourroom", model, levels, TINY)
    m = HJEPA(cfg)
    ds = ClipDataset([os.path.join(root, "fourroom_train")], m.n[0], 5)
    batch = to_device(torch.utils.data.default_collate([ds[i] for i in range(8)]), "cpu", cfg["img"])
    loss, logs = m(batch, step=0)
    loss.backward()
    assert all(f"l{l}/pred" in logs for l in range(1, levels + 1))
    # Upper-level objectives reach the level-1 encoder: no stop-gradient between levels.
    if levels > 1:
        m.zero_grad()
        m.level_loss(levels - 1, *_upper_stream(m, batch), step=0)["loss"].backward()
        assert m.enc[0].vit.patch.weight.grad.abs().sum() > 0
    if model == "hwm":
        assert m.dims == [cfg["latent_dim"]] * levels


def _upper_stream(m, batch):
    z = m.encode_frames(batch["pixels"], None, list(range(m.n[0])))
    a = m.act[0](batch["actions"])
    for l in range(1, m.levels):
        z, a = m.enc[l](z[:, ::m.stride]), m.act[l](a)
    return z, a, a


def test_planner_reduces_cost(tmp_path):
    root = _tiny_data(tmp_path)
    cfg = C.load("fourroom", "hjepa", 2, TINY)
    m = HJEPA(cfg)
    ds = ClipDataset([os.path.join(root, "fourroom_train")], m.n[0], 5)
    m.train()
    for i in range(3):  # fill the macro-action bank
        m(to_device(torch.utils.data.default_collate([ds[j] for j in range(i * 8, i * 8 + 8)]), "cpu", cfg["img"]))
    # adaLN layers start at zero, so an untrained predictor ignores actions; give them the small
    # random weights training would, so there is an action gradient to follow.
    torch.manual_seed(0)
    for pred in m.pred:
        for blk in pred.blocks:
            torch.nn.init.normal_(blk.ada[1].weight, std=0.05)
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    pc = C.plan_cfg(cfg)
    pc.update(samples=[16, 16], iters=30, patience=100)
    pl = Planner(m, pc, "cpu")
    z0, g = torch.randn(cfg["latent_dim"]), torch.randn(cfg["latent_dim"])
    gen = torch.Generator().manual_seed(0)
    cost = lambda zs, x: ((zs[:, -1] - g) ** 2).sum(-1)
    x0 = pl.init(0, 16, 4, torch.Generator().manual_seed(0))
    start = float(cost(pl.rollout(0, z0, x0), x0).min())
    _, _, best = pl.solve(0, z0, 4, cost, gen)
    assert best < start
    # A hierarchical call returns level-1 actions of the configured level-1 horizon.
    acts = pl.plan([z0, m.enc[1](z0)], [g, m.enc[1](g)], [2, 4], gen)
    assert acts.shape == (2, m.prim_dim)
