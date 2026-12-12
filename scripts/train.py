"""Train LeWM / H-JEPA / HWM end to end (paper §2.1, §C.1).

  python scripts/train.py --env fourroom --model hjepa --levels 3 --seed 42 --out logs/runs/x
  torchrun --nproc_per_node 4 scripts/train.py ...      # data parallel, SIGReg synchronised (§K.3)

AdamW (weight decay 1e-3), 1% linear warm-up then cosine decay, gradient clipping at 1.0 per
level, bfloat16 autocast. Peak learning rate 5e-5 for level 1 and 1e-5 for every upper level.
Resumes from <out>/last.pt, so a requeued Slurm job continues where it stopped.
"""
import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, DistributedSampler, RandomSampler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hjepa import config as C  # noqa: E402
from hjepa.data import ClipDataset, to_device  # noqa: E402
from hjepa.hierarchy import HJEPA  # noqa: E402


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--env", required=True)
    p.add_argument("--model", default="hjepa", choices=list(C.VARIANTS))
    p.add_argument("--levels", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", required=True)
    p.add_argument("--data_dir", default=os.environ.get("HJEPA_DATA", "data"))
    p.add_argument("--max_steps", type=int, default=None, help="stop early (smoke tests)")
    p.add_argument("--log_every", type=int, default=50)
    p.add_argument("--set", nargs="*", default=[], help="config overrides, e.g. train.batch=32")
    return p.parse_args()


def main():
    args = parse()
    ddp = int(os.environ.get("WORLD_SIZE", "1")) > 1
    if ddp:
        dist.init_process_group("nccl")
        rank, world = dist.get_rank(), dist.get_world_size()
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    else:
        rank, world = 0, 1
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    main_proc = rank == 0

    cfg = C.load(args.env, args.model, args.levels, args.set)
    cfg["seed"] = args.seed
    random.seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    torch.manual_seed(args.seed)

    model = HJEPA(cfg).to(dev)
    n1 = model.n[0]
    tr = cfg["train"]
    paths = [os.path.join(args.data_dir, p) for p in cfg["data"]["train"]]
    ds = ClipDataset(paths, n1, cfg["frameskip"], cfg["data"].get("max_transitions"))
    model.act_mean.copy_(torch.from_numpy(ds.act_mean))
    model.act_std.copy_(torch.from_numpy(ds.act_std))
    val = ClipDataset([os.path.join(args.data_dir, cfg["data"]["val"])], n1, cfg["frameskip"],
                      act_mean=ds.act_mean, act_std=ds.act_std)
    per_rank = tr["batch"] // world
    sampler = DistributedSampler(ds, seed=args.seed, drop_last=True) if ddp else RandomSampler(ds)
    dl = DataLoader(ds, per_rank, sampler=sampler, num_workers=tr.get("workers", 8), drop_last=True,
                    pin_memory=dev.type == "cuda", persistent_workers=tr.get("workers", 8) > 0)
    steps_per_epoch = len(dl)
    total = tr["epochs"] * steps_per_epoch
    if args.max_steps:
        total = min(total, args.max_steps)

    groups = [{"params": model.level_params(0), "lr": tr["lr"]}]
    for l in range(1, model.levels):
        groups.append({"params": model.level_params(l), "lr": tr["lr_upper"]})
    opt = torch.optim.AdamW(groups, weight_decay=tr["weight_decay"])
    warm = max(1, int(tr["warmup"] * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))

    os.makedirs(args.out, exist_ok=True)
    step, epoch = 0, 0
    ck = os.path.join(args.out, "last.pt")
    if os.path.exists(ck):
        st = torch.load(ck, map_location=dev, weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        step, epoch = st["step"], st["epoch"]
        if main_proc:
            print(f"resumed from {ck} at step {step} (epoch {epoch})")
    net = torch.nn.parallel.DistributedDataParallel(model, find_unused_parameters=True) if ddp else model

    if main_proc:
        with open(os.path.join(args.out, "config.json"), "w") as f:
            json.dump(cfg, f, indent=2)
        n_params = sum(p.numel() for p in model.parameters())
        print(f"{args.model} L={model.levels}: {n_params / 1e6:.1f}M params, {len(ds):,} clips/epoch "
              f"({n1} level-1 frames each), {steps_per_epoch} steps/epoch, {total} steps total")
    log = open(os.path.join(args.out, "train.jsonl"), "a") if main_proc else None
    amp = dict(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda")
    t0, done = time.time(), step >= total

    def save(name):
        if main_proc:
            st = {"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                  "step": step, "epoch": epoch, "cfg": cfg}
            torch.save(st, os.path.join(args.out, name + ".tmp"))
            os.replace(os.path.join(args.out, name + ".tmp"), os.path.join(args.out, name))

    while not done:
        if ddp:
            sampler.set_epoch(epoch)
        skip = step - epoch * steps_per_epoch  # resume mid-epoch: skip what was already seen
        for i, batch in enumerate(dl):
            if i < skip:
                continue
            batch = to_device(batch, dev, cfg["img"])
            net.train()
            with torch.autocast(**amp):
                loss, logs = net(batch, step=step)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            for l in range(model.levels):
                torch.nn.utils.clip_grad_norm_(model.level_params(l), tr["clip"])
            opt.step()
            sched.step()
            step += 1
            if main_proc and (step % args.log_every == 0 or step == 1):
                rec = {k: float(v) for k, v in logs.items()}
                rec.update(step=step, epoch=epoch, lr=sched.get_last_lr()[0], sec=round(time.time() - t0, 1))
                log.write(json.dumps(rec) + "\n")
                log.flush()
                print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()), flush=True)
            if step % 2000 == 0:
                save("last.pt")
            if step >= total:
                done = True
                break
        else:
            epoch += 1
            if main_proc:
                v = validate(model, val, dev, cfg, amp)
                v.update(step=step, epoch=epoch, split="val")
                log.write(json.dumps(v) + "\n")
                log.flush()
                print("val", v, flush=True)
            save("last.pt")
            if epoch >= tr["epochs"]:
                done = True
    save("last.pt")
    save("final.pt")
    if main_proc:
        print(f"done: {step} steps in {(time.time() - t0) / 3600:.2f} h -> {args.out}/final.pt")
    if ddp:
        dist.destroy_process_group()


@torch.no_grad()
def validate(model, val, dev, cfg, amp, batches=20):
    model.eval()
    dl = DataLoader(val, cfg["train"]["batch"], sampler=RandomSampler(val, num_samples=batches * cfg["train"]["batch"]),
                    num_workers=2, drop_last=True)
    sums, n = {}, 0
    for batch in dl:
        with torch.autocast(**amp):
            _, logs = model(to_device(batch, dev, cfg["img"]))
        for k, v in logs.items():
            sums[k] = sums.get(k, 0.0) + float(v)
        n += 1
    return {k: v / max(n, 1) for k, v in sums.items()}


if __name__ == "__main__":
    main()
