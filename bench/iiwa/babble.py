"""Motor-babbling data for the iiwa 14 pushing env, in the HDF5 layout the authors' H-JEPA code trains on.

    MUJOCO_GL=egl python bench/iiwa/babble.py --out_dir $HJEPA_HOME --episodes 5000 --val 200 --workers 8

Each episode starts from a random cube pose and a random tip position, then the arm babbles for 200
steps (10 s): the tip heads for a random waypoint at a random speed, with smoothly varying random
velocity added on top, and moves on to the next waypoint when it gets there or after 10-35 steps.
No waypoint is a cube goal, and nothing in the data says where the cube should go. Pure random motion
would almost never touch a 5 cm cube in this workspace, so the waypoints are drawn as follows:
  50%  a push: behind the cube, down to cube height, then 3-12 cm through it. The push direction is
       along the tip-to-cube line (40%) or towards a random point of the cube region (60%), which
       keeps the cube inside the arm's reach over a long episode,
  20%  near the cube in a random direction, low,
  30%  anywhere in the workspace, at any height.
The report (<name>_report.json) gives how often the cube moved, so the data's coverage is visible.

Writes <name>_train.h5 (first --episodes) and <name>_val.h5 (next --val): flat per-frame columns plus
ep_len / ep_offset, pixels as 224x224x3 uint8 (Blosc zstd), as in LeWM's Cube release:
  pixels, action (3: tip dx, dy, dz in [-1, 1], taken after the frame), observation (24: joint pos 7,
  joint vel 7, tip pos 3, cube pos 3, cube quat 4), proprio (tip pos 3), qpos (14), qvel (13),
  privileged_block_0_{pos,quat,yaw}, step_idx.
"""
import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

T_DEFAULT = 200
_env = None


def _init_worker():
    global _env
    from bench.iiwa.env import IiwaPushEnv
    _env = IiwaPushEnv(terminate_at_goal=False)


def new_waypoints(rng, tip, cube):
    """The next waypoint(s) for the tip: a 3-point push, a point near the cube, or anywhere."""
    from bench.iiwa.env import CUBE_HALF, OBJECT_BOUNDS, TIP_BOUNDS, clip_tip
    low = TIP_BOUNDS[0, 2]
    r = rng.random()
    if r < 0.5:
        if rng.random() < 0.4:
            d = cube[:2] - tip[:2]
        else:
            d = rng.uniform(*OBJECT_BOUNDS) - cube[:2]
        d = d / (np.linalg.norm(d) + 1e-6)
        behind = cube[:2] - d * rng.uniform(0.05, 0.08)
        past = cube[:2] + d * rng.uniform(0.03, 0.12) + rng.normal(0, 0.01, 2)
        z = rng.uniform(low, CUBE_HALF + 0.01)
        pts = [[*behind, rng.uniform(0.06, 0.10)], [*behind, z], [*past, z]]
    elif r < 0.7:
        ang = rng.uniform(-math.pi, math.pi)
        xy = cube[:2] + rng.uniform(0.04, 0.12) * np.array([math.cos(ang), math.sin(ang)])
        pts = [[xy[0], xy[1], rng.uniform(low, 0.08)]]
    else:
        pts = [rng.uniform(TIP_BOUNDS[0], TIP_BOUNDS[1])]
    return [clip_tip(p) for p in pts]


def babble_episode(seed, steps=T_DEFAULT):
    """One babbling episode; returns per-frame arrays (frames 0..steps-1, action t taken after frame t)."""
    env, rng = _env, np.random.default_rng(seed)
    env.reset(seed=int(seed))
    cols = {k: [] for k in ("pixels", "action", "observation", "proprio", "qpos", "qvel",
                            "privileged_block_0_pos", "privileged_block_0_quat", "privileged_block_0_yaw")}
    v = np.zeros(3)
    queue, speed, t_next = [], 0.5, 0
    for t in range(steps):
        info = env.compute_ob_info()
        tip, cube = info["proprio/tip_pos"], info["privileged/block_0_pos"]
        if queue and np.linalg.norm(queue[0] - tip) < 0.01:
            queue.pop(0)                       # reached: on to the next waypoint of a push
        if not queue or t >= t_next:
            queue = new_waypoints(rng, tip, cube)
            speed, t_next = rng.uniform(0.25, 1.0), t + int(rng.integers(10, 36)) * len(queue)
        d = queue[0] - tip
        dist = np.linalg.norm(d)
        v = 0.8 * v + 0.2 * rng.normal(0, 1, 3) * np.array([1.0, 1.0, 0.5])
        a = np.clip(speed * d / (dist + 1e-9) * min(1.0, dist / 0.04) + 0.35 * v, -1, 1).astype(np.float32)

        pos, quat = info["privileged/block_0_pos"], info["privileged/block_0_quat"]
        cols["pixels"].append(env.render())
        cols["action"].append(a)
        cols["observation"].append(env.compute_observation())
        cols["proprio"].append(tip.astype(np.float32))
        cols["qpos"].append(env._data.qpos.copy())
        cols["qvel"].append(env._data.qvel.copy())
        cols["privileged_block_0_pos"].append(pos)
        cols["privileged_block_0_quat"].append(quat)
        cols["privileged_block_0_yaw"].append(info["privileged/block_0_yaw"])
        env.step(a)
    out = {k: np.stack(v_) for k, v_ in cols.items()}
    out["step_idx"] = np.arange(steps, dtype=np.int64)
    return out


def babble_to_file(job):
    """Worker entry: run one episode, save it next to the output (no 30 MB episodes through pipes)."""
    seed, tmp_dir, steps = job
    path = os.path.join(tmp_dir, f"{seed}.npz")
    np.savez(path, **babble_episode(seed, steps))
    return path


def _load(path):
    with np.load(path) as z:
        ep = {k: z[k] for k in z.files}
    os.remove(path)
    return ep


def produce(pool, jobs, block):
    """Episode files in order, at most `block` ahead of the writer (imap alone has no backpressure, and
    unwritten episodes are 30 MB each on disk)."""
    for i in range(0, len(jobs), block):
        yield from pool.imap(babble_to_file, jobs[i:i + block], chunksize=1)


def write_h5(path, episodes_iter, n, steps):
    import h5py
    import hdf5plugin
    stats = {"episodes": 0, "frames": 0, "moving_frames": 0, "net_move_cm": [], "path_cm": []}
    with h5py.File(path + ".tmp", "w") as f:
        ds = {}
        for i, ep_path in enumerate(episodes_iter):
            ep = _load(ep_path)
            if not ds:
                for k, v in ep.items():
                    kw = dict(chunks=(1,) + v.shape[1:], **hdf5plugin.Blosc(cname="zstd", clevel=5,
                              shuffle=hdf5plugin.Blosc.SHUFFLE)) if k == "pixels" else {}
                    ds[k] = f.create_dataset(k, shape=(n * steps,) + v.shape[1:], dtype=v.dtype, **kw)
            o = i * steps
            for k, v in ep.items():
                ds[k][o:o + steps] = v
            c = ep["privileged_block_0_pos"][:, :2]
            step_move = np.linalg.norm(np.diff(c, axis=0), axis=1)
            stats["episodes"] += 1
            stats["frames"] += steps
            stats["moving_frames"] += int((step_move > 0.002).sum())
            stats["net_move_cm"].append(100 * float(np.linalg.norm(c[-1] - c[0])))
            stats["path_cm"].append(100 * float(step_move.sum()))
            if (i + 1) % 100 == 0:
                print(f"  {os.path.basename(path)}: {i + 1}/{n} episodes", flush=True)
        f.create_dataset("ep_len", data=np.full(n, steps, dtype=np.int64))
        f.create_dataset("ep_offset", data=np.arange(n, dtype=np.int64) * steps)
    os.replace(path + ".tmp", path)
    net, pth = np.array(stats.pop("net_move_cm")), np.array(stats.pop("path_cm"))
    stats.update({
        "frames_cube_moving_pct": 100 * stats["moving_frames"] / max(stats["frames"], 1),
        "episode_cube_net_move_cm": {"mean": float(net.mean()), "median": float(np.median(net)),
                                     "pct_over_3cm": float(100 * (net > 3).mean()),
                                     "pct_over_10cm": float(100 * (net > 10).mean())},
        "episode_cube_path_cm_mean": float(pth.mean()),
    })
    return stats


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", required=True)
    p.add_argument("--name", default="iiwa_push_babble")
    p.add_argument("--episodes", type=int, default=5000, help="training episodes")
    p.add_argument("--val", type=int, default=200, help="validation episodes (after the training ones)")
    p.add_argument("--steps", type=int, default=T_DEFAULT)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    t0, report = time.time(), {"args": vars(a)}
    seeds = np.random.default_rng(a.seed).integers(0, 2 ** 31 - 1, a.episodes + a.val)
    ctx = mp.get_context("spawn")
    with ctx.Pool(a.workers, initializer=_init_worker) as pool:
        for split, s in (("train", seeds[:a.episodes]), ("val", seeds[a.episodes:])):
            if len(s) == 0:
                continue
            path = os.path.join(a.out_dir, f"{a.name}_{split}.h5")
            tmp_dir = os.path.join(a.out_dir, f".{a.name}_{split}_episodes")
            os.makedirs(tmp_dir, exist_ok=True)
            it = produce(pool, [(int(x), tmp_dir, a.steps) for x in s], block=8 * a.workers)
            report[split] = write_h5(path, it, len(s), a.steps)
            os.rmdir(tmp_dir)
            print(f"{split}: {json.dumps(report[split])}  ({(time.time() - t0) / 60:.1f} min)", flush=True)
    report["minutes"] = (time.time() - t0) / 60
    with open(os.path.join(a.out_dir, f"{a.name}_report.json"), "w") as f:
        json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
