"""Benchmark tasks for the iiwa 14 cube pushing env, in the authors' dataset_eval_trajs_v1 format.

    MUJOCO_GL=egl python bench/iiwa/make_tasks.py --kind pose   --out iiwa_pose_v1.pt
    MUJOCO_GL=egl python bench/iiwa/make_tasks.py --kind offset --out iiwa_offset_v1.pt --val iiwa_push_babble_val.h5

Two task sets, so a result can be read against both kinds of goal:
  pose    fixed cube poses: the cube starts somewhere in the cube region and has to be pushed
          4-8 cm (near), 8-15 cm (mid) or 15-25 cm (far), 50 tasks each. Start: tip hovering at a
          random point at least 8 cm from the cube. Goal image: the cube at its goal pose with the
          tip hovering 10 cm above it (the Cube pose benchmark's convention). Budget 100 steps.
  offset  start and goal are frames 25 steps apart in held-out babbling episodes (the val split,
          never trained on) in which the cube moves at least 6 cm (more than the 4 cm success radius), the way the
          authors cut their official Cube tasks from expert data. Budget 50 steps (2x the offset).
Every task is a two-frame episode (frame 0 = start, frame 1 = goal); success is the env's own test
(cube centre within 4 cm of the goal position). A .json next to the .pt holds per-task metadata and
the step budget, which the job scripts read.
"""
import argparse
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

POSE_BANDS = {"near": (0.04, 0.08), "mid": (0.08, 0.15), "far": (0.15, 0.25)}
HOVER = 0.10


def frame(env):
    info = env.compute_ob_info()
    return {"pixels": env.render(), "qpos": env._data.qpos.copy(), "qvel": env._data.qvel.copy(),
            "privileged_block_0_pos": info["privileged/block_0_pos"],
            "privileged_block_0_quat": info["privileged/block_0_quat"],
            "privileged_block_0_yaw": info["privileged/block_0_yaw"]}


def episode(frames):
    import torch
    keys = ("qpos", "qvel", "privileged_block_0_pos", "privileged_block_0_quat", "privileged_block_0_yaw")
    ep = {k: torch.as_tensor(np.stack([f[k] for f in frames])) for k in keys}
    ep["pixels"] = torch.as_tensor(np.stack([f["pixels"] for f in frames])).permute(0, 3, 1, 2).contiguous()
    ep["action"] = torch.zeros(len(frames), 3)
    ep["step_idx"] = torch.arange(len(frames))
    return ep


def yaw_diff(a, b):  # the cube looks the same every 90 degrees
    d = (a - b) % (math.pi / 2)
    return math.degrees(min(d, math.pi / 2 - d))


def pose_tasks(a, rng):
    from bench.iiwa.env import CUBE_HALF, OBJECT_BOUNDS, TIP_START_BOUNDS, IiwaPushEnv, clip_tip
    env = IiwaPushEnv(terminate_at_goal=False)
    env.reset(seed=a.seed)
    lo, hi = OBJECT_BOUNDS

    def place(cube_xy, yaw, tip):
        env.set_cube(cube_xy, yaw)
        env.place_arm(clip_tip(tip))
        for _ in range(5):           # hold still: anything that moves the cube is rejected below
            env.step(np.zeros(3))
        return frame(env)

    data, meta = [], []
    for band, (dmin, dmax) in POSE_BANDS.items():
        made = 0
        while made < a.per_band:
            s = rng.uniform(lo, hi)
            ang, dist = rng.uniform(-math.pi, math.pi), rng.uniform(dmin, dmax)
            g = s + dist * np.array([math.cos(ang), math.sin(ang)])
            if np.any(g < lo) or np.any(g > hi):
                continue
            tip = rng.uniform(*TIP_START_BOUNDS)
            if np.linalg.norm(tip[:2] - s) < 0.08:
                continue
            s_yaw, g_yaw = rng.uniform(-math.pi / 4, math.pi / 4, size=2)
            start = place(s, s_yaw, tip)
            goal = place(g, g_yaw, (g[0], g[1], CUBE_HALF + HOVER))
            moved = max(np.linalg.norm(start["privileged_block_0_pos"][:2] - s),
                        np.linalg.norm(goal["privileged_block_0_pos"][:2] - g))
            if moved > 0.005:
                continue
            d = float(np.linalg.norm(goal["privileged_block_0_pos"] - start["privileged_block_0_pos"]))
            data.append(episode((start, goal)))
            meta.append({"task": len(meta), "band": band, "distance": d,
                         "yaw_change_deg": yaw_diff(float(s_yaw), float(g_yaw)),
                         "start_xy": start["privileged_block_0_pos"][:2].tolist(),
                         "goal_xy": goal["privileged_block_0_pos"][:2].tolist()})
            made += 1
        print(f"{band}: {made} tasks", flush=True)
    return data, meta, {k: list(v) for k, v in POSE_BANDS.items()}


def offset_tasks(a, rng):
    import h5py
    import hdf5plugin  # noqa: F401
    with h5py.File(a.val, "r") as f:
        lens, offs = f["ep_len"][:], f["ep_offset"][:]
        cube = f["privileged_block_0_pos"][:]
        cands = []
        for ep, (n, o) in enumerate(zip(lens, offs)):
            for t in range(0, n - a.offset):
                if np.linalg.norm(cube[o + t + a.offset, :2] - cube[o + t, :2]) >= a.min_move:
                    cands.append((ep, t))
        print(f"{len(cands)} candidate (episode, start) pairs in {len(lens)} val episodes", flush=True)
        rng.shuffle(cands)
        picked, used = [], {}
        for ep, t in cands:          # at most 3 tasks per episode, starts at least 20 steps apart
            if len(picked) == a.n or any(abs(t - u) < 20 for u in used.get(ep, [])) or len(used.get(ep, [])) >= 3:
                continue
            used.setdefault(ep, []).append(t)
            picked.append((ep, t))
        data, meta = [], []
        for ep, t in sorted(picked):
            o = offs[ep]
            rows = [o + t, o + t + a.offset]
            frames = [{"pixels": f["pixels"][r], "qpos": f["qpos"][r], "qvel": f["qvel"][r],
                       "privileged_block_0_pos": f["privileged_block_0_pos"][r],
                       "privileged_block_0_quat": f["privileged_block_0_quat"][r],
                       "privileged_block_0_yaw": f["privileged_block_0_yaw"][r]} for r in rows]
            d = float(np.linalg.norm(frames[1]["privileged_block_0_pos"] - frames[0]["privileged_block_0_pos"]))
            data.append(episode(frames))
            meta.append({"task": len(meta), "band": "offset", "distance": d, "val_episode": int(ep), "start_step": int(t),
                         "yaw_change_deg": yaw_diff(float(frames[0]["privileged_block_0_yaw"][0]),
                                                    float(frames[1]["privileged_block_0_yaw"][0])),
                         "start_xy": frames[0]["privileged_block_0_pos"][:2].tolist(),
                         "goal_xy": frames[1]["privileged_block_0_pos"][:2].tolist()})
    print(f"offset: {len(data)} tasks, cube moved {np.mean([m['distance'] for m in meta]) * 100:.1f} cm on average")
    return data, meta, {"offset": [a.min_move, None]}


def preview(data, meta, path, n=12):
    from PIL import Image, ImageDraw
    picks = np.linspace(0, len(data) - 1, min(n, len(data))).astype(int)
    tile = 160
    grid = Image.new("RGB", (2 * tile + 12, len(picks) * (tile + 18)), (255, 255, 255))
    draw = ImageDraw.Draw(grid)
    for r, t in enumerate(picks):
        for c in range(2):
            im = Image.fromarray(data[t]["pixels"][c].permute(1, 2, 0).numpy()).resize((tile, tile))
            grid.paste(im, (c * (tile + 12), r * (tile + 18) + 16))
        m = meta[t]
        draw.text((2, r * (tile + 18) + 2), f"task {t} {m['band']} {100 * m['distance']:.0f} cm (start | goal)", fill=(0, 0, 0))
    grid.save(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--kind", choices=["pose", "offset"], required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--per_band", type=int, default=50, help="pose: tasks per distance band")
    p.add_argument("--val", help="offset: babbling val .h5")
    p.add_argument("--n", type=int, default=150, help="offset: number of tasks")
    p.add_argument("--offset", type=int, default=25, help="offset: steps between start and goal")
    p.add_argument("--min_move", type=float, default=0.06, help="offset: min cube displacement (m)")
    p.add_argument("--budget", type=int, default=None, help="step budget (default: pose 100, offset 2x offset)")
    p.add_argument("--preview", default=None)
    a = p.parse_args()
    import torch
    rng = np.random.default_rng(a.seed)
    data, meta, bands = (pose_tasks if a.kind == "pose" else offset_tasks)(a, rng)
    budget = a.budget or (100 if a.kind == "pose" else 2 * a.offset)
    name = os.path.splitext(os.path.basename(a.out))[0]
    info = {"benchmark": name, "env": "iiwa", "kind": a.kind, "seed": a.seed, "bands": bands, "eval_budget": budget,
            "tasks": meta, "success": "cube centre within 4 cm of goal position (env._compute_successes)"}
    payload = {"format": "dataset_eval_trajs_v1", "data": data, "columns": list(data[0].keys()),
               "episodes_idx": list(range(len(data))), "start_steps": [0] * len(data),
               "goal_offset_steps": 1, "eval_budget": budget, "process": {}, "task_info": info}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    torch.save(payload, a.out)
    with open(os.path.splitext(a.out)[0] + ".json", "w") as f:
        json.dump(info, f, indent=1)
    print(f"wrote {len(data)} tasks to {a.out} (budget {budget})")
    if a.preview:
        preview(data, meta, a.preview)
        print(f"preview: {a.preview}")


if __name__ == "__main__":
    main()
