"""Generate the Cube pose benchmark: fixed start -> goal cube poses across the workspace.

Runs inside the authors' environment (official venv, MuJoCo with EGL), from their h_jepa/ folder:
    python /workspace/run/bench/make_tasks.py --out /workspace/bench/cube_pose_v1.pt --per_band 50

Every task is a two-frame "episode" in their dataset_eval_trajs_v1 format, so their eval.py and the
other methods' harnesses load the same file:
  frame 0 (start): cube at the start pose, arm in a ready pose (random but seeded), gripper open;
  frame 1 (goal):  cube at the goal pose, arm hovering 10 cm above it, gripper open.
Both frames are set with the environment's own IK and then settled with a few zero-motion steps,
so they are physically consistent states, not edited images. Columns: pixels, qpos, qvel,
privileged_block_0_{pos,quat,yaw}, action (zeros), step_idx. Success is the environment's own:
cube within 4 cm of the goal position.

Difficulty bands by start->goal distance on the table: near 6-10 cm (the official tasks are
mostly this short), mid 10-20 cm, far 20-35 cm. Start and goal yaw are independent in
[-45, 45] degrees (the cube looks the same every 90 degrees); the yaw change is recorded so
results can also be split by rotation.
"""
import argparse
import json
import math
import os
import sys

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--out", required=True)
p.add_argument("--per_band", type=int, default=50)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--settle", type=int, default=10, help="zero-motion steps after placing")
p.add_argument("--preview", default=None, help="PNG grid of the first tasks' start/goal images")
a = p.parse_args()

sys.path[0] = os.getcwd()  # their h_jepa/ folder
import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from ogbench.manipspace import lie  # noqa: E402

import stable_worldmodel  # noqa: E402,F401  (registers swm/OGBCube-v0)

BANDS = {"near": (0.06, 0.10), "mid": (0.10, 0.20), "far": (0.20, 0.35)}
MARGIN = 0.02
HOVER = 0.10

env = gym.make("swm/OGBCube-v0", env_type="single", ob_type="states", multiview=False,
               width=224, height=224, visualize_info=False, terminate_at_goal=False,
               max_episode_steps=10_000)
rng = np.random.default_rng(a.seed)
env.reset(seed=a.seed)
u = env.unwrapped
lo, hi = u._object_sampling_bounds[0] + MARGIN, u._object_sampling_bounds[1] - MARGIN


def quat_wxyz(yaw):
    return np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])


def arm_qpos(eff_pos, eff_yaw):
    """Joint angles putting the pinch site at eff_pos, pointing down, rotated by eff_yaw."""
    ori = lie.SO3.from_z_radians(eff_yaw) @ u._effector_down_rotation
    T_wa = lie.SE3.from_rotation_and_translation(ori, np.asarray(eff_pos, dtype=np.float64)) @ u._T_pa
    return u._ik.solve(pos=T_wa.translation(), quat=T_wa.rotation().wxyz, curr_qpos=u._home_qpos)


def place(cube_xy, cube_yaw, eff_pos, eff_yaw):
    """Set cube and arm, settle with zero-motion steps (gripper opening), return one frame."""
    env.reset(seed=int(rng.integers(1 << 31)))
    q = u._data.qpos.copy()
    c = int(u._model.joint("object_joint_0").qposadr[0])
    q[u._arm_joint_ids] = arm_qpos(eff_pos, eff_yaw)
    q[c:c + 3] = (cube_xy[0], cube_xy[1], 0.02)
    q[c + 3:c + 7] = quat_wxyz(cube_yaw)
    u.set_state(q, np.zeros_like(u._data.qvel))
    u._data.ctrl[u._arm_actuator_ids] = q[u._arm_joint_ids]
    for _ in range(a.settle):
        env.step(np.array([0, 0, 0, 0, -1], dtype=np.float32))  # hold pose, open gripper
    pos = u._data.qpos[c:c + 3].copy()
    quat = u._data.qpos[c + 3:c + 7].copy()
    yaw = lie.SO3(quat).compute_yaw_radians()
    eff = u._data.site_xpos[u._pinch_site_id].copy()
    return {
        "pixels": np.asarray(u.render()).copy(),
        "qpos": u._data.qpos.copy(), "qvel": u._data.qvel.copy(),
        "privileged_block_0_pos": pos, "privileged_block_0_quat": quat,
        "privileged_block_0_yaw": np.array([yaw]), "effector_pos": eff,
    }


def sample_pair(dmin, dmax):
    while True:
        s = rng.uniform(lo, hi)
        ang, d = rng.uniform(-math.pi, math.pi), rng.uniform(dmin, dmax)
        g = s + d * np.array([math.cos(ang), math.sin(ang)])
        if np.all(g >= lo) and np.all(g <= hi):
            return s, g


def yaw_diff(a_, b_):  # smallest rotation between two cube yaws, cube symmetric every 90 deg
    d = (a_ - b_) % (math.pi / 2)
    return min(d, math.pi / 2 - d)


data, meta = [], []
for band, (dmin, dmax) in BANDS.items():
    made = 0
    while made < a.per_band:
        s_xy, g_xy = sample_pair(dmin, dmax)
        s_yaw, g_yaw = rng.uniform(-math.pi / 4, math.pi / 4, size=2)
        ready = np.array([rng.uniform(0.30, 0.50), rng.uniform(-0.20, 0.20), rng.uniform(0.18, 0.28)])
        start = place(s_xy, s_yaw, ready, rng.uniform(-math.pi / 4, math.pi / 4))
        goal = place(g_xy, g_yaw, (g_xy[0], g_xy[1], 0.02 + HOVER), g_yaw)
        moved = [np.linalg.norm(f["privileged_block_0_pos"][:2] - xy) for f, xy in ((start, s_xy), (goal, g_xy))]
        dist = float(np.linalg.norm(goal["privileged_block_0_pos"] - start["privileged_block_0_pos"]))
        if max(moved) > 0.01 or dist <= 0.05 or start["privileged_block_0_pos"][2] > 0.03:
            continue  # cube was disturbed while settling, or the task is (almost) solved already
        frames = (start, goal)
        ep = {k: torch.as_tensor(np.stack([f[k] for f in frames])) for k in
              ("qpos", "qvel", "privileged_block_0_pos", "privileged_block_0_quat", "privileged_block_0_yaw")}
        ep["pixels"] = torch.as_tensor(np.stack([f["pixels"] for f in frames])).permute(0, 3, 1, 2).contiguous()
        ep["action"] = torch.zeros(2, 5)
        ep["step_idx"] = torch.arange(2)
        data.append(ep)
        meta.append({"task": len(meta), "band": band, "distance": dist,
                     "yaw_change_deg": math.degrees(yaw_diff(float(start["privileged_block_0_yaw"][0]),
                                                             float(goal["privileged_block_0_yaw"][0]))),
                     "start_xy": start["privileged_block_0_pos"][:2].tolist(),
                     "goal_xy": goal["privileged_block_0_pos"][:2].tolist()})
        made += 1
    print(f"{band}: {made} tasks")

payload = {
    "format": "dataset_eval_trajs_v1",
    "data": data,
    "columns": list(data[0].keys()),
    "episodes_idx": list(range(len(data))),
    "start_steps": [0] * len(data),
    "goal_offset_steps": 1,
    "eval_budget": 100,
    "process": {},
    "task_info": {"benchmark": "cube_pose_v1", "seed": a.seed, "bands": BANDS, "tasks": meta,
                  "success": "cube within 4 cm of goal position (env._compute_successes)"},
}
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
torch.save(payload, a.out)
with open(os.path.splitext(a.out)[0] + ".json", "w") as f:
    json.dump(payload["task_info"], f, indent=1)
print(f"wrote {len(data)} tasks to {a.out}")

if a.preview:
    from PIL import Image, ImageDraw
    picks = [m["task"] for b in BANDS for m in meta if m["band"] == b][:: max(1, a.per_band // 4)][:12]
    tile = 160
    grid = Image.new("RGB", (2 * tile + 12, len(picks) * (tile + 18)), (255, 255, 255))
    d = ImageDraw.Draw(grid)
    for r, t in enumerate(picks):
        for c in range(2):
            im = Image.fromarray(data[t]["pixels"][c].permute(1, 2, 0).numpy()).resize((tile, tile))
            grid.paste(im, (c * (tile + 12), r * (tile + 18) + 16))
        m = meta[t]
        d.text((2, r * (tile + 18) + 2), f"task {t} {m['band']} {100 * m['distance']:.0f} cm, "
               f"yaw {m['yaw_change_deg']:.0f} deg   (start | goal)", fill=(0, 0, 0))
    grid.save(a.preview)
    print(f"preview: {a.preview}")
