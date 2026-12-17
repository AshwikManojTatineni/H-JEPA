"""Rebuild a Cube task set for another arm (docs/cross_embodiment.md, section 7).

    python bench/xemb/make_tasks.py --src goal_offset_20_pickup_val.pt --arm iiwa14 --budget 30 \
        --out xemb_official_iiwa14.pt [--preview iiwa14_official.png]

Reads any task file in the authors' dataset_eval_trajs_v1 format (the official Cube tasks, or the
Cube pose benchmark from bench/make_tasks.py). Their eval uses each task's first frame as the start
and its last frame as the goal; both are rebuilt for the arm:

  - the cube's pose and velocity, and the gripper's own joints (opening), are copied;
  - the arm's joint angles come from IK on that arm, within its joint limits, so its gripper sits at the
    same position and orientation (including the few degrees it sags under gravity); the arm's joint
    velocities are chosen so the gripper moves as it did (least squares
    through the arm's Jacobian);
  - the goal image is rendered with that arm, the start image too (for previews and the harness).

The UR5e goes through the same code, as a check (its IK starts from the original joint angles): its
rebuilt goal images are compared with the originals. A task is dropped if the arm cannot put its gripper
within --max_pos_err and --max_rot_err of either pose inside its joint limits; dropped tasks are listed
in the report. Output: two-frame episodes
with columns qpos, qvel, pixels, privileged_block_0_{pos,quat,yaw}, action (zeros), step_idx, and a
.json report next to the .pt.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def make_env(arm):
    import gymnasium as gym
    import bench.xemb.env  # noqa: F401  (registers swm/XembCube-*)
    env = gym.make(f"swm/XembCube-{arm}-v0", env_type="single", ob_type="states", width=224, height=224,
                   visualize_info=False, terminate_at_goal=False)
    env.reset(seed=0)
    return env.unwrapped


def gripper_velocity(u):
    """Pinch point linear and angular velocity in the world frame."""
    import mujoco
    v = np.zeros(6)
    mujoco.mj_objectVelocity(u._model, u._data, mujoco.mjtObj.mjOBJ_SITE, u._pinch_site_id, v, 0)
    return np.concatenate([v[3:], v[:3]])  # mujoco returns [angular, linear]


def arm_qvel_for(u, ee_vel):
    """Arm joint velocities that move this arm's gripper with ee_vel (least squares)."""
    import mujoco
    jacp, jacr = np.zeros((3, u._model.nv)), np.zeros((3, u._model.nv))
    mujoco.mj_jacSite(u._model, u._data, jacp, jacr, u._pinch_site_id)
    dofs = u._model.jnt_dofadr[u._arm_joint_ids]
    J = np.vstack([jacp, jacr])[:, dofs]
    return np.linalg.lstsq(J, ee_vel, rcond=None)[0]


def read_state(src_env, qpos, qvel):
    """From a UR5e state: gripper pose, gripper joints and their velocities, cube state, gripper velocity."""
    src_env.set_state(np.asarray(qpos, np.float64), np.asarray(qvel, np.float64))
    pos, _, gq = src_env.gripper_pose()
    cq, cv = src_env.cube_qpos_ids()
    return dict(pos=pos, rot=src_env.gripper_rotation(), arm_q=src_env._data.qpos[src_env._arm_joint_ids].copy(),
                gripper_q=gq, gripper_v=src_env._data.qvel[src_env._gripper_qvel_ids()].copy(),
                cube_q=src_env._data.qpos[cq].copy(), cube_v=src_env._data.qvel[cv].copy(),
                ee_vel=gripper_velocity(src_env))


def write_state(u, s, seed_qpos):
    """Put the target arm into the state described by s; returns (qpos, qvel, pos_err, rot_err, in_limits)."""
    import mujoco
    cq, cv = u.cube_qpos_ids()
    u._data.qpos[cq] = s["cube_q"]
    pos_err, rot_err, q = u.place_gripper(s["pos"], s["rot"], s["gripper_q"], seed_qpos=seed_qpos)
    in_limits = u.joints_within_limits(q)
    u._data.qpos[cq] = s["cube_q"]
    u._data.qvel[:] = 0
    u._data.qvel[u._model.jnt_dofadr[u._arm_joint_ids]] = arm_qvel_for(u, s["ee_vel"])
    u._data.qvel[u._gripper_qvel_ids()] = s["gripper_v"]
    u._data.qvel[cv] = s["cube_v"]
    mujoco.mj_forward(u._model, u._data)
    return u._data.qpos.copy(), u._data.qvel.copy(), pos_err, rot_err, in_limits


def cube_columns(u):
    from ogbench.manipspace import lie
    cq, _ = u.cube_qpos_ids()
    pos, quat = u._data.qpos[cq][:3].copy(), u._data.qpos[cq][3:7].copy()
    yaw = np.array([lie.SO3(wxyz=quat).compute_yaw_radians()])
    return pos, quat, yaw


def rebuild(payload, arm, max_pos_err, max_rot_err, limit=None):
    import torch
    src = make_env("ur5e")
    dst = src if arm == "ur5e" else make_env(arm)
    data, report, dropped, orig_goal_diff = [], [], [], []
    episodes = payload["data"][:limit] if limit else payload["data"]
    for i, ep in enumerate(episodes):
        rows = (0, ep["qpos"].shape[0] - 1)
        frames, errs, seed = [], [], None
        for r in rows:
            s = read_state(src, ep["qpos"][r].numpy(), ep["qvel"][r].numpy())
            if arm == "ur5e":
                seed = s["arm_q"]  # same arm: start IK from the original joint angles
            qpos, qvel, pe, re, ok = write_state(dst, s, seed)
            seed = qpos[dst._arm_joint_ids]  # the goal's IK starts from the start's solution
            pos, quat, yaw = cube_columns(dst)
            frames.append(dict(qpos=qpos, qvel=qvel, pixels=dst.render().copy(), pos=pos, quat=quat, yaw=yaw))
            errs.append((pe, re, ok))
        worst_pos, worst_rot = max(e[0] for e in errs), max(e[1] for e in errs)
        in_limits = all(e[2] for e in errs)
        info = {"source_task": i, "gripper_pos_err_mm": 1000 * worst_pos,
                "gripper_rot_err_deg": float(np.degrees(worst_rot)), "joints_in_limits": in_limits}
        if "pixels" in ep:  # how far the rebuilt goal image is from the original one
            orig = ep["pixels"][rows[1]].permute(1, 2, 0).numpy().astype(np.int16)
            info["goal_mean_abs_pixel_diff"] = float(np.abs(orig - frames[1]["pixels"].astype(np.int16)).mean())
            orig_goal_diff.append(info["goal_mean_abs_pixel_diff"])
        if worst_pos > max_pos_err or worst_rot > max_rot_err or not in_limits:
            dropped.append(info)
            continue
        report.append(info)
        data.append({
            "qpos": torch.as_tensor(np.stack([f["qpos"] for f in frames])),
            "qvel": torch.as_tensor(np.stack([f["qvel"] for f in frames])),
            "pixels": torch.as_tensor(np.stack([f["pixels"] for f in frames])).permute(0, 3, 1, 2).contiguous(),
            "privileged_block_0_pos": torch.as_tensor(np.stack([f["pos"] for f in frames])),
            "privileged_block_0_quat": torch.as_tensor(np.stack([f["quat"] for f in frames])),
            "privileged_block_0_yaw": torch.as_tensor(np.stack([f["yaw"] for f in frames])),
            "action": torch.zeros(2, 5),
            "step_idx": torch.arange(2),
        })
        if (i + 1) % 25 == 0:
            print(f"  {arm}: {i + 1}/{len(episodes)} tasks", flush=True)
    return data, report, dropped, orig_goal_diff


def preview(data, path, n=8):
    from PIL import Image
    picks = np.linspace(0, len(data) - 1, min(n, len(data))).astype(int)
    tile = 112
    grid = Image.new("RGB", (2 * tile + 4, len(picks) * (tile + 4)), (255, 255, 255))
    for r, t in enumerate(picks):
        for c in range(2):
            im = Image.fromarray(data[t]["pixels"][c].permute(1, 2, 0).numpy()).resize((tile, tile))
            grid.paste(im, (c * (tile + 4), r * (tile + 4)))
    grid.save(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True, help="task file in the dataset_eval_trajs_v1 format")
    p.add_argument("--arm", required=True, choices=["ur5e", "iiwa14", "panda"])
    p.add_argument("--out", required=True)
    p.add_argument("--budget", type=int, required=True, help="steps allowed per task (official 30, pose 100)")
    p.add_argument("--max_pos_err", type=float, default=0.005)
    p.add_argument("--max_rot_err", type=float, default=np.radians(3))
    p.add_argument("--limit", type=int, default=None, help="first N tasks only (testing)")
    p.add_argument("--preview", default=None)
    a = p.parse_args()
    import torch
    src = torch.load(a.src, weights_only=False)
    data, report, dropped, goal_diff = rebuild(src, a.arm, a.max_pos_err, a.max_rot_err, a.limit)
    name = os.path.splitext(os.path.basename(a.out))[0]
    src_info = src.get("task_info", {})
    tasks = []
    for r in report:  # carry the source's per-task metadata (bands, distances) when it has it
        meta = dict(src_info.get("tasks", [{}] * (r["source_task"] + 1))[r["source_task"]]) if "tasks" in src_info else {}
        meta.update(r)
        meta.setdefault("band", "all")
        meta["task"] = len(tasks)
        tasks.append(meta)
    info = {"benchmark": name, "arm": a.arm, "source": os.path.basename(a.src), "eval_budget": a.budget,
            "tasks": tasks, "dropped": dropped,
            "gripper_pos_err_mm_max": max([t["gripper_pos_err_mm"] for t in tasks], default=None),
            "goal_mean_abs_pixel_diff_vs_original": float(np.mean(goal_diff)) if goal_diff else None,
            "success": "the environment's own test (cube within 4 cm of its goal)"}
    payload = {"format": "dataset_eval_trajs_v1", "data": data, "columns": list(data[0].keys()),
               "episodes_idx": list(range(len(data))), "start_steps": [0] * len(data), "goal_offset_steps": 1,
               "eval_budget": a.budget, "process": {}, "task_info": info}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    torch.save(payload, a.out)
    with open(os.path.splitext(a.out)[0] + ".json", "w") as f:
        json.dump(info, f, indent=1)
    print(f"{a.arm}: {len(data)} tasks kept, {len(dropped)} dropped; worst gripper error "
          f"{info['gripper_pos_err_mm_max']:.2f} mm; rebuilt goal images differ from the originals by "
          f"{info['goal_mean_abs_pixel_diff_vs_original']:.2f} on average (0-255 scale)" if data else "no tasks kept")
    if a.preview and data:
        preview(data, a.preview)


if __name__ == "__main__":
    main()
