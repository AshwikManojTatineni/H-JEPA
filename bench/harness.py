"""Closed-loop rollouts of any policy on a Cube task set (make_tasks.py, or the official tasks), with the
authors' UR5e or, with --arm, another arm in the same scene (bench/xemb, docs/cross_embodiment.md).

Every non-JEPA method (scripted oracle, VLAs, the agent, offline RL) runs through this loop, so they
all see the same start states, goal images, step budget and success test as H-JEPA does in the
authors' eval.py: start state set with set_state(qpos, qvel), goal set with set_target_pos, success
= the environment's own test (cube within 4 cm of the goal position).

    python bench/harness.py --tasks cube_pose_v1.pt --policy oracle --out results/oracle --budget 200
    python bench/harness.py ... --policy my_pkg.my_module:MyPolicy   # any class with reset/act
    python bench/harness.py --arm iiwa14 --tasks xemb_pose_iiwa14.pt --policy oracle --out results/oracle --budget 100

A policy is a class constructed as Policy(env, **kwargs) with
    reset(task_meta)  -> None                 called before each task
    act(obs) -> np.ndarray of 5 floats in [-1, 1]   (dx, dy, dz, dyaw, gripper), the env's action
where obs = {"pixels": HxWx3 uint8 current camera image, "goal": HxWx3 uint8 goal image,
             "state": proprio + privileged dict (only the oracle may read privileged/*), "step": int}.
Writes <out>/episodes.jsonl (one line per task) and <out>/summary.json; --video N also writes the
first N tasks as <out>/videos/task_<i>_<success|fail>.mp4 (camera | goal).
"""
import argparse
import importlib
import json
import math
import os
import sys
import time

import numpy as np


def make_env(arm=None, low_level="known"):
    """The authors' Cube env; with arm (ur5e, iiwa14, panda) the arm-swapped one from bench/xemb, whose
    low-level layer is the arm's own IK (known) or its babbled body model (selfmodel)."""
    import gymnasium as gym
    import stable_worldmodel  # noqa: F401  (registers swm/OGBCube-v0)
    env_id = "swm/OGBCube-v0"
    if arm:
        import bench.xemb.env  # noqa: F401  (registers swm/XembCube-*)
        env_id = f"swm/XembCube-{arm}{'-selfmodel' if low_level == 'selfmodel' else ''}-v0"
    return gym.make(env_id, env_type="single", ob_type="states", multiview=False,
                    width=224, height=224, visualize_info=False, terminate_at_goal=False,
                    max_episode_steps=100_000)


def cube_pose(u):
    from ogbench.manipspace import lie
    c = int(u._model.joint("object_joint_0").qposadr[0])
    pos, quat = u._data.qpos[c:c + 3].copy(), u._data.qpos[c + 3:c + 7].copy()
    return pos, lie.SO3(quat).compute_yaw_radians()


def yaw_err_deg(a, b):  # the cube looks the same every 90 degrees
    d = (a - b) % (math.pi / 2)
    return math.degrees(min(d, math.pi / 2 - d))


def state_dict(u, goal_pos, goal_yaw):
    s = u.compute_ob_info()
    s["privileged/target_task"] = "cube"
    s["privileged/target_block"] = 0
    s["privileged/target_block_pos"] = np.asarray(goal_pos, dtype=np.float64)
    s["privileged/target_block_yaw"] = np.array([goal_yaw])
    return s


class RandomPolicy:
    """Uniform random actions: a floor for the success rate."""
    def __init__(self, env, seed=0):
        self.rng = np.random.default_rng(seed)
        self.dim = int(np.prod(env.action_space.shape))

    def reset(self, meta):
        pass

    def act(self, obs):
        return self.rng.uniform(-1, 1, self.dim).astype(np.float32)


class OraclePolicy:
    """OGBench's scripted Cube expert (the policy that collected the training data), without noise.
    It reads the true cube and goal poses, so it is an upper reference, not a competitor."""
    def __init__(self, env):
        from ogbench.manipspace.oracles.markov.cube_markov import CubeMarkovOracle
        self.oracle = CubeMarkovOracle(env=env.unwrapped, min_norm=0.4)
        self.oracle._max_step = 10 ** 9

    def reset(self, meta):
        self.first = True

    def act(self, obs):
        if self.first:
            self.oracle.reset(None, obs["state"])
            self.oracle._max_step = 10 ** 9
            self.first = False
        return np.clip(self.oracle.select_action(None, obs["state"]), -1, 1).astype(np.float32)


POLICIES = {"oracle": OraclePolicy, "random": RandomPolicy}


def load_policy(name):
    if name in POLICIES:
        return POLICIES[name]
    mod, _, cls = name.partition(":")
    return getattr(importlib.import_module(mod), cls)


def write_video(path, frames, goal, fps=10):
    import imageio.v2 as imageio
    rows = [np.concatenate([f, np.full((f.shape[0], 6, 3), 255, np.uint8), goal], 1) for f in frames]
    try:
        imageio.mimsave(path, rows, fps=fps, macro_block_size=1)
    except Exception:  # no ffmpeg: fall back to GIF
        imageio.mimsave(os.path.splitext(path)[0] + ".gif", rows, duration=1 / fps)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", required=True)
    p.add_argument("--arm", choices=["ur5e", "iiwa14", "panda"], default=None,
                   help="arm-swapped scene (bench/xemb); default: the authors' env unchanged")
    p.add_argument("--low_level", choices=["known", "selfmodel"], default="known",
                   help="with --arm: the arm's own IK (scenario A) or its babbled body model (B)")
    p.add_argument("--policy", default="oracle")
    p.add_argument("--policy_kwargs", default="{}", help="JSON passed to the policy constructor")
    p.add_argument("--out", required=True)
    p.add_argument("--budget", type=int, default=200, help="max env steps per task")
    p.add_argument("--limit", type=int, default=None, help="only the first N tasks")
    p.add_argument("--video", type=int, default=0, help="record the first N tasks")
    a = p.parse_args()

    import torch
    payload = torch.load(a.tasks, map_location="cpu", weights_only=False)
    tasks, metas = payload["data"], payload["task_info"]["tasks"]
    n = len(tasks) if a.limit is None else min(a.limit, len(tasks))
    env = make_env(a.arm, a.low_level)
    env.reset(seed=0)
    u = env.unwrapped
    policy = load_policy(a.policy)(env, **json.loads(a.policy_kwargs or "{}"))
    os.makedirs(os.path.join(a.out, "videos"), exist_ok=True)

    done = set()
    ep_path = os.path.join(a.out, "episodes.jsonl")
    if os.path.exists(ep_path):  # resume
        done = {json.loads(line)["task"] for line in open(ep_path)}
    with open(ep_path, "a") as log:
        for i in range(n):
            if i in done:
                continue
            ep, meta = tasks[i], metas[i]
            goal_img = ep["pixels"][-1].permute(1, 2, 0).numpy()
            goal_pos = ep["privileged_block_0_pos"][-1].numpy()
            goal_quat = ep["privileged_block_0_quat"][-1].numpy()
            goal_yaw = float(ep["privileged_block_0_yaw"][-1][0])
            env.reset(seed=1000 + i)
            u.set_state(ep["qpos"][0].numpy(), ep["qvel"][0].numpy())
            u.set_target_pos(0, goal_pos, goal_quat)
            policy.reset(meta)
            frames, success, steps, t_act = [], False, 0, 0.0
            for steps in range(1, a.budget + 1):
                img = np.asarray(u.render()).copy()
                if i < a.video:
                    frames.append(img)
                obs = {"pixels": img, "goal": goal_img, "state": state_dict(u, goal_pos, goal_yaw), "step": steps - 1}
                t0 = time.perf_counter()
                action = np.asarray(policy.act(obs), dtype=np.float32)
                t_act += time.perf_counter() - t0
                env.step(action)
                if u._compute_successes()[0]:
                    success = True
                    break
            pos, yaw = cube_pose(u)
            rec = {"task": i, "band": meta["band"], "success": success, "steps": steps,
                   "final_dist_cm": 100 * float(np.linalg.norm(pos - goal_pos)),
                   "yaw_err_deg": yaw_err_deg(yaw, goal_yaw), "ms_per_action": 1000 * t_act / steps}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(f"task {i:3d} {meta['band']:4s} {'success' if success else 'fail   '} steps {steps:3d} "
                  f"dist {rec['final_dist_cm']:5.1f} cm  {rec['ms_per_action']:.1f} ms/action", flush=True)
            if i < a.video:
                frames.append(np.asarray(u.render()).copy())
                write_video(os.path.join(a.out, "videos", f"task_{i}_{'success' if success else 'fail'}.mp4"),
                            frames, goal_img)

    recs = [json.loads(line) for line in open(ep_path)]
    summary = {"arm": a.arm or "ur5e (authors' env)", "low_level": a.low_level, "policy": a.policy, "budget": a.budget, "n": len(recs),
               "success_rate": 100 * float(np.mean([r["success"] for r in recs]))}
    for band in sorted({r["band"] for r in recs}):
        rb = [r for r in recs if r["band"] == band]
        summary[band] = {"n": len(rb), "success_rate": 100 * float(np.mean([r["success"] for r in rb])),
                         "mean_steps_success": float(np.mean([r["steps"] for r in rb if r["success"]] or [float("nan")]))}
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print(json.dumps(summary))


if __name__ == "__main__":
    sys.exit(main())
