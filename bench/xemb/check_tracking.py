"""How closely each arm's gripper follows the planner's 5-D commands (docs/cross_embodiment.md, section 9).

    python bench/xemb/check_tracking.py [--arms ur5e iiwa14 panda] [--steps 300]

Sends the same random commands to every arm (every 50 steps, 9 steps of holding still) and reports:
  tracking  gripper position error after each 0.05 s step, against current pose + commanded move
            (clipped to the workspace), as OGBench's controller computes its target
  holding   how far the gripper drifts per step under a zero command
  agree     with --compare: does the arm-swapped UR5e render exactly what the authors' env renders
The UR5e lags its own commands (a full 5 cm move does not finish in one step); the planner learned
that response, so the new arms' servo gains in env.py are chosen to match it.
"""
import argparse
import json

import gymnasium as gym
import numpy as np


def track(arm, steps, seed=1):
    import bench.xemb.env  # noqa: F401  (registers swm/XembCube-*)
    env = gym.make(f"swm/XembCube-{arm}-v0", env_type="single", ob_type="states", width=64, height=64,
                   visualize_info=False, terminate_at_goal=False)
    env.reset(seed=0)
    u = env.unwrapped
    rng = np.random.default_rng(seed)
    errs, hold = [], []
    for t in range(steps):
        moving = t % 50 <= 40
        a = np.zeros(5)
        a[:4] = rng.uniform(-1, 1, 4) * moving
        a[4] = rng.uniform(-1, 1)
        p0 = u.gripper_pose()[0]
        target = np.clip(p0 + u.unnormalize_action(a)[:3], *u._workspace_bounds)
        env.step(a)
        p1 = u.gripper_pose()[0]
        (errs if moving else hold).append(np.linalg.norm(p1 - (target if moving else p0)))
    env.close()
    return {"tracking_mm": 1000 * float(np.mean(errs)), "tracking_p95_mm": 1000 * float(np.percentile(errs, 95)),
            "holding_mm_per_step": 1000 * float(np.mean(hold))}


def compare_ur5e(seeds=5):
    """The arm-swapped env with arm=ur5e must be the authors' env: from the same state, the same images
    after the same commands. (Their env does not reproduce its own reset across instances even with the
    same seed, so the second env is put into the first one's state.)"""
    import bench.xemb.env  # noqa: F401
    import stable_worldmodel  # noqa: F401
    kw = dict(env_type="single", ob_type="states", width=224, height=224, visualize_info=False)
    worst = 0
    for s in range(seeds):
        a_env, b_env = gym.make("swm/OGBCube-v0", **kw), gym.make("swm/XembCube-ur5e-v0", **kw)
        a_env.reset(seed=s)
        b_env.reset(seed=s)
        ua, ub = a_env.unwrapped, b_env.unwrapped
        ub.set_state(ua._data.qpos.copy(), ua._data.qvel.copy())
        ub._data.ctrl[:] = ua._data.ctrl
        rng = np.random.default_rng(s)
        for _ in range(10):
            act = rng.uniform(-1, 1, 5)
            a_env.step(act)
            b_env.step(act)
        worst = max(worst, int(np.abs(a_env.unwrapped.render().astype(int) - b_env.unwrapped.render().astype(int)).max()))
        a_env.close()
        b_env.close()
    return worst


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arms", nargs="+", default=["ur5e", "iiwa14", "panda"])
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--compare", action="store_true", help="also check the UR5e path against swm/OGBCube-v0")
    p.add_argument("--out", default=None, help="write the numbers as JSON")
    a = p.parse_args()
    out = {}
    for arm in a.arms:
        out[arm] = track(arm, a.steps)
        r = out[arm]
        print(f"{arm:7s} tracking {r['tracking_mm']:5.1f} mm (p95 {r['tracking_p95_mm']:5.1f}), "
              f"holding drift {r['holding_mm_per_step']:4.1f} mm/step", flush=True)
    if a.compare:
        out["ur5e_vs_authors_max_pixel_diff"] = compare_ur5e()
        print("UR5e through bench/xemb vs swm/OGBCube-v0: largest pixel difference",
              out["ur5e_vs_authors_max_pixel_diff"], "(0 = identical)")
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
