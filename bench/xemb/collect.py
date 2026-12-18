"""Cube training data recorded on another arm, the way the paper's Cube data was made (docs/cross_embodiment.md).

    python bench/xemb/collect.py --arm panda --out_dir $HJEPA_HOME --name xemb_cube_panda \
        --episodes 2000 --val 100 --workers 32

OGBench's scripted Cube expert (CubeMarkovOracle, the data-collection policy behind the LeWM / H-JEPA
Cube data) drives the arm through the arm-swapped scene in data-collection mode: each episode is 200
steps, the arm starts at a random gripper pose, and whenever the expert finishes a pick-and-place a new
random target is set. Per episode the expert's actions get Gaussian noise of a level drawn uniformly
in [0, --noise] (x, y, z at that level, yaw x3, gripper x10), as in swm's ExpertPolicy. The low-level
layer is scenario A (the arm's own IK); the model only ever sees the camera and the 5-D commands.

Writes <name>_train.h5 (first --episodes) and <name>_val.h5 (next --val) in the layout of the LeWM
Cube release the authors train on: flat per-frame columns plus ep_len / ep_offset, pixels 224x224x3
uint8 (Blosc zstd) from the `front_pixels` camera, action (5, taken after the frame), observation (the
env's state vector: 30 numbers for a 7-joint arm), proprio (gripper x, y, z, yaw, opening),
proprio_gripper_vel, qpos, qvel, privileged_block_0_{pos,quat,yaw}, step_idx. A report
(<name>_report.json) gives how often the cube was lifted and moved and how often a joint hit its limit.

Resumable: each episode is first saved as its own compressed file under .<name>_<split>_episodes/; a run
that stops (time limit) keeps those, and the next run records only the missing ones before writing the
h5 and deleting the episode files.
"""
import argparse
import json
import multiprocessing as mp
import shutil
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

T_DEFAULT = 200
_env = None
_arm = None


def _init_worker(arm):
    global _env, _arm
    import gymnasium as gym
    import bench.xemb.env  # noqa: F401  (registers swm/XembCube-*)
    _arm = arm
    _env = gym.make(f"swm/XembCube-{arm}-v0", env_type="single", ob_type="states", width=224, height=224,
                    visualize_info=False, terminate_at_goal=False, mode="data_collection")


def expert_episode(seed, steps=T_DEFAULT, noise=0.1):
    """One episode; frame t is the state before action t."""
    from ogbench.manipspace.oracles.markov.cube_markov import CubeMarkovOracle
    env, rng = _env, np.random.default_rng(seed)
    u = env.unwrapped
    ob, info = env.reset(seed=int(seed))
    agent = CubeMarkovOracle(env=u, min_norm=0.4)
    agent.reset(ob, info)
    xi = rng.uniform(0, noise)
    lo, hi = u._model.jnt_range[u._arm_joint_ids].T
    cols = {k: [] for k in ("pixels", "action", "observation", "proprio", "proprio_gripper_vel", "qpos", "qvel",
                            "privileged_block_0_pos", "privileged_block_0_quat", "privileged_block_0_yaw")}
    at_limit = 0
    for t in range(steps):
        a = np.asarray(agent.select_action(ob, info), float)
        a = np.clip(a + rng.normal(0, [xi, xi, xi, 3 * xi, 10 * xi]), -1, 1).astype(np.float32)
        s = u.compute_ob_info()
        cols["pixels"].append(u.render())
        cols["action"].append(a)
        cols["observation"].append(np.asarray(ob, np.float32))
        cols["proprio"].append(np.r_[s["proprio/effector_pos"], s["proprio/effector_yaw"],
                                     s["proprio/gripper_opening"]].astype(np.float32))
        cols["proprio_gripper_vel"].append(np.asarray(s["proprio/gripper_vel"], np.float32))
        cols["qpos"].append(u._data.qpos.copy())
        cols["qvel"].append(u._data.qvel.copy())
        cols["privileged_block_0_pos"].append(s["privileged/block_0_pos"])
        cols["privileged_block_0_quat"].append(s["privileged/block_0_quat"])
        cols["privileged_block_0_yaw"].append(s["privileged/block_0_yaw"])
        q = s["proprio/joint_pos"]
        at_limit += int(np.any((q < lo + 0.02) | (q > hi - 0.02)))
        ob, _, _, _, info = env.step(a)
        if agent.done:
            agent_ob, agent_info = u.set_new_target(p_stack=0.0)
            agent.reset(agent_ob, agent_info)
    out = {k: np.stack(v) for k, v in cols.items()}
    out["step_idx"] = np.arange(steps, dtype=np.int64)
    out["_at_limit"] = np.array(at_limit)
    return out


def ep_path(ep_dir, i):
    return os.path.join(ep_dir, f"{i:05d}.npz")


def to_file(job):
    """Worker entry: one episode saved as its own compressed file (written under a temporary name and
    renamed, so a file that exists is complete). Episodes already on disk are skipped, so a run that
    hits its time limit resumes where it stopped."""
    i, seed, ep_dir, steps, noise = job
    path = ep_path(ep_dir, i)
    if not os.path.exists(path):
        tmp = path[:-4] + f".part{os.getpid()}.npz"
        np.savez_compressed(tmp, **expert_episode(seed, steps, noise))
        os.replace(tmp, path)
    return i


def record(arm, workers, seeds, ep_dir, steps, noise, label, attempts=5):
    """Record every missing episode of a split, printing progress and a time estimate.

    A worker that dies (for example killed for memory) breaks the process pool; instead of waiting forever
    for its episode, the pool is rebuilt with fewer workers and only the still-missing episodes are retried.
    """
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from concurrent.futures.process import BrokenProcessPool
    os.makedirs(ep_dir, exist_ok=True)
    for attempt in range(attempts):
        for f in os.listdir(ep_dir):  # leftovers of an interrupted write
            if ".part" in f:
                os.remove(os.path.join(ep_dir, f))
        todo = [(i, int(s), ep_dir, steps, noise) for i, s in enumerate(seeds) if not os.path.exists(ep_path(ep_dir, i))]
        done0, t0 = len(seeds) - len(todo), time.time()
        print(f"{label}: {done0}/{len(seeds)} episodes already recorded, {len(todo)} to go ({workers} workers)", flush=True)
        if not todo:
            return
        try:
            with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"), initializer=_init_worker,
                                     initargs=(arm,)) as ex:
                futures = [ex.submit(to_file, job) for job in todo]
                for k, fut in enumerate(as_completed(futures), start=1):
                    fut.result()
                    if k % 50 == 0 or k == len(todo):
                        rate = k / (time.time() - t0)
                        print(f"  {label}: {done0 + k}/{len(seeds)} episodes, {60 * rate:.1f}/min, "
                              f"about {(len(todo) - k) / rate / 60:.0f} min left", flush=True)
            return
        except BrokenProcessPool:
            workers = max(1, (workers * 3) // 4)
            print(f"  {label}: a worker process died (often: out of memory); retrying the missing episodes "
                  f"with {workers} workers", flush=True)
    raise SystemExit(f"{label}: workers kept dying; rerun with fewer --workers or more memory")


def write_h5(path, files, n, steps):
    import h5py
    import hdf5plugin
    st = {"episodes": 0, "frames": 0, "cube_lifted_frames": 0, "frames_joint_near_limit": 0, "net_move_cm": []}
    with h5py.File(path + ".tmp", "w") as f:
        ds = {}
        for i, fp in enumerate(files):
            with np.load(fp) as z:
                ep = {k: z[k] for k in z.files}
            st["frames_joint_near_limit"] += int(ep.pop("_at_limit"))
            if not ds:
                for k, v in ep.items():
                    kw = dict(chunks=(1,) + v.shape[1:], **hdf5plugin.Blosc(cname="zstd", clevel=5,
                              shuffle=hdf5plugin.Blosc.SHUFFLE)) if k == "pixels" else {}
                    ds[k] = f.create_dataset(k, shape=(n * steps,) + v.shape[1:], dtype=v.dtype, **kw)
            for k, v in ep.items():
                ds[k][i * steps:(i + 1) * steps] = v
            c = ep["privileged_block_0_pos"]
            st["episodes"] += 1
            st["frames"] += steps
            st["cube_lifted_frames"] += int((c[:, 2] > 0.04).sum())
            st["net_move_cm"].append(100 * float(np.linalg.norm(c[-1, :2] - c[0, :2])))
            if (i + 1) % 100 == 0:
                print(f"  {os.path.basename(path)}: {i + 1}/{n} episodes", flush=True)
        f.create_dataset("ep_len", data=np.full(n, steps, dtype=np.int64))
        f.create_dataset("ep_offset", data=np.arange(n, dtype=np.int64) * steps)
    os.replace(path + ".tmp", path)
    net = np.array(st.pop("net_move_cm"))
    st["cube_lifted_pct"] = 100 * st["cube_lifted_frames"] / max(st["frames"], 1)
    st["joint_near_limit_pct"] = 100 * st["frames_joint_near_limit"] / max(st["frames"], 1)
    st["episode_cube_net_move_cm"] = {"mean": float(net.mean()), "median": float(np.median(net))}
    return st


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arm", required=True, choices=["ur5e", "iiwa14", "panda"])
    p.add_argument("--out_dir", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--episodes", type=int, default=2000)
    p.add_argument("--val", type=int, default=100)
    p.add_argument("--steps", type=int, default=T_DEFAULT)
    p.add_argument("--noise", type=float, default=0.1, help="max per-episode action noise (swm's ExpertPolicy default)")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    t0, report = time.time(), {"args": vars(a)}
    seeds = np.random.default_rng(a.seed).integers(0, 2 ** 31 - 1, a.episodes + a.val)
    for split, s in (("train", seeds[:a.episodes]), ("val", seeds[a.episodes:])):
        if len(s) == 0:
            continue
        path = os.path.join(a.out_dir, f"{a.name}_{split}.h5")
        if os.path.exists(path):
            print(f"{split}: {path} exists, kept", flush=True)
            continue
        ep_dir = os.path.join(a.out_dir, f".{a.name}_{split}_episodes")
        record(a.arm, a.workers, s, ep_dir, a.steps, a.noise, split)
        files = [ep_path(ep_dir, i) for i in range(len(s))]
        report[split] = write_h5(path, files, len(s), a.steps)
        # The h5 is complete (written as .tmp, then renamed): drop the episode folder, including anything
        # an earlier, still-running or killed run left in it.
        shutil.rmtree(ep_dir, ignore_errors=True)
        print(f"{split}: {json.dumps(report[split])}  ({(time.time() - t0) / 60:.1f} min)", flush=True)
    report["minutes"] = (time.time() - t0) / 60
    with open(os.path.join(a.out_dir, f"{a.name}_report.json"), "w") as f:
        json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
