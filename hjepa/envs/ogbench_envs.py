"""Visual AntMaze and OGBench Cube through the OGBench package (paper §B b, d).

Differences from the paper, forced by what is public:
- AntMaze: the paper collects its own 12,500-episode explore and stitch sets (10.05M transitions).
  We train on OGBench's released `visual-antmaze-medium-{stitch,explore}-v0` datasets, which come
  from the same OGBench collection protocol but are smaller.
- Cube: the paper uses LeWM's 224 px re-render of the scripted set; we use OGBench's
  `visual-cube-single-play-v0` at its native 64 x 64.
- Planning tasks are start/goal pairs from held-out (validation) episodes, as in §E, but sampled
  by us: AntMaze start/goal >= 8 units apart within 40-150 steps, Cube 20-step segments in which
  the cube is lifted.
Proprioception (AntMaze only): joint positions without the global xy, and joint velocities (27-D).
"""
import os
import shutil
import zipfile

import numpy as np

DATASETS = {
    "antmaze": ["visual-antmaze-medium-stitch-v0", "visual-antmaze-medium-explore-v0"],
    "cube": ["visual-cube-single-play-v0"],
}
ENV_NAME = {"antmaze": "visual-antmaze-medium-navigate-v0", "cube": "visual-cube-single-play-v0"}


def prepare(env, raw_dir, out_dir):
    """Download the OGBench datasets and convert each split into an .npy source directory."""
    import ogbench
    from ..data import save_source

    names = DATASETS[env]
    ogbench.download_datasets(names, dataset_dir=raw_dir)
    for name in names:
        for split, suffix in (("train", ""), ("val", "-val")):
            dst = os.path.join(out_dir, f"{name}_{split}")
            if os.path.exists(os.path.join(dst, "meta.json")):
                print("exists:", dst)
                continue
            npz = os.path.join(raw_dir, f"{name}{suffix}.npz")
            os.makedirs(dst, exist_ok=True)
            # Stream the image array straight from the archive to disk: it can be larger than RAM
            # (AntMaze explore is ~5M 64x64 frames, ~61 GB) and is read back memory-mapped.
            with zipfile.ZipFile(npz) as z, z.open("observations.npy") as src_f, \
                    open(os.path.join(dst, "observations.npy"), "wb") as dst_f:
                shutil.copyfileobj(src_f, dst_f, 64 << 20)
            f = np.load(npz)
            qpos, qvel = f["qpos"], f["qvel"]
            arrays = {
                "actions": f["actions"].astype(np.float32),
                "terminals": f["terminals"].astype(np.float32),
                "qpos": qpos.astype(np.float32),
                "qvel": qvel.astype(np.float32),
            }
            if env == "antmaze":
                arrays["proprio"] = np.concatenate([qpos[:, 2:], qvel], 1).astype(np.float32)
                arrays["probe_position"] = qpos[:, :2].astype(np.float32)          # slow entity
                arrays["probe_body"] = arrays["proprio"]                             # fast entity
            else:
                arrays["probe_cube_position"] = qpos[:, -7:-4].astype(np.float32)
                arrays["probe_cube_orientation"] = qpos[:, -4:].astype(np.float32)
                arrays["probe_arm_joints"] = qpos[:, :6].astype(np.float32)
                arrays["probe_arm_velocities"] = qvel[:, :6].astype(np.float32)
            save_source(dst, arrays, {"env": env, "dataset": name, "split": split})
            obs = np.load(os.path.join(dst, "observations.npy"), mmap_mode="r")
            print("wrote", dst, "observations", obs.shape, {k: v.shape for k, v in arrays.items()})


def make_tasks(env, src, n, seed=0):
    """Start/goal state pairs from held-out episodes."""
    rng = np.random.default_rng(seed)
    qpos, qvel = np.asarray(src["qpos"]), np.asarray(src["qvel"])
    tasks = []
    for e0, ln in zip(src.ep_start, src.ep_len):
        if env == "antmaze":
            # Paper: expert rollouts between cells at grid distance three (82 steps on average).
            # Here: the first later step 40-150 steps on that is >= 8 units (two 4-unit cells)
            # away in a straight line.
            for t in range(e0, e0 + ln - 40, 40):
                d = np.linalg.norm(qpos[t + 40:min(t + 151, e0 + ln), :2] - qpos[t, :2], axis=1)
                far = np.where(d >= 8.0)[0]
                if len(far):
                    tasks.append((t, t + 40 + int(far[0])))
        else:
            gap = 20
            for t in range(e0, e0 + ln - gap, 10):
                z = qpos[t:t + gap + 1, -5]                      # cube height; resting ~0.02 m
                moved = np.linalg.norm(qpos[t + gap, -7:-4] - qpos[t, -7:-4])
                if z.max() > 0.04 and moved > 0.02:             # lifted during the segment
                    tasks.append((t, t + gap))
    if len(tasks) < n:
        raise RuntimeError(f"{env}: only {len(tasks)} candidate tasks in the validation set")
    pick = rng.choice(len(tasks), n, replace=False)
    return [{"start_qpos": qpos[tasks[i][0]], "start_qvel": qvel[tasks[i][0]],
             "goal_qpos": qpos[tasks[i][1]], "goal_qvel": qvel[tasks[i][1]]} for i in pick]


class OGBenchEnv:
    """Single-episode wrapper that can be reset to an arbitrary simulator state."""

    def __init__(self, env):
        import gymnasium
        import ogbench  # noqa: F401  (registers the environments)

        self.kind = env
        self.env = gymnasium.make(ENV_NAME[env])
        self.env.reset(seed=0)
        self.u = self.env.unwrapped

    def _set(self, qpos, qvel):
        if self.kind == "antmaze":
            self.u.set_state(qpos, qvel)
        else:
            import mujoco
            self.u._data.qpos[:] = qpos
            self.u._data.qvel[:] = qvel
            mujoco.mj_forward(self.u._model, self.u._data)

    def _obs(self):
        pix = self.u.get_ob() if self.kind == "antmaze" else self.u.get_pixel_observation()
        out = {"pixels": np.asarray(pix)}
        if self.kind == "antmaze":
            out["proprio"] = np.concatenate([self.u.data.qpos[2:], self.u.data.qvel]).astype(np.float32)
        return out

    def reset(self, task):
        self.env.reset()
        self._set(task["goal_qpos"], task["goal_qvel"])
        goal = self._obs()
        self.goal_qpos = np.asarray(task["goal_qpos"])
        self._set(task["start_qpos"], task["start_qvel"])
        return self._obs(), goal

    def step(self, action):
        self.env.step(np.clip(action, -1, 1))
        return self._obs()

    def success(self):
        if self.kind == "antmaze":
            return bool(np.linalg.norm(self.u.data.qpos[:2] - self.goal_qpos[:2]) <= 1.0)
        cube = np.asarray(self.u._data.qpos[-7:-4])
        return bool(np.linalg.norm(cube - self.goal_qpos[-7:-4]) <= 0.04)
