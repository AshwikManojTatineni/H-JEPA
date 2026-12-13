"""Convert the Cube training data (LeWM's cube_single_expert.h5) into a goal-image LeRobot dataset for VLAs.

    python bench/convert_lerobot.py --h5 $DATA/cube_single_expert.h5 --repo_id local/cube_goal --episodes 9800

The h5 file stores 10,000 episodes of 200 steps from OGBench's scripted expert, each a series of
pick-and-place moves; `privileged_target_block_pos` says where the expert is taking the cube. The
first 9,800 episodes are the training split H-JEPA used (scripts/data/split_cube.py), so episodes
>= 9,800 are never read. Each move (a run of steps with the same target) becomes one LeRobot episode:

  goal frame g = first step where the cube rests within 4 cm of the target, the gripper has opened
                 and the hand has lifted >= 6 cm above the cube (what the benchmark's goal images show);
  frames       = the move's steps before g, each with camera image, goal image (frame g), state,
                 the executed 5-D action and the fixed prompt.

Moves where the cube never reaches the target, or starts there already, are skipped. Steps after g
(the expert retreating to a random pose) are dropped. Runs in the openpi environment (lerobot,
h5py, hdf5plugin). Writes <HF_LEROBOT_HOME>/<repo_id> and a conversion report next to it.
"""
import argparse
import json
import os
import shutil
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vla_io import ACTION_DIM, FPS, PROMPT, STATE_DIM, state_vector  # noqa: E402

TRAIN_EPISODES = 9800
KEYS = ["pixels", "action", "privileged_block_0_pos", "privileged_target_block_pos",
        "proprio_effector_pos", "proprio_effector_yaw", "proprio_gripper_opening"]


def segments(ep, min_len=5, lift=0.06, place_tol=0.04, open_below=0.3):
    """(start, goal) index pairs of the usable pick-and-place moves in one episode (dict of arrays)."""
    tgt = np.asarray(ep["privileged_target_block_pos"], np.float64)
    cube = np.asarray(ep["privileged_block_0_pos"], np.float64)
    eff = np.asarray(ep["proprio_effector_pos"], np.float64)
    grip = np.asarray(ep["proprio_gripper_opening"], np.float64).reshape(-1)
    n = len(tgt)
    change = np.flatnonzero(np.any(np.abs(np.diff(tgt, axis=0)) > 1e-6, axis=1)) + 1
    bounds = [0, *change.tolist(), n]
    placed = (np.linalg.norm(cube - tgt, axis=1) <= place_tol) & (cube[:, 2] < 0.03)
    ok = placed & (grip < open_below) & (eff[:, 2] - cube[:, 2] >= lift)
    out, skipped = [], {"too_short": 0, "never_placed": 0, "already_placed": 0}
    for s, e in zip(bounds[:-1], bounds[1:]):
        if placed[s]:
            skipped["already_placed"] += 1
            continue
        hits = np.flatnonzero(ok[s:e])
        if len(hits) == 0:
            skipped["never_placed"] += 1
            continue
        g = s + int(hits[0])
        if g - s < min_len:
            skipped["too_short"] += 1
            continue
        out.append((s, g))
    return out, skipped


def hwc(img):
    img = np.asarray(img)
    return img if img.shape[-1] == 3 else np.transpose(img, (1, 2, 0))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--h5", required=True)
    p.add_argument("--repo_id", default="local/cube_goal")
    p.add_argument("--episodes", type=int, default=TRAIN_EPISODES, help="first N training episodes (max 9800)")
    p.add_argument("--writer_threads", type=int, default=8)
    p.add_argument("--writer_processes", type=int, default=4)
    a = p.parse_args()
    if a.episodes > TRAIN_EPISODES:
        sys.exit(f"--episodes {a.episodes}: only the first {TRAIN_EPISODES} are training episodes")

    import h5py
    import hdf5plugin  # noqa: F401  (Blosc filter for the pixels)
    from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME, LeRobotDataset

    out = HF_LEROBOT_HOME / a.repo_id
    if out.exists():
        shutil.rmtree(out)
    ds = LeRobotDataset.create(
        repo_id=a.repo_id, robot_type="ur5e_robotiq", fps=FPS,
        features={
            "image": {"dtype": "image", "shape": (224, 224, 3), "names": ["height", "width", "channel"]},
            "goal_image": {"dtype": "image", "shape": (224, 224, 3), "names": ["height", "width", "channel"]},
            "state": {"dtype": "float32", "shape": (STATE_DIM,), "names": ["state"]},
            "actions": {"dtype": "float32", "shape": (ACTION_DIM,), "names": ["actions"]},
        },
        image_writer_threads=a.writer_threads, image_writer_processes=a.writer_processes,
    )

    report = {"source": os.path.abspath(a.h5), "episodes_read": a.episodes, "moves": 0, "frames": 0,
              "skipped": {"too_short": 0, "never_placed": 0, "already_placed": 0}, "move_lengths": []}
    t0 = time.time()
    with h5py.File(a.h5, "r") as f:
        ep_len, ep_off = f["ep_len"][:], f["ep_offset"][:]
        for e in range(a.episodes):
            o, n = int(ep_off[e]), int(ep_len[e])
            meta = {k: f[k][o:o + n] for k in KEYS if k != "pixels"}
            segs, skipped = segments(meta)
            for k, v in skipped.items():
                report["skipped"][k] += v
            if not segs:
                continue
            pix = f["pixels"][o:o + n]
            for s, g in segs:
                goal = hwc(pix[g])
                for t in range(s, g):
                    ds.add_frame({
                        "image": hwc(pix[t]), "goal_image": goal,
                        "state": state_vector(meta["proprio_effector_pos"][t], meta["proprio_effector_yaw"][t],
                                              meta["proprio_gripper_opening"][t]),
                        "actions": np.asarray(meta["action"][t], np.float32).reshape(ACTION_DIM),
                        "task": PROMPT,
                    })
                ds.save_episode()
                report["moves"] += 1
                report["frames"] += g - s
                report["move_lengths"].append(g - s)
            if (e + 1) % 100 == 0:
                rate = (e + 1) / (time.time() - t0)
                print(f"episode {e + 1}/{a.episodes}: {report['moves']} moves, {report['frames']} frames, "
                      f"{rate:.2f} episodes/s, ~{(a.episodes - e - 1) / rate / 60:.0f} min left", flush=True)

    lengths = report.pop("move_lengths")
    report["move_length"] = {"mean": float(np.mean(lengths)), "min": int(np.min(lengths)), "max": int(np.max(lengths))}
    report["minutes"] = (time.time() - t0) / 60
    json.dump(report, open(str(out) + "_report.json", "w"), indent=1)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
