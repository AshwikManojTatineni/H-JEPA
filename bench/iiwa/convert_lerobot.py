"""Convert the iiwa 14 motor babbling (bench/iiwa/babble.py) into a goal-image LeRobot dataset for π0.5.

    VLA_ROBOT=iiwa python bench/iiwa/convert_lerobot.py --h5 $HJEPA_HOME/iiwa_push_babble_train.h5 \
        --repo_id local/iiwa_push_goal

Same episodes H-JEPA trains on (the train split; the val split is held out for the offset tasks).
Babbling has no goals, so goals are added in hindsight: each episode is walked from the start, and a
window [s, g] becomes one LeRobot episode when, for some g between s + MIN_LEN and s + MAX_LEN,
  - the cube moved at least --min_move (3 cm) between frames s and g, and
  - at frame g the tool is clear of the cube (>= 5 cm away sideways, or >= 8 cm above the floor), so
    the goal image shows where the cube is rather than the tool pushing it;
g is drawn at random among those frames. Frames s..g-1 are stored with the camera image, the goal image
(frame g), the tip position (state), the executed 3-D action and the fixed prompt. The next window
starts at g; when no g qualifies, the start moves on by 10 steps. Windows where only the arm moves
are not used: without the cube moving they say nothing about pushing. Runs in the openpi environment
(lerobot, h5py, hdf5plugin). Writes <HF_LEROBOT_HOME>/<repo_id> and a report next to it.
"""
import argparse
import json
import os
import shutil
import sys
import time

import numpy as np

os.environ["VLA_ROBOT"] = "iiwa"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vla_io import ACTION_DIM, FPS, PROMPT, STATE_DIM  # noqa: E402

KEYS = ["action", "proprio", "privileged_block_0_pos"]


def windows(tip, cube, rng, min_len=20, max_len=60, min_move=0.03, clear_xy=0.05, clear_z=0.08, skip=10):
    """(start, goal) index pairs for one episode (tip and cube positions, one row per step)."""
    n = len(tip)
    clear = (np.linalg.norm(tip[:, :2] - cube[:, :2], axis=1) >= clear_xy) | (tip[:, 2] >= clear_z)
    out, s = [], 0
    while s + min_len < n:
        g = np.arange(s + min_len, min(s + max_len, n - 1) + 1)
        ok = g[clear[g] & (np.linalg.norm(cube[g, :2] - cube[s, :2], axis=1) >= min_move)]
        if len(ok):
            gi = int(rng.choice(ok))
            out.append((s, gi))
            s = gi
        else:
            s += skip
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--h5", required=True)
    p.add_argument("--repo_id", default="local/iiwa_push_goal")
    p.add_argument("--episodes", type=int, default=None, help="first N episodes (default: all)")
    p.add_argument("--min_move", type=float, default=0.03)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--writer_threads", type=int, default=8)
    p.add_argument("--writer_processes", type=int, default=4)
    a = p.parse_args()

    import h5py
    import hdf5plugin  # noqa: F401  (Blosc filter for the pixels)
    from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME, LeRobotDataset

    out = HF_LEROBOT_HOME / a.repo_id
    if out.exists():
        shutil.rmtree(out)
    ds = LeRobotDataset.create(
        repo_id=a.repo_id, robot_type="kuka_iiwa14", fps=FPS,
        features={
            "image": {"dtype": "image", "shape": (224, 224, 3), "names": ["height", "width", "channel"]},
            "goal_image": {"dtype": "image", "shape": (224, 224, 3), "names": ["height", "width", "channel"]},
            "state": {"dtype": "float32", "shape": (STATE_DIM,), "names": ["state"]},
            "actions": {"dtype": "float32", "shape": (ACTION_DIM,), "names": ["actions"]},
        },
        image_writer_threads=a.writer_threads, image_writer_processes=a.writer_processes,
    )

    rng = np.random.default_rng(a.seed)
    lengths, moves = [], []
    t0 = time.time()
    with h5py.File(a.h5, "r") as f:
        ep_len, ep_off = f["ep_len"][:], f["ep_offset"][:]
        n_eps = len(ep_len) if a.episodes is None else min(a.episodes, len(ep_len))
        for e in range(n_eps):
            o, n = int(ep_off[e]), int(ep_len[e])
            m = {k: f[k][o:o + n] for k in KEYS}
            wins = windows(np.asarray(m["proprio"], np.float64), np.asarray(m["privileged_block_0_pos"]), rng,
                           min_move=a.min_move)
            if not wins:
                continue
            pix = f["pixels"][o:o + n]
            for s, g in wins:
                for t in range(s, g):
                    ds.add_frame({"image": pix[t], "goal_image": pix[g],
                                  "state": np.asarray(m["proprio"][t], np.float32).reshape(STATE_DIM),
                                  "actions": np.asarray(m["action"][t], np.float32).reshape(ACTION_DIM),
                                  "task": PROMPT})
                ds.save_episode()
                lengths.append(g - s)
                moves.append(float(np.linalg.norm(m["privileged_block_0_pos"][g, :2] - m["privileged_block_0_pos"][s, :2])))
            if (e + 1) % 100 == 0:
                rate = (e + 1) / (time.time() - t0)
                print(f"episode {e + 1}/{n_eps}: {len(lengths)} windows, {sum(lengths)} frames, "
                      f"{rate:.2f} episodes/s, ~{(n_eps - e - 1) / rate / 60:.0f} min left", flush=True)

    report = {"source": os.path.abspath(a.h5), "episodes_read": n_eps, "windows": len(lengths),
              "frames": int(sum(lengths)),
              "window_length": {"mean": float(np.mean(lengths)), "min": int(np.min(lengths)), "max": int(np.max(lengths))},
              "cube_move_cm": {"mean": 100 * float(np.mean(moves)), "median": 100 * float(np.median(moves))},
              "minutes": (time.time() - t0) / 60}
    json.dump(report, open(str(out) + "_report.json", "w"), indent=1)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
