"""Build the training, validation and probing sources for one environment.

  python scripts/prepare_data.py --env fourroom --data_dir data        # collects 4,250 episodes
  python scripts/prepare_data.py --env antmaze  --data_dir data        # downloads from OGBench
  python scripts/prepare_data.py --env cube     --data_dir data
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hjepa.data import save_source  # noqa: E402


def fourroom(data_dir, episodes, steps):
    from hjepa.envs import fourroom as fr

    # The paper collects 3,750 episodes of 400 steps, trains level 1 on 1.0M transitions and keeps
    # 150 episodes for validation. We also collect a separate probing set (160k / 40k transitions).
    splits = {"fourroom_train": (episodes, 0), "fourroom_val": (150, 1), "fourroom_probe": (500, 2)}
    for name, (n, seed) in splits.items():
        dst = os.path.join(data_dir, name)
        if os.path.exists(os.path.join(dst, "meta.json")):
            print("exists:", dst)
            continue
        t = time.time()
        d = fr.collect(n, steps, seed=seed)
        d["probe_ego"] = d["states"][:, :2]          # slow entity
        d["probe_distractor"] = d["states"][:, 2:]   # fast entity (teleports)
        save_source(dst, d, {"env": "fourroom", "episodes": n, "steps": steps, "seed": seed})
        print(f"wrote {dst}: {n} episodes x {steps} steps in {time.time() - t:.0f}s, "
              f"expert fraction {d['expert'].mean():.2f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--env", required=True, choices=["fourroom", "antmaze", "cube"])
    p.add_argument("--data_dir", default=os.environ.get("HJEPA_DATA", "data"))
    p.add_argument("--episodes", type=int, default=3600, help="FourRoom training episodes")
    p.add_argument("--steps", type=int, default=400, help="FourRoom episode length")
    a = p.parse_args()
    os.makedirs(a.data_dir, exist_ok=True)
    if a.env == "fourroom":
        fourroom(a.data_dir, a.episodes, a.steps)
    else:
        from hjepa.envs.ogbench_envs import prepare
        prepare(a.env, os.path.join(a.data_dir, "ogbench_raw"), a.data_dir)


if __name__ == "__main__":
    main()
