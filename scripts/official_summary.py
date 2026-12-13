"""Tabulate planning success of the authors' released checkpoints next to the paper's numbers.

Reads <root>/<env>/<env>_<model>/seed<seed>/eval_<planner>/metrics.yaml (written by their eval.py)
and prints mean +- standard error over the seeds found, beside the values in their docs/RESULTS.md.
Standard library only, so it also runs on a login node:  python3 scripts/official_summary.py
"""
import argparse
import math
import os
import re

MODELS = ["lewm", "hjepa_l2", "hjepa_l3", "hjepa_l4", "hwm_l2", "hwm_l3", "hwm_l4"]
NAMES = {"lewm": "LeWM", "hjepa_l2": "H-JEPA 2", "hjepa_l3": "H-JEPA 3", "hjepa_l4": "H-JEPA 4",
         "hwm_l2": "HWM 2", "hwm_l3": "HWM 3", "hwm_l4": "HWM 4"}
ENVS = {"ant": "Visual AntMaze", "fourroom": "FourRoom Distractors", "cube": "OGBench Cube", "pusht": "Push-T"}

# Figure 6 (bottom), success % mean +- SE over seeds 42-44 (their docs/RESULTS.md)
PAPER = {
    "ant": ["18.0 ± 3.5", "39.3 ± 3.7", "73.3 ± 3.5", "67.3 ± 2.4", "34.0 ± 1.2", "38.7 ± 3.5", "14.0 ± 2.0"],
    "fourroom": ["40.7 ± 6.8", "81.3 ± 6.7", "96.0 ± 1.1", "88.0 ± 2.3", "75.3 ± 3.3", "99.3 ± 0.7", "92.7 ± 4.4"],
    "cube": ["32.0 ± 6.1", "47.3 ± 2.7", "60.0 ± 5.0", "62.7 ± 2.4", "46.7 ± 2.9", "53.3 ± 5.2", "34.0 ± 3.1"],
    "pusht": ["40.0 ± 2.3", "45.3 ± 1.3", "17.3 ± 3.5", "0.7 ± 0.7", "42.0 ± 6.4", "12.0 ± 2.0", "0.0 ± 0.0"],
}
# Tables 1 and 9: level-1 planning, cost in level k (native L1 = flat planner)
PAPER_LADDER = {
    "ant": {2: ["23.3 ± 3.3", "31.3 ± 2.7"], 3: ["16.7 ± 1.8", "20.7 ± 4.8", "22.0 ± 2.3"],
            4: ["10.0 ± 0.0", "20.7 ± 1.8", "21.3 ± 4.7", "26.7 ± 2.9"]},
    "fourroom": {2: ["9.3 ± 0.7", "38.7 ± 6.6"], 3: ["43.3 ± 8.7", "65.3 ± 5.5", "71.3 ± 4.1"],
                 4: ["68.7 ± 4.7", "72.0 ± 3.1", "66.0 ± 3.1", "70.7 ± 2.7"]},
    "cube": {2: ["24.0 ± 1.2", "13.3 ± 0.7"], 3: ["24.7 ± 1.3", "28.0 ± 4.2", "14.0 ± 3.5"],
             4: ["26.7 ± 2.7", "25.3 ± 2.4", "12.0 ± 2.0", "12.0 ± 2.3"]},
    "pusht": {2: ["36.7 ± 1.8", "38.0 ± 3.1"], 3: ["30.7 ± 1.8", "28.0 ± 4.0", "24.7 ± 4.1"],
              4: ["1.3 ± 0.7", "1.3 ± 0.7", "0.7 ± 0.7", "1.3 ± 1.3"]},
}


def success(path):
    """success_rate from a metrics.yaml (a flat 'key: value' file), or None."""
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                m = re.match(r"^success_rate:\s*([-+0-9.eE]+)", line)
                if m:
                    return float(m.group(1))
    except OSError:
        pass
    return None


def cell(root, env, model, plan):
    base = os.path.join(root, env, f"{env}_{model}")
    vals = []
    if os.path.isdir(base):
        for seed in sorted(os.listdir(base)):
            v = success(os.path.join(base, seed, f"eval_{plan}", "metrics.yaml"))
            if v is not None:
                vals.append(v)
    if not vals:
        return "–"
    mean = sum(vals) / len(vals)
    if len(vals) == 1:
        return f"{mean:.1f} (1 seed)"
    se = math.sqrt(sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)) / math.sqrt(len(vals))
    return f"{mean:.1f} ± {se:.1f}" + ("" if len(vals) == 3 else f" ({len(vals)} seeds)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=f"/scratch/{os.environ.get('USER', '')}/hjepa_work/official/home/ckpts")
    p.add_argument("--out", default="logs/official/summary.md")
    a = p.parse_args()

    envs = [e for e in ENVS if os.path.isdir(os.path.join(a.root, e))]
    lines = ["# Released H-JEPA checkpoints, evaluated with the authors' code", "",
             "Planning success (%), mean ± SE over the seeds evaluated so far; *paper* rows are their "
             "docs/RESULTS.md. Model and planner seeds are paired; 50 fixed tasks per environment.", "",
             "## Depth comparison (Figure 6)", "",
             "| | | " + " | ".join(NAMES[m] for m in MODELS) + " |",
             "|---|---|" + "---|" * len(MODELS)]
    for env in envs:
        ours = [cell(a.root, env, m, "flat" if m == "lewm" else "l" + m[-1]) for m in MODELS]
        lines.append(f"| {ENVS[env]} | here | " + " | ".join(ours) + " |")
        lines.append("| | *paper* | " + " | ".join(f"*{v}*" for v in PAPER[env]) + " |")

    ladder = []
    for env in envs:
        for n in (2, 3, 4):
            plans = ["flat"] + [f"l{k}_project" for k in range(2, n + 1)]
            ours = [cell(a.root, env, f"hjepa_l{n}", pl) for pl in plans]
            if all(v == "–" for v in ours):
                continue
            pad = [""] * (4 - n)
            ladder.append(f"| {ENVS[env]} | {n} levels | here | " + " | ".join(ours + pad) + " |")
            ladder.append("| | | *paper* | " + " | ".join([f"*{v}*" for v in PAPER_LADDER[env][n]] + pad) + " |")
    if ladder:
        lines += ["", "## Cost ladder (Tables 1 and 9): level-1 planning, cost in level k", "",
                  "| | Model | | Native L1 | L2 cost | L3 cost | L4 cost |", "|---|---|---|---|---|---|---|"]
        lines += ladder

    text = "\n".join(lines) + "\n"
    print(text)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(text)


if __name__ == "__main__":
    main()
