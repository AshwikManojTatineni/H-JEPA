"""Benchmark table (Cube pose, or an iiwa 14 task set): success rate per method and band, mean +- SE over seeds.

Reads <root>/<method>[_s<seed>]/episodes.jsonl (bench/harness.py) or metrics.yaml (the authors'
eval.py, whose episode_successes follow the task order) and the task list <tasks>.json for bands.
Standard library only, so it also runs on a login node:
    python3 bench/summary.py   # defaults: /scratch/$USER/hjepa_work/bench/{results/cube_pose_v1,cube_pose_v1.json}
"""
import argparse
import json
import math
import os
import re
from collections import defaultdict

W = os.path.join("/scratch", os.environ.get("USER", ""), "hjepa_work", "bench")
p = argparse.ArgumentParser()
p.add_argument("--root", default=os.path.join(W, "results", "cube_pose_v1"))
p.add_argument("--tasks", default=os.path.join(W, "cube_pose_v1.json"))
p.add_argument("--out", default=None)
a = p.parse_args()

info = json.load(open(a.tasks))
bands = [t["band"] for t in info["tasks"]]
order = list(dict.fromkeys(bands))
NAMES = {"oracle": "Scripted expert (privileged state; reference)", "random": "Random actions (floor)",
         "lewm": "LeWM (flat JEPA planning)", "hjepa_l2": "H-JEPA 2-level", "hjepa_l3": "H-JEPA 3-level",
         "hjepa_l4": "H-JEPA 4-level", "hwm_l2": "HWM 2-level", "hwm_l3": "HWM 3-level", "hwm_l4": "HWM 4-level"}


def successes(d):
    ep = os.path.join(d, "episodes.jsonl")
    if os.path.exists(ep):
        recs = {r["task"]: r for r in map(json.loads, open(ep))}
        if len(recs) < len(bands):
            return None  # still running
        return [bool(recs[i]["success"]) for i in range(len(bands))], [recs[i]["steps"] for i in range(len(bands))]
    m = os.path.join(d, "metrics.yaml")
    if os.path.exists(m):
        text = open(m).read()
        block = re.search(r"^episode_successes:\n((?:- .*\n?)+)", text, re.M)
        if not block:
            return None
        s = [line[2:].strip().lower() == "true" for line in block.group(1).splitlines()]
        return (s, None) if len(s) == len(bands) else None
    return None


runs = defaultdict(list)
for name in sorted(os.listdir(a.root)) if os.path.isdir(a.root) else []:
    r = successes(os.path.join(a.root, name))
    if r is not None:
        runs[re.sub(r"_s\d+$", "", name)].append(r)


def mean_se(xs):
    m = sum(xs) / len(xs)
    if len(xs) < 2:
        return f"{m:.1f}"
    se = math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1) / len(xs))
    return f"{m:.1f} ± {se:.1f}"


counts = {b: bands.count(b) for b in order}
head = ["Method", "seeds", "all"] + [f"{b} ({counts[b]})" for b in order]
lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
def label(method):
    if method.startswith("pi05_"):
        return f"π0.5 fine-tuned ({method[5:]})"
    return NAMES.get(method, method)


for method, rs in sorted(runs.items(), key=lambda kv: list(NAMES).index(kv[0]) if kv[0] in NAMES else 99):
    row = [label(method), str(len(rs)), mean_se([100 * sum(s) / len(s) for s, _ in rs])]
    for b in order:
        idx = [i for i, x in enumerate(bands) if x == b]
        row.append(mean_se([100 * sum(s[i] for i in idx) / len(idx) for s, _ in rs]))
    lines.append("| " + " | ".join(row) + " |")

if info.get("env") == "iiwa" and info.get("kind") == "offset":
    about = (f"KUKA iiwa 14 pushing, {info['benchmark']}: start and goal are frames 25 steps apart in held-out "
             f"babbling, budget {info['eval_budget']} steps. Success: cube within 4 cm of the goal position.")
elif info.get("env") == "iiwa":
    about = (f"KUKA iiwa 14 pushing, {info['benchmark']}: bands are start-to-goal distances near 4-8 cm, mid 8-15 cm, "
             f"far 15-25 cm, budget {info['eval_budget']} steps. Success: cube within 4 cm of the goal position.")
else:
    about = ("Cube pose benchmark. Bands are start-to-goal distances: near 6-10 cm, mid 10-20 cm, far 20-35 cm. "
             "Success: cube within 4 cm of the goal (the environment's own test).")
text = (f"# {info.get('benchmark', 'Benchmark')}: success rate (%), {len(bands)} tasks\n\n"
        f"{about} Mean ± SE over seeds.\n\n" + "\n".join(lines) + "\n")
print(text)
if a.out:
    open(a.out, "w", encoding="utf-8").write(text)
