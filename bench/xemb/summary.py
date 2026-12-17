"""Cross-embodiment table: success rate per method and arm, on the tasks every arm can do (docs/cross_embodiment.md).

    python3 bench/xemb/summary.py [--bench /scratch/$USER/hjepa_work/bench] [--out logs/xemb/summary.md]

Reads <bench>/xemb_<set>_<arm>.json (task lists from bench/xemb/make_tasks.py, each task with its
source_task) and <bench>/results/xemb_<set>_<arm>/<method>[_s<seed>]/ (episodes.jsonl from the harness,
or metrics.yaml from the authors' eval.py). For each task set, the main number is the success rate on
the source tasks that every arm kept, so the arms are compared on the same tasks; the number in
brackets is on all the tasks that arm kept. Mean over seeds. Standard library only (runs on a login node).
"""
import argparse
import json
import os
import re
from collections import defaultdict

ARMS = ["ur5e", "iiwa14", "panda"]
SETS = {"official": "Official Cube tasks (goal 20 steps ahead, 30 steps)", "pose": "Cube pose benchmark (100 steps)"}
NAMES = {"oracle": "Scripted expert (true poses; reference)", "random": "Random actions (floor)",
         "lewm": "LeWM (flat)", "hjepa_l3": "H-JEPA 3-level (released, UR5e only)",
         "hjepa_l3_ft_panda": "H-JEPA 3-level, fine-tuned on the Franka"}
LOWS = {"": "A: arm IK", "_selfmodel": "B: babbled body model"}


def label(method):
    """Row label: model and low-level layer (results named <model>[_selfmodel])."""
    base, low = (method[:-len("_selfmodel")], "_selfmodel") if method.endswith("_selfmodel") else (method, "")
    name = NAMES.get(base, f"π0.5 fine-tuned on Cube ({base[5:]})" if base.startswith("pi05_") else base)
    return f"{name} | {LOWS[low]}"


def order(methods):
    known = [m for b in NAMES for m in (b, b + "_selfmodel") if m in methods]
    return known + sorted(m for m in methods if m not in known)


def per_task(d, n):
    ep = os.path.join(d, "episodes.jsonl")
    if os.path.exists(ep):
        recs = {r["task"]: bool(r["success"]) for r in map(json.loads, open(ep))}
        return [recs[i] for i in range(n)] if len(recs) >= n else None
    m = os.path.join(d, "metrics.yaml")
    if os.path.exists(m):
        block = re.search(r"^episode_successes:\n((?:- .*\n?)+)", open(m).read(), re.M)
        s = [line[2:].strip().lower() == "true" for line in block.group(1).splitlines()] if block else []
        return s if len(s) == n else None
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bench", default=os.path.join("/scratch", os.environ.get("USER", ""), "hjepa_work", "bench"))
    p.add_argument("--out", default=None)
    a = p.parse_args()
    lines = ["# Cube planners on other arms: success rate (%)", "",
             "Main number: tasks every arm can reach (the same tasks for all three); in brackets: all tasks that "
             "arm can reach. Mean over seeds. Low-level layer: A = OGBench's controller with the arm's own IK; "
             "B = the same controller through the body model the arm fitted from its own motor babbling. "
             "See docs/cross_embodiment.md.", ""]
    for key, title in SETS.items():
        sources, sets = {}, {}
        for arm in ARMS:
            j = os.path.join(a.bench, f"xemb_{key}_{arm}.json")
            if os.path.exists(j):
                info = json.load(open(j))
                sources[arm] = [t["source_task"] for t in info["tasks"]]
                sets[arm] = info
        if not sources:
            continue
        common = set.intersection(*(set(v) for v in sources.values())) if len(sources) == len(ARMS) else set()
        runs = defaultdict(lambda: defaultdict(list))  # method -> arm -> [per-task lists]
        for arm, src in sources.items():
            root = os.path.join(a.bench, "results", f"xemb_{key}_{arm}")
            for name in sorted(os.listdir(root)) if os.path.isdir(root) else []:
                s = per_task(os.path.join(root, name), len(src))
                if s is not None:
                    runs[re.sub(r"_s\d+$", "", name)][arm].append(s)
        lines += [f"## {title}", "", f"Tasks every arm can do: {len(common)}; per arm: " +
                  ", ".join(f"{arm} {len(src)}" for arm, src in sources.items()), "",
                  "| Method | Low level | " + " | ".join(ARMS) + " |", "|---|---|" + "---|" * len(ARMS)]
        for method in order(runs):
            row = [label(method)]
            for arm in ARMS:
                rs = runs[method].get(arm)
                if not rs:
                    row.append("–")
                    continue
                src = sources[arm]
                idx = [i for i, s in enumerate(src) if s in common]
                main = sum(100 * sum(r[i] for i in idx) / max(len(idx), 1) for r in rs) / len(rs)
                full = sum(100 * sum(r) / len(r) for r in rs) / len(rs)
                row.append(f"{main:.0f} ({full:.0f})" + (f" ×{len(rs)} seeds" if len(rs) > 1 else ""))
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")
    text = "\n".join(lines)
    print(text)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        open(a.out, "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
