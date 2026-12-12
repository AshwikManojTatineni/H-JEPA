"""Collect every run under a results directory into tables and figures.

  python scripts/report.py --results logs/results/<date>_<env>

Writes summary.md and:
  success_vs_depth.png  planning success per model and depth, mean +- SE over seeds (Fig. 6 bottom)
  probe_nmse.png        probe NMSE per entity and level (Fig. 4)
  training_curves.png   per-level prediction and SIGReg terms over training (Fig. 10)
"""
import argparse
import glob
import json
import os
import re
from collections import defaultdict

import numpy as np


def mean_se(x):
    x = np.asarray(x, float)
    return x.mean(), (x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0)


def load_runs(root):
    runs = []
    for d in sorted(glob.glob(os.path.join(root, "runs", "*"))):
        m = re.match(r"(\w+?)_L(\d)_s(\d+)$", os.path.basename(d))
        if not m:
            continue
        r = {"dir": d, "model": m[1], "levels": int(m[2]), "seed": int(m[3])}
        for name in ("plan_final", "probe", "ablation"):
            f = os.path.join(d, name + ".json")
            if os.path.exists(f):
                with open(f) as fh:
                    r[name] = json.load(fh)
        f = os.path.join(d, "train.jsonl")
        if os.path.exists(f):
            with open(f) as fh:
                r["train"] = [json.loads(l) for l in fh if l.strip()]
        runs.append(r)
    return runs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", required=True)
    a = p.parse_args()
    runs = load_runs(a.results)
    if not runs:
        print("no runs found under", a.results)
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lines = [f"# H-JEPA results: {os.path.basename(a.results.rstrip('/'))}", ""]

    # Planning success per model and depth.
    succ = defaultdict(list)
    for r in runs:
        if "plan_final" in r:
            succ[(r["model"], r["levels"])].append(100 * r["plan_final"]["success_rate"])
    if succ:
        lines += ["## Planning success (%, mean ± SE over seeds)", "", "| model | levels | success | seeds |",
                  "|---|---|---|---|"]
        for (m, L), v in sorted(succ.items()):
            mu, se = mean_se(v)
            lines.append(f"| {m} | {L} | {mu:.1f} ± {se:.1f} | {len(v)} |")
        lines.append("")
        fig, ax = plt.subplots(figsize=(5, 3.5))
        flat = succ.get(("lewm", 1))
        for m, color in (("hjepa", "C0"), ("hwm", "C2")):
            pts = sorted((L, mean_se(v)) for (mm, L), v in succ.items() if mm == m)
            if flat:
                pts = [(1, mean_se(flat))] + pts
            if pts:
                ax.errorbar([p[0] for p in pts], [p[1][0] for p in pts], [p[1][1] for p in pts],
                            marker="o", capsize=3, color=color, label="H-JEPA" if m == "hjepa" else "HWM")
        if flat:
            mu, se = mean_se(flat)
            ax.errorbar([1], [mu], [se], marker="s", color="k", capsize=3, label="LeWM (flat)", zorder=5)
        ax.set(xlabel="number of levels", ylabel="success rate (%)", ylim=(0, 100), xticks=[1, 2, 3, 4])
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(os.path.join(a.results, "success_vs_depth.png"), dpi=150)

    # Cost ablation.
    abl = defaultdict(lambda: defaultdict(list))
    for r in runs:
        if r["model"] == "hjepa" and "ablation" in r:
            for k, v in r["ablation"].items():
                abl[r["levels"]][k].append(100 * v["success_rate"])
    if abl:
        depths = sorted(abl)
        lines += ["## Changing only the cost (flat level-1 planning, %, Table 1)", "",
                  "| cost space | " + " | ".join(f"{L} levels" for L in depths) + " |",
                  "|---|" + "---|" * len(depths)]
        for k in range(1, max(depths) + 1):
            cells = []
            for L in depths:
                v = abl[L].get(f"L{k}")
                cells.append(("%.1f ± %.1f" % mean_se(v)) if v else "–")
            lines.append(f"| {'native L1' if k == 1 else f'L{k} projection'} | " + " | ".join(cells) + " |")
        cells = []
        for L in depths:
            v = succ.get(("hjepa", L))
            cells.append(("%.1f ± %.1f" % mean_se(v)) if v else "–")
        lines += ["| hierarchical | " + " | ".join(cells) + " |", ""]

    # Probes.
    probes = defaultdict(lambda: defaultdict(list))
    for r in runs:
        if r["model"] == "hjepa" and "probe" in r and r["levels"] == max(x["levels"] for x in runs if x["model"] == "hjepa"):
            for ent, vals in r["probe"]["nmse"].items():
                for l, v in enumerate(vals):
                    probes[ent][l + 1].append(v)
    if probes:
        lines += ["## Probe NMSE per level (deepest H-JEPA, mean ± SE)", "",
                  "| entity | " + " | ".join(f"L{l}" for l in sorted(next(iter(probes.values())))) + " |",
                  "|---|" + "---|" * len(next(iter(probes.values())))]
        fig, ax = plt.subplots(figsize=(5, 3.5))
        for ent, by in probes.items():
            ls = sorted(by)
            ms = [mean_se(by[l]) for l in ls]
            lines.append(f"| {ent} | " + " | ".join(f"{m:.3f} ± {s:.3f}" for m, s in ms) + " |")
            ax.errorbar(ls, [m for m, _ in ms], [s for _, s in ms], marker="o", capsize=3, label=ent)
        ax.set(xlabel="level", ylabel="probe NMSE", ylim=(0, 1.05), xticks=ls)
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(os.path.join(a.results, "probe_nmse.png"), dpi=150)
        lines.append("")

    # Training curves of the deepest H-JEPA, first seed.
    deep = [r for r in runs if r["model"] == "hjepa" and r.get("train")]
    if deep:
        r = max(deep, key=lambda r: (r["levels"], -r["seed"]))
        tr = [x for x in r["train"] if x.get("split") != "val"]
        fig, axs = plt.subplots(1, 2, figsize=(9, 3.3))
        for l in range(1, r["levels"] + 1):
            st = [x["step"] for x in tr if f"l{l}/pred" in x]
            axs[0].semilogy(st, [x[f"l{l}/pred"] for x in tr if f"l{l}/pred" in x], label=f"level {l}")
            axs[1].semilogy(st, [x[f"l{l}/sigreg"] for x in tr if f"l{l}/sigreg" in x], label=f"level {l}")
        axs[0].set(xlabel="step", ylabel="prediction loss")
        axs[1].set(xlabel="step", ylabel="SIGReg statistic")
        axs[0].legend(frameon=False)
        fig.suptitle(f"{os.path.basename(r['dir'])}")
        fig.tight_layout()
        fig.savefig(os.path.join(a.results, "training_curves.png"), dpi=150)
        last = tr[-1]
        lines += ["## Final training losses", "", f"`{os.path.basename(r['dir'])}` at step {last['step']}: " +
                  ", ".join(f"{k}={last[k]:.4g}" for k in sorted(last) if "/" in k), ""]

    with open(os.path.join(a.results, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
