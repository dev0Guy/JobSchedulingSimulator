"""Plot mean completion time and makespan against the number of jobs.

usage: python paper/plot_scale.py OUT.png N1=eval1.json N2=eval2.json ...
Uses the first --seeds episodes of each file (same seeds for every N).
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("runs", nargs="+", help="N=path.json")
ap.add_argument("--seeds", type=int, default=500)
ap.add_argument("--metrics", default="completion,makespan")
ap.add_argument("--policies", default="ppo,tetris,fifo,best_fit,random")
args = ap.parse_args()

runs = sorted((int(n), p) for n, p in (r.split("=", 1) for r in args.runs))
pols = args.policies.split(",")
data = {}  # (policy, metric) -> list of (mean, sem) per N
for n, path in runs:
    eps = json.load(open(path))["episodes"]
    for pol in pols:
        name = pol if pol in eps else next(k for k in eps if k.startswith(pol))  # ppo_tour20 etc.
        for m in ("completion", "makespan"):
            v = np.array([e[m] for e in eps[name][: args.seeds]], float)
            data.setdefault((pol, m), []).append((v.mean(), v.std(ddof=1) / np.sqrt(len(v))))

xs = [n for n, _ in runs]
TITLES = {"completion": "Mean completion time per job (ticks)", "makespan": "Makespan (ticks)"}
metrics = args.metrics.split(",")
fig, axes = plt.subplots(1, len(metrics), figsize=(5.5 * len(metrics) + 1, 4.2), squeeze=False)
axes = axes[0]
for ax, m in zip(axes, metrics):
    title = TITLES[m]
    for pol in pols:
        mean, sem = np.array(data[(pol, m)]).T
        ax.errorbar(xs, mean, yerr=1.96 * sem, marker="o", capsize=3, label=pol,
                    lw=2.5 if pol == "ppo" else 1.5)
    ax.set_xlabel("number of jobs")
    ax.set_title(title)
    ax.set_xticks(xs)
    ax.grid(alpha=0.3)
axes[0].legend()
fig.suptitle(f"packing_small, PPO trained on 20 jobs (tournament above 20), {args.seeds} seeds, 95% CI")
fig.tight_layout()
fig.savefig(args.out, dpi=150)
print("saved", args.out)
