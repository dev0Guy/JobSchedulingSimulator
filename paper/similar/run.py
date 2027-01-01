"""Train and test the methods of eight papers on the same problem.

    zig build lib
    export PYTHONPATH=python:paper/similar
    python paper/similar/run.py --method slim2024 --iters 300
    python paper/similar/run.py --method all --iters 300 --tests 200

`sgbs2022` has no training of its own: it searches with a trained policy
(--base, default slim2024; trained first if its weights are missing).
Weights and results go to paper/out/similar/ (ignored by git).
"""
import argparse
import importlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from common import env_kw, evaluate
from sched_env import SchedEnv

TRAINED = ["chen2017", "deephcm2025", "gergely2024", "scarl2019", "mrsch2022", "cvdrl2025", "slim2024"]
METHODS = TRAINED + ["sgbs2022"]
RULES = ["knapsack", "tetris", "lpt", "packer", "sjf", "fifo", "best_fit", "random"]


def build(name: str, kw: dict):
    d = SchedEnv(**kw).dims
    return importlib.import_module(name).Net(d.n_machines, d.max_jobs, d.n_res, d.n_ticks)


def trained(name, kw, iters, seed, out: Path):
    tag = "_".join(str(x) for x in (name, kw["max_jobs"], kw["n_res"], kw["machines"].replace(":", "-").replace(",", "-"), iters, seed))
    path = out / f"{tag}.pt"
    torch.manual_seed(seed)
    net = build(name, kw)
    if path.exists():
        net.load_state_dict(torch.load(path))
    else:
        t = time.time()
        net.fit(kw, iters, seed)
        print(f"  trained in {time.time() - t:.0f} s")
        torch.save(net.state_dict(), path)
    return net.eval()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--method", default="all", choices=METHODS + ["all"])
    p.add_argument("--jobs", type=int, default=20)
    p.add_argument("--machines", type=int, default=2)
    p.add_argument("--res", type=int, default=2)
    p.add_argument("--heavy", action="store_true", help="main resource 50-100%%, others 10-20%%")
    p.add_argument("--iters", type=int, default=300)
    p.add_argument("--tests", type=int, default=200)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--base", default="slim2024", choices=TRAINED, help="policy that sgbs2022 searches with")
    p.add_argument("--out", type=Path, default=Path("paper/out/similar"))
    a = p.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    kw = env_kw(a.jobs, a.machines, a.res, a.heavy)
    result = {}
    env = SchedEnv(**kw)
    for r in RULES:  # built into the simulator
        result[r] = np.array([env.run_policy(r, 10**12 + i)["makespan"] for i in range(a.tests)], float)
    for m in METHODS if a.method == "all" else [a.method]:
        print(m, flush=True)
        if m == "sgbs2022":
            policy = importlib.import_module(m).Search(trained(a.base, kw, a.iters, a.seed, a.out))
        else:
            policy = trained(m, kw, a.iters, a.seed, a.out)
        t = time.time()
        result[m] = evaluate(policy.act, kw, a.tests)
        print(f"  test makespan {result[m].mean():.2f} ({(time.time() - t) / a.tests * 1000:.0f} ms per episode)", flush=True)
    print(f"\n{'method':14s} makespan  minus tetris (95% interval)")
    for m, y in sorted(result.items(), key=lambda x: x[1].mean()):
        d = y - result["tetris"]
        print(f"{m:14s} {y.mean():8.2f}  {d.mean():+.2f} +- {1.96 * d.std(ddof=1) / len(d) ** 0.5:.2f}")
    (a.out / f"results_{a.method}_{a.jobs}_{a.seed}.json").write_text(json.dumps({k: v.tolist() for k, v in result.items()}))
    return result


if __name__ == "__main__":
    main()
