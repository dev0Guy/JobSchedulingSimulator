"""Train and test FutureCNN on jobs that all wait at tick 0.

    zig build lib
    export PYTHONPATH=python:paper/futurecnn
    python paper/futurecnn/run.py train --seed 1
    python paper/futurecnn/run.py test --seed 1 --tests 500 --search-tests 200

The defaults are the 200 heavy jobs with 3 resources. Training takes hours; an
interrupted run continues at the step where it stopped. Everything goes to
paper/out/futurecnn/ (ignored by git).
"""
import argparse
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import torch

from learn import load, make_lessons, play, study
from net import FutureCNN
from fastsched import TEST_SEEDS, VAL_SEEDS, env_kw, workloads
from sched_env import SchedEnv
from search import search


def lessons(a, kw, folder, n, first, weights=None):
    folder.mkdir(parents=True, exist_ok=True)
    seeds = [first + i for i in range(n)]
    with mp.get_context("spawn").Pool(a.workers) as p:
        p.map(make_lessons, [(kw, seeds[i::a.workers * 8], folder, weights, a.finishes) for i in range(min(n, a.workers * 8))], chunksize=1)
    return load(folder)


def train(a, kw, out):
    torch.manual_seed(a.seed)
    val = workloads(kw, range(VAL_SEEDS, VAL_SEEDS + a.val))
    block = a.seed * 10**6                                       # training seeds of this run
    print("1. teacher's lessons", flush=True)
    own = lessons(a, kw, out / "teacher", a.lessons, block)
    print(f"   {len(own)} workloads, teacher's makespan {np.mean([d['makespan'] for d in own]):.2f}")
    net = FutureCNN(a.res, kw["n_ticks"])
    if not (out / "copy.done").exists():
        print("2. copy the teacher", flush=True)
        study(net, [own], a.machines, a.copy_minutes, 1e-3, val, out / "copy.pt", a.seed)
        (out / "copy.done").touch()
    net.load_state_dict(torch.load(out / "copy.pt"))
    print("3. the network plays, the teacher corrects", flush=True)
    new = lessons(a, kw, out / "own_play", a.lessons, block + 500_000, str(out / "copy.pt"))
    print("4. study both", flush=True)
    study(net, [own, new], a.machines, a.correct_minutes, 5e-4, val, out / "final.pt", a.seed + 1000)


def test(a, kw, out):
    net = FutureCNN(a.res, kw["n_ticks"])
    net.load_state_dict(torch.load(a.weights or out / "final.pt"))
    env, seeds = SchedEnv(**kw), range(TEST_SEEDS, TEST_SEEDS + a.tests)
    L, U = workloads(kw, seeds)
    r = {k: np.array([env.run_policy(k, s)["makespan"] for s in seeds], float) for k in ("knapsack", "tetris", "lpt", "sjf")}
    r["futurecnn"] = play(net, L, U, a.machines, kw["n_ticks"])[0].numpy()
    show(r, "futurecnn")
    n = min(a.search_tests, a.tests)
    if n:
        r = {}
        for name, policy in (("search, no network", None), ("search, futurecnn", net)):
            t = time.time()
            r[name] = np.array([search(L[i], U[i], a.machines, kw["n_ticks"], policy) for i in range(n)])
            print(f"{name}: {(time.time() - t) / n:.1f} s per workload")
        r["knapsack_search"] = np.array([env.run_policy("knapsack_search", s)["makespan"] for s in seeds[:n]], float)
        show(r, "search, futurecnn")


def show(r, mine):
    print(f"\n{'method':20s} makespan  {mine} minus it (95%)")
    for k, y in sorted(r.items(), key=lambda x: x[1].mean()):
        d = r[mine] - y
        ci = 1.96 * d.std(ddof=1) / len(d) ** 0.5 if len(d) > 1 else 0
        print(f"{k:20s} {y.mean():8.2f}  {d.mean():+.2f} +- {ci:.2f}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["train", "test"])
    p.add_argument("--jobs", type=int, default=200)
    p.add_argument("--machines", type=int, default=2)
    p.add_argument("--res", type=int, default=3)
    p.add_argument("--light", action="store_true", help="main resource 25-50%% instead of 50-100%%")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--workers", type=int, default=mp.cpu_count())
    p.add_argument("--lessons", type=int, default=1400, help="workloads per round of lessons")
    p.add_argument("--finishes", type=int, default=8, help="finishes per action (K)")
    p.add_argument("--copy-minutes", type=float, default=100)
    p.add_argument("--correct-minutes", type=float, default=60)
    p.add_argument("--val", type=int, default=96)
    p.add_argument("--tests", type=int, default=500)
    p.add_argument("--search-tests", type=int, default=200)
    p.add_argument("--weights", type=Path)
    p.add_argument("--out", type=Path, default=Path("paper/out/futurecnn"))
    a = p.parse_args(argv)
    kw = env_kw(a.jobs, a.machines, a.res, not a.light)
    out = a.out / f"{'light' if a.light else 'heavy'}_{a.jobs}_{a.machines}_{a.res}_{a.seed}"
    out.mkdir(parents=True, exist_ok=True)
    (train if a.what == "train" else test)(a, kw, out)


if __name__ == "__main__":
    main()
