"""Exact minimum total completion time for small batch workloads.

One machine, every job at tick 0, constant demand per resource, no preemption
(packing / packing_small / packing_mixed). Searches all *active* schedules:
there is an optimal schedule in which every job starts at tick 0 or when
another job ends, because the objective only gets worse when a job starts
later. At each such event tick it tries every subset of the waiting jobs that
fits, including starting none and waiting for the next end. Memoized on (waiting
set, running jobs relative to now).

    PYTHONPATH=python:paper python paper/optimum.py --jobs 8 --episodes 200 --out paper/out/opt8.json

The output has the optimum per seed and, for comparison, every built-in policy's
total completion on the same seeds (run in the real engine).
"""
import argparse
import json
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ptrmcts import WORKLOADS, with_jobs, with_reward  # noqa: E402
from sched_env import SchedEnv  # noqa: E402

EVAL_SEED_START = 10**12


def batch_jobs(env: SchedEnv, seed: int):
    """[(duration, demand per resource)] of a batch episode, and the capacity."""
    env.reset(seed=seed)
    raw = env.raw()
    v = np.flatnonzero(raw["valid"])
    assert (raw["arrival"][v] == 0).all(), "batch workloads only"
    cap = env.capacity()
    assert cap.shape[0] == 1, "one machine only"
    jobs = []
    for s in v:
        d = int(raw["duration"][s])
        prof = raw["jobs"][s, :, :d]
        assert (prof == prof[:, :1]).all(), "constant demand only"
        jobs.append((d, tuple(int(x) for x in prof[:, 0])))
    return jobs, tuple(int(c) for c in cap[0])


def optimum(jobs, cap) -> int:
    """Minimum sum over jobs of the completion tick (all arrive at 0)."""
    n, R = len(jobs), len(cap)
    dur = [d for d, _ in jobs]
    dem = [q for _, q in jobs]

    @lru_cache(maxsize=None)
    def best(waiting: int, running: tuple) -> int:
        # running: sorted ((ticks left, demand), ...). Returns the min over
        # waiting jobs of sum (completion - now).
        if not waiting:
            return 0
        used = [sum(q[r] for _, q in running) for r in range(R)]
        idx = [i for i in range(n) if waiting >> i & 1]
        res = float("inf")

        def rec(k: int, chosen: list, used: list):
            nonlocal res
            if k == len(idx):
                if not chosen and not running:
                    return  # nothing running and nothing started: no progress
                started = sum(dur[i] for i in chosen)
                rest = waiting
                run = list(running)
                for i in chosen:
                    rest &= ~(1 << i)
                    run.append((dur[i], dem[i]))
                if not rest:
                    res = min(res, started)
                    return
                step = min(t for t, _ in run)  # next end
                nxt = tuple(sorted((t - step, q) for t, q in run if t > step))
                res = min(res, started + step * bin(rest).count("1") + best(rest, nxt))
                return
            rec(k + 1, chosen, used)  # don't start idx[k] now
            i = idx[k]
            if all(used[r] + dem[i][r] <= cap[r] for r in range(R)):
                rec(k + 1, chosen + [i], [used[r] + dem[i][r] for r in range(R)])

        rec(0, [], used)
        return res

    return best((1 << n) - 1, ())


def greedy_sjf(jobs, cap) -> int:
    """sjf in the same event model (shortest that fits, ties oldest): checks the solver's model against the engine."""
    n, R = len(jobs), len(cap)
    waiting, running, t, total = list(range(n)), [], 0, 0
    while waiting:
        used = [sum(jobs[i][1][r] for _, i in running) for r in range(R)]
        for i in sorted(waiting, key=lambda i: (jobs[i][0], i)):
            if all(used[r] + jobs[i][1][r] <= cap[r] for r in range(R)):
                running.append((t + jobs[i][0], i))
                used = [used[r] + jobs[i][1][r] for r in range(R)]
                total += t + jobs[i][0]
        waiting = [i for i in waiting if i not in {j for _, j in running}]
        if waiting:
            t = min(e for e, _ in running if e > t)
            running = [(e, i) for e, i in running if e > t]
    return total


def engine_total(env: SchedEnv, seed: int, policy: str) -> int:
    """Total completion of a built-in policy in the real engine (= minus the completion return)."""
    env.reset(seed=seed)
    total, done = 0.0, False
    while not done:
        _, r, term, trunc, _ = env.step(env.policy_action(policy))
        total += r
        done = term or trunc
    return int(round(-total))


def ppo_total(env: SchedEnv, seed: int, model) -> int:
    """Total completion of a PPO model, greedy (deterministic)."""
    obs, _ = env.reset(seed=seed)
    total, done = 0.0, False
    while not done:
        a = int(model.predict(obs, action_masks=env.action_masks(), deterministic=True)[0])
        obs, r, term, trunc, _ = env.step(a)
        total += r
        done = term or trunc
    return int(round(-total))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workload", default="packing_mixed", choices=[w for w in WORKLOADS if w.startswith("packing")])
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--seed-start", type=int, default=EVAL_SEED_START)
    ap.add_argument("--policies", default="sjf,area_first,sjf_tetris,tetris_srpt,fifo,tetris")
    ap.add_argument("--ppo", default=None,
                    help="also run this PPO model (ppo.py .zip with its .json); its job slots may exceed --jobs")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    env_kw = with_reward(with_jobs(WORKLOADS[args.workload], args.jobs), "completion")
    env = SchedEnv(**env_kw)
    pols = args.policies.split(",")
    ppo = None
    if args.ppo:
        from sb3_contrib import MaskablePPO
        meta = json.loads(Path(args.ppo).with_suffix(".json").read_text())
        W = meta["env"]["max_jobs"]
        if W < args.jobs:
            raise SystemExit(f"the PPO model has {W} job slots, fewer than --jobs {args.jobs}")
        ppo = MaskablePPO.load(args.ppo, device=args.device)
        ppo_env = SchedEnv(**{**env_kw, "max_jobs": W})  # same jobs, empty slots padded
        pols = pols + ["ppo"]
    rows = []
    t0 = time.time()
    for k in range(args.episodes):
        seed = args.seed_start + k
        jobs, cap = batch_jobs(env, seed)
        opt = optimum(jobs, cap)
        row = {"seed": seed, "opt": opt, **{p: engine_total(env, seed, p) for p in pols if p != "ppo"}}
        if ppo is not None:
            assert batch_jobs(ppo_env, seed)[0] == jobs, "padded env must see the same jobs"
            row["ppo"] = ppo_total(ppo_env, seed, ppo)
        g = greedy_sjf(jobs, cap)
        if "sjf" in row and g != row["sjf"]:
            raise SystemExit(f"seed {seed}: solver model sjf {g} != engine sjf {row['sjf']}")
        bad = [p for p in pols if row[p] < opt]
        if bad:
            raise SystemExit(f"seed {seed}: {bad} beat the 'optimum' {opt}: solver bug")
        rows.append(row)
    n = args.jobs
    print(f"{args.workload}, {n} jobs, {len(rows)} seeds from {args.seed_start}, {time.time() - t0:.0f}s")
    opt = np.array([r["opt"] for r in rows], float)
    print(f"{'policy':12s} {'completion/job':>15s} {'gap to opt':>11s} {'optimal in':>11s}")
    print(f"{'optimum':12s} {opt.mean() / n:15.3f} {'':>11s}")
    for p in pols:
        v = np.array([r[p] for r in rows], float)
        print(f"{p:12s} {v.mean() / n:15.3f} {100 * (v.sum() / opt.sum() - 1):10.2f}% "
              f"{(v == opt).sum():6d}/{len(rows)}")
    if args.out:
        Path(args.out).write_text(json.dumps({"env": env_kw, "jobs": n, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
