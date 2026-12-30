"""Best possible schedule for larger workloads: jobs arriving over time,
several machines, constant demand (uniform_gamma, uniform_demand, ...).

    pip install ortools
    PYTHONPATH=python:paper python paper/optimal.py --jobs 100 --machines 2 --episodes 20 --time-limit 60

The solver knows the whole episode in advance, including jobs that have not
arrived yet, which no online policy can: its result is the limit of what any
policy could reach, not something a policy is expected to reach.

The problem is NP-hard, so per seed the output has two numbers:

  best   total completion time (completion - arrival) of the best schedule found
  bound  proven: no schedule can be below it. best = bound means optimal.

1. Pricing machine time (lower_bound) gives the bound and rules out start
   ticks that cannot be part of a schedule better than the best heuristic.
2. OR-Tools CP-SAT searches the remaining start ticks and machines, starting
   from the best heuristic schedule. On small instances it also proves the
   optimum; on large ones it only improves the schedule.
3. The schedule found is replayed in the real engine, which must give the same
   total completion time.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ptrmcts import EVAL_SEED_START, WORKLOADS, with_jobs, with_machines, with_rate, with_reward  # noqa: E402
from sched_env import SchedEnv  # noqa: E402

HEURISTICS = "sjf,sjf_best_fit,sjf_tetris,tetris_srpt,area_first,best_fit,fifo,random"


@dataclass(frozen=True)
class Job:
    arrival: int
    dur: int
    demand: tuple[int, ...]


@dataclass
class Schedule:
    start: list[int]
    machine: list[int]

    def total(self, jobs) -> int:
        return sum(s + j.dur - j.arrival for s, j in zip(self.start, jobs))


def slot_jobs(env: SchedEnv) -> dict[int, Job]:
    """Occupied slot -> its job."""
    raw, out = env.raw(), {}
    for s in np.flatnonzero(raw["valid"]):
        d = int(raw["duration"][s])
        prof = raw["jobs"][s, :, :d]
        if not (prof == prof[:, :1]).all():
            raise ValueError("constant demand only")
        out[int(s)] = Job(int(raw["arrival"][s]), d, tuple(int(x) for x in prof[:, 0]))
    return out


def episode_jobs(env: SchedEnv, seed: int) -> tuple[list[Job], tuple[int, ...]]:
    """All jobs of an episode (by waiting until every job has arrived) and the machines' capacity."""
    n = env.dims.max_jobs
    env.reset(seed=seed)
    while len(jobs := slot_jobs(env)) < n:
        _, _, term, trunc, _ = env.step(env.action_space.n - 1)
        if term or trunc:
            raise ValueError(f"only {len(jobs)} of {n} jobs arrived")
    cap = env.capacity()
    if not (cap == cap[:1]).all():
        raise ValueError("identical machines only")
    return sorted(jobs.values(), key=lambda j: (j.arrival, j.dur, j.demand)), tuple(int(c) for c in cap[0])


def policy_schedule(env: SchedEnv, seed: int, policy: str, jobs: list[Job]) -> tuple[Schedule, int]:
    """Schedule of a built-in policy and its total completion time in the engine."""
    M, wait = env.dims.n_machines, env.action_space.n - 1
    left = defaultdict(list)  # equal jobs are interchangeable
    for i, j in enumerate(jobs):
        left[j].append(i)
    sched = Schedule([-1] * len(jobs), [-1] * len(jobs))
    env.reset(seed=seed)
    total, done = 0.0, False
    while not done:
        a = env.policy_action(policy)
        if a != wait:
            i = left[slot_jobs(env)[a // M]].pop()
            sched.start[i], sched.machine[i] = env.raw()["now"], a % M
        _, r, term, trunc, _ = env.step(a)
        total += r
        done = term or trunc
    return sched, int(round(-total))


def replay(env: SchedEnv, seed: int, jobs: list[Job], sched: Schedule) -> int:
    """Play a schedule in the real engine; returns its total completion time."""
    M, wait = env.dims.n_machines, env.action_space.n - 1
    todo = sorted(range(len(jobs)), key=lambda i: sched.start[i])
    env.reset(seed=seed)
    total, done = 0.0, False
    while not done:
        now, a = env.raw()["now"], wait
        if todo and sched.start[todo[0]] <= now:
            i = todo.pop(0)
            if sched.start[i] != now:
                raise RuntimeError(f"job {i}: engine is at tick {now}, schedule starts it at {sched.start[i]}")
            a = next(s for s, j in slot_jobs(env).items() if j == jobs[i]) * M + sched.machine[i]
            if not env.action_masks()[a]:
                raise RuntimeError(f"job {i} does not fit in the engine at tick {now}")
        _, r, term, trunc, _ = env.step(a)
        total += r
        done = term or trunc
    return int(round(-total))


def groups(jobs, cap, limit: int = 300_000) -> np.ndarray:
    """Every maximal set of jobs that fits together on one machine, as a
    (sets, jobs) 0/1 matrix. Few enough to list for ~100 jobs of mean demand 50%."""
    dem = np.array([j.demand for j in jobs])
    n, sets = len(jobs), []

    def rec(chosen: list[int], left: np.ndarray, first: int):
        room = (dem <= left).all(1)
        room[chosen] = False
        if chosen and not room.any():
            sets.append(chosen)
            if len(sets) > limit:
                raise ValueError(f"over {limit} groups of jobs fit on a machine: too many jobs (or too small) for the bound")
        for i in np.flatnonzero(room[first:]) + first:
            rec(chosen + [int(i)], left - dem[i], int(i) + 1)

    rec([], np.array(cap), 0)
    out = np.zeros((len(sets), n), np.float32)
    for k, s in enumerate(sets):
        out[k, s] = 1
    return out


def lower_bound(jobs, cap, M: int, warm: Schedule, seconds: float):
    """Lower bound by pricing machine time (Lagrangian dual).

    Give every job i and tick t any price p[i,t] >= 0 for running then. For
    every schedule the prices its jobs pay sum to at most
    M * sum_t max_{group} sum_{i in group} p[i,t], since what runs on a machine
    at t is one of the groups. So for any p,

        sum_i min_start [completion(i, start) + prices paid]  -  M * sum_t max_group p(group, t)

    is below the total completion time of every schedule. Gradient ascent
    looks for good prices; however well it converges, the result is a valid bound
    (recomputed exactly in float64).

    Returns (bound, allowed starts per job): a start that costs more than
    ub - bound extra is in no schedule better than ub."""
    import torch
    n, ub = len(jobs), warm.total(jobs)
    a, d = np.array([j.arrival for j in jobs]), np.array([j.dur for j in jobs])
    G = torch.as_tensor(groups(jobs, cap))
    T = max(s + j.dur for s, j in zip(warm.start, jobs)) + 10  # prices are 0 from tick T on
    ts = torch.arange(T + 1)
    end = torch.minimum(ts + torch.as_tensor(d)[:, None], torch.tensor(T))
    base = (ts + torch.as_tensor(d - a)[:, None]).float().masked_fill(ts < torch.as_tensor(a)[:, None], float("inf"))
    # a job is worth pricing only after it has arrived
    live = (torch.arange(T) >= torch.as_tensor(a)[:, None]).float()

    def costs(p):  # (n, T+1): completion if started at t, plus the prices paid
        cum = torch.cat([p.new_zeros(n, 1), p.cumsum(1)], 1)
        return base.to(p.dtype) + cum.gather(1, end) - cum

    def exact(p):
        p = p.double()
        top = torch.cat([(G.double() @ c).max(0).values for c in p.split(64, 1)])
        return float(costs(p).min(1).values.sum() - M * top.sum())

    p = (0.5 * live).requires_grad_()
    opt = torch.optim.Adam([p], lr=0.3, betas=(0.9, 0.99))
    best, best_p, t0, k = -np.inf, p.detach().clone(), time.time(), 0
    while (frac := (time.time() - t0) / seconds) < 1:
        mu = 2.0 * 0.02 ** frac  # smoothing of min and max, shrinks to 0.04
        for g in opt.param_groups:
            g["lr"] = 0.3 * 0.03 ** frac
        soft_min = -mu * torch.logsumexp(-costs(p) / mu, 1)
        soft_max = mu * torch.logsumexp(G @ p / mu, 0)
        opt.zero_grad()
        (M * soft_max.sum() - soft_min.sum()).backward()
        opt.step()
        with torch.no_grad():
            p.clamp_(min=0).mul_(live)
        k += 1
        if k % 25 == 0:
            if (b := exact(p.detach())) > best:
                best, best_p = b, p.detach().clone()
    if (b := exact(p.detach())) > best:
        best, best_p = b, p.detach().clone()
    c = costs(best_p.double())
    lo = c.min(1).values
    gap = ub - best + 1e-6
    allowed = []
    for i in range(n):
        starts = np.flatnonzero((c[i] - lo[i] <= gap).numpy()).tolist()
        # after tick T nothing is priced: starting at t costs just t + d - a
        late = range(T + 1, int(np.floor(gap + float(lo[i]) + a[i] - d[i])) + 1)
        allowed.append([int(s) for s in starts] + list(late))
    return int(np.ceil(best - 1e-6)), allowed


def solve(jobs, cap, M: int, warm: Schedule, time_limit: float, workers: int, bound_time: float = 8):
    """(best schedule, bound, bound from pricing alone)"""
    from ortools.sat.python import cp_model
    ub = warm.total(jobs)
    price_bound, allowed = lower_bound(jobs, cap, M, warm, bound_time)
    if price_bound >= ub:
        return warm, ub, price_bound
    # Big instances: search only starts within the warm schedule's span (much
    # faster set-up). That may cut off the optimum, so CP-SAT's own bound is
    # used only if nothing was cut.
    span = max(warm.start)
    full = sum(map(len, allowed)) <= 5000
    if not full:
        allowed = [[t for t in starts if t <= span] for starts in allowed]
    m = cp_model.CpModel()
    start, on = [], []
    per = [[] for _ in range(M)]
    for i, j in enumerate(jobs):
        s = m.new_int_var_from_domain(cp_model.Domain.from_values(allowed[i]), f"s{i}")
        lits = [m.new_bool_var(f"on{i}_{k}") for k in range(M)]
        m.add_exactly_one(lits)
        for k in range(M):
            per[k].append(m.new_optional_fixed_size_interval_var(s, j.dur, lits[k], f"i{i}_{k}"))
            m.add_hint(lits[k], warm.machine[i] == k)
        m.add_hint(s, warm.start[i])
        start.append(s)
        on.append(lits)
    whole = [] if not full else [m.new_fixed_size_interval_var(start[i], j.dur, f"w{i}") for i, j in enumerate(jobs)]
    for r, c in enumerate(cap):
        dem = [j.demand[r] for j in jobs]
        for k in range(M):
            m.add_cumulative(per[k], dem, c)
        if full:  # redundant, only helps the bound
            m.add_cumulative(whole, dem, c * M)
            m.add_cumulative([w for w, q in zip(whole, dem) if 2 * q > c], [1] * sum(2 * q > c for q in dem), M)
    big = max(range(len(jobs)), key=lambda i: max(q / c for q, c in zip(jobs[i].demand, cap)) * jobs[i].dur)
    const = sum(j.dur - j.arrival for j in jobs)
    total = sum(start) + const
    m.add(total >= price_bound)
    m.add(total <= ub)
    # identical machines: number them so that one job is where the warm start has it
    m.add(on[big][warm.machine[big]] == 1)
    m.minimize(total)
    s = cp_model.CpSolver()
    s.parameters.max_time_in_seconds = time_limit
    s.parameters.num_workers = workers
    st = s.solve(m)
    if st in (cp_model.INFEASIBLE, cp_model.MODEL_INVALID):
        raise RuntimeError(f"solver says {s.status_name(st)} although a schedule is known: solver bug")
    bound = max(price_bound, int(np.ceil(s.best_objective_bound - 1e-6))) if full else price_bound
    if st == cp_model.UNKNOWN:
        return warm, bound, price_bound
    return Schedule([s.value(v) for v in start], [next(k for k in range(M) if s.value(o[k])) for o in on]), bound, price_bound


def solve_seed(env, seed: int, policies: list[str], time_limit: float, workers: int, bound_time: float) -> dict:
    t0 = time.time()
    jobs, cap = episode_jobs(env, seed)
    M = env.dims.n_machines
    row, warm = {"seed": seed}, None
    for p in policies:
        sched, total = policy_schedule(env, seed, p, jobs)
        if sched.total(jobs) != total:
            raise RuntimeError(f"seed {seed}: {p} totals {total} in the engine but {sched.total(jobs)} in the model")
        row[p] = total
        if warm is None or total < warm.total(jobs):
            warm = sched
    best, bound, price = solve(jobs, cap, M, warm, time_limit, workers, bound_time)
    total = replay(env, seed, jobs, best)
    if total != best.total(jobs) or bound > total:
        raise RuntimeError(f"seed {seed}: engine {total}, model {best.total(jobs)}, bound {bound}: solver bug")
    makespan = max(s + j.dur for s, j in zip(best.start, jobs))
    return {**row, "best": total, "bound": bound, "price_bound": price, "best_makespan": makespan, "sec": round(time.time() - t0, 1),
            "schedule": {"start": best.start, "machine": best.machine},
            "jobs": [[j.arrival, j.dur, *j.demand] for j in jobs]}


def summary(rows: list[dict], policies: list[str], n: int) -> str:
    best = np.array([r["best"] for r in rows], float)
    bound = np.array([r["bound"] for r in rows], float)
    lines = [f"{'':14s} {'completion/job':>14s} {'above best':>11s} {'above bound':>12s}"]
    for name, v in [("proven bound", bound), ("best found", best),
                    *sorted(((p, np.array([r[p] for r in rows], float)) for p in policies), key=lambda x: x[1].mean())]:
        lines.append(f"{name:14s} {v.mean() / n:14.2f} {100 * (v.sum() / best.sum() - 1):10.1f}% {100 * (v.sum() / bound.sum() - 1):11.1f}%")
    lines.append(f"proven optimal: {(best == bound).sum()} of {len(rows)}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workload", choices=list(WORKLOADS), default="uniform_gamma")
    ap.add_argument("--jobs", type=int, default=100)
    ap.add_argument("--machines", type=int, default=2)
    ap.add_argument("--rate", type=float, default=None)
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--seed-start", type=int, default=EVAL_SEED_START)
    ap.add_argument("--time-limit", type=float, default=60, help="CP-SAT seconds per episode")
    ap.add_argument("--bound-time", type=float, default=8, help="seconds per episode for the pricing bound")
    ap.add_argument("--workers", type=int, default=8, help="CP-SAT threads")
    ap.add_argument("--policies", default=HEURISTICS, help="built-in policies to compare; the best one is the starting point")
    ap.add_argument("--out", default="paper/out/optimal.json")
    args = ap.parse_args()

    env_kw = with_reward(with_rate(with_machines(with_jobs(WORKLOADS[args.workload], args.jobs), args.machines), args.rate), "completion")
    env, pols, rows = SchedEnv(**env_kw), args.policies.split(","), []
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for k in range(args.episodes):
        r = solve_seed(env, args.seed_start + k, pols, args.time_limit, args.workers, args.bound_time)
        rows.append(r)
        print(f"seed {r['seed']}: best {r['best'] / args.jobs:.2f}  bound {r['bound'] / args.jobs:.2f} (pricing {r['price_bound'] / args.jobs:.2f})  "
              + "  ".join(f"{p} {r[p] / args.jobs:.2f}" for p in pols[:2]) + f"  {r['sec']}s", flush=True)
        out.write_text(json.dumps({"env": env_kw, "time_limit": args.time_limit, "rows": rows}))  # keep what is done
    print(summary(rows, pols, args.jobs))
    print("saved", out)


if __name__ == "__main__":
    main()
