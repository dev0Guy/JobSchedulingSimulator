"""The optimal solver as a policy that sees only what the PPO model sees.

    PYTHONPATH=python:paper python paper/online_optimal.py --jobs 500 --machines 2 --episodes 20

optimal.py knows the whole episode in advance. Here the solver replaces the
network inside paper/tournament.py, so for a model with --group W job slots it
gets the same input at every decision:

  episode of at most W jobs   the whole waiting queue + the machines
  more than W jobs            its group: up to W of the jobs that fit on a
                              machine right now + the machines

It finds the schedule of exactly those jobs with the lowest total completion
time, or with --goal makespan the earliest end of the last job (CP-SAT), and plays its first step; nothing is known about later arrivals
or about jobs outside the group. "Optimal" therefore means optimal for what is
visible, not for the episode.

Several plans can be equally good for the group. With --tie-break tight (default)
the start ticks stay as planned, but jobs starting now go to the fullest machine
that allows it, as in sjf_best_fit. With none the solver's plan decides, except
that a single visible job goes to the tightest machine.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ptrmcts import EVAL_SEED_START, WORKLOADS, with_jobs, with_machines, with_rate, with_reward  # noqa: E402
from sched_env import SchedEnv  # noqa: E402
from tournament import padded_action, tournament_action  # noqa: E402


def _first(goal: str):
    """Sort key: which of the jobs that start now is placed first. completion:
    the shortest. makespan: the one with the most work (duration x demand)."""
    return (lambda j: j[0]) if goal == "completion" else (lambda j: -j[0] * sum(j[1]))


def _capacity(m, jobs, free, cap, start, on):
    """Adds to model m: jobs and running jobs never exceed cap on any machine."""
    M, R, T = free.shape
    for k in range(M):
        iv = [m.new_optional_fixed_size_interval_var(start[i], jobs[i][0], on[i][k], "") for i in range(len(jobs))]
        for r in range(R):
            used, busy, t = cap - free[k, r].astype(int), [], 0
            while t < T:  # running jobs: one fixed block per constant stretch
                u = t
                while u < T and used[u] == used[t]:
                    u += 1
                if used[t]:
                    busy.append((m.new_fixed_size_interval_var(t, u - t, ""), int(used[t])))
                t = u
            m.add_cumulative(iv + [b for b, _ in busy], [q[r] for _, q in jobs] + [q for _, q in busy], cap)


def tighten(jobs: list[tuple], free: np.ndarray, cap: int, p: list[tuple[int, int]], time_limit: float,
            only_first: bool = False, goal: str = "completion") -> list[tuple[int, int]]:
    """Same start ticks as plan p, but the jobs starting now go, in the order of
    _first(goal), to the machine with the least free capacity now (the rule of sjf_best_fit)
    on which every other job can still start when planned. The total completion
    time does not change. only_first: only the first job matters."""
    from ortools.sat.python import cp_model
    M, _, T = free.shape
    n, p = len(jobs), list(p)
    q = [np.array(j[1]) for j in jobs]
    H = max(T, max(t + d for (t, _), (d, _) in zip(p, jobs)))
    room = np.concatenate([free, np.full((M, free.shape[1], H - T), cap)], 2).astype(int)
    now, fixed = free[:, :, 0].astype(int), {}
    for i in sorted((i for i in range(n) if p[i][0] == 0), key=lambda i: _first(goal)(jobs[i])):
        for k in sorted((k for k in range(M) if (now[k] >= q[i]).all()), key=lambda k: int(now[k].sum())):
            if k == p[i][1]:
                break  # the plan at hand already does it
            moved = p[:i] + [(0, k)] + p[i + 1:]
            left = room.copy()
            for (t, m), (d, _), x in zip(moved, jobs, q):
                left[m, :, t:t + d] -= x[:, None]
            if (left >= 0).all():
                p = moved
                break
            m = cp_model.CpModel()  # other jobs may have to change machine too
            on = [[m.new_bool_var("") for _ in range(M)] for _ in jobs]
            for j in range(n):
                m.add_exactly_one(on[j])
            for j, kj in [*fixed.items(), (i, k)]:
                m.add(on[j][kj] == 1)
            _capacity(m, jobs, free, cap, [t for t, _ in p], on)
            s = cp_model.CpSolver()
            s.parameters.max_time_in_seconds = time_limit
            s.parameters.num_workers = 1
            if s.solve(m) in (cp_model.OPTIMAL, cp_model.FEASIBLE):
                p = [(t, next(c for c in range(M) if s.value(on[j][c]))) for j, (t, _) in enumerate(p)]
                break
        fixed[i] = p[i][1]
        now[p[i][1]] -= q[i]
        if only_first:
            break
    return p


def plan(jobs: list[tuple], free: np.ndarray, cap: int, time_limit: float,
         goal: str = "completion") -> tuple[list[tuple[int, int]], bool]:
    """Best schedule (goal completion: lowest total completion time; makespan:
    earliest end of the last job, and among those the most work done early,
    i.e. lowest sum of start x duration x demand) for jobs [(dur, demand per resource)] that
    are all waiting now, on machines with free capacity free[m, r, t] for the
    next ticks (all free afterwards). Returns [(start, machine)] with start 0 =
    now, and whether it is proven optimal."""
    from ortools.sat.python import cp_model
    M, R, T = free.shape
    n = len(jobs)

    # starting schedules: jobs in a fixed order, each at its earliest place
    H = T + sum(d for d, _ in jobs)
    room = np.concatenate([free, np.full((M, R, H + 1 - T), cap)], 2).astype(int)
    work = [d * sum(q) for d, q in jobs]
    ends = lambda p: max(t + jobs[i][0] for i, (t, _) in enumerate(p))

    def in_order(key):
        p, left = [(0, 0)] * n, room.copy()
        for i in sorted(range(n), key=lambda i: key(jobs[i])):
            d, q = jobs[i]
            t, k = next((t, k) for t in range(H) for k in range(M) if (left[k, :, t:t + d] >= np.array(q)[:, None]).all())
            left[k, :, t:t + d] -= np.array(q)[:, None]
            p[i] = (t, k)
        return p

    first = in_order(lambda j: j[0])
    if goal == "makespan":
        first = min([first, in_order(_first(goal)), in_order(lambda j: -j[0]), in_order(lambda j: -sum(j[1]))],
                    key=lambda p: (ends(p), sum(w * t for w, (t, _) in zip(work, p))))
    if n == 1 or all(t == 0 for t, _ in first):  # everything starts now: cannot be better
        return first, True

    m = cp_model.CpModel()
    end = ends(first)
    # makespan: nothing may end later than here. completion: no job waits longer than all of them together do in this schedule
    slack = sum(t for t, _ in first)
    start = [m.new_int_var(0, end - d if goal == "makespan" else min(H, slack), "") for d, _ in jobs]
    on = [[m.new_bool_var("") for _ in range(M)] for _ in jobs]
    for i in range(n):
        m.add_exactly_one(on[i])
        m.add_hint(start[i], first[i][0])
        for k in range(M):
            m.add_hint(on[i][k], first[i][1] == k)
    _capacity(m, jobs, free, cap, start, on)
    if goal == "makespan":
        last = m.new_int_var(0, end, "")
        for i in range(n):
            m.add(last >= start[i] + jobs[i][0])
        m.add_hint(last, end)
        early = sum(w * t for w, t in zip(work, start))
        m.minimize((end * sum(work) + 1) * last + early)
    else:
        m.minimize(sum(start))
    s = cp_model.CpSolver()
    s.parameters.max_time_in_seconds = time_limit
    s.parameters.num_workers = 1
    st = s.solve(m)
    if st in (cp_model.INFEASIBLE, cp_model.MODEL_INVALID):
        raise RuntimeError(f"solver says {s.status_name(st)} although a schedule is known ({end=}): solver bug")
    if st == cp_model.UNKNOWN:
        return first, False
    return [(s.value(start[i]), next(k for k in range(M) if s.value(on[i][k]))) for i in range(n)], st == cp_model.OPTIMAL


class OnlineOptimal:
    """Policy for one episode; act(obs, mask, now) -> action."""

    def __init__(self, W: int, M: int, cap: int, time_limit: float, tie_break: str = "tight",
                 goal: str = "completion"):
        self.W, self.M, self.cap, self.time_limit, self.tie_break = W, M, cap, time_limit, tie_break
        self.goal = goal
        self.kept: list[tuple] = []  # rest of the last plan: (job, start tick, machine)
        self.solves = self.proven = self.seen = self.most = 0

    def _read(self, obs, slots):
        """What the network gets, back in whole units."""
        q = np.rint(obs["jobs"][slots] * self.cap).astype(int)
        dur = (q > 0).any(1).sum(1)
        return [(int(d), tuple(int(x) for x in j[:, 0])) for d, j in zip(dur, q)], np.rint(obs["machines"] * self.cap).astype(int)

    def _solve(self, obs, slots, only_first=False):
        jobs, free = self._read(obs, slots)
        p, ok = plan(jobs, free, self.cap, self.time_limit, self.goal)
        if self.tie_break == "tight":
            p = tighten(jobs, free, self.cap, p, self.time_limit, only_first, self.goal)
        elif len(jobs) == 1 and p[0][0] == 0:
            d, q = jobs[0]
            fits = [k for k in range(self.M) if (free[k, :, :d] >= np.array(q)[:, None]).all()]
            p = [(0, min(fits, key=lambda k: int(free[k, :, :d].sum())))]
        self.solves += 1
        self.proven += ok
        self.seen += len(jobs)
        self.most = max(self.most, len(jobs))
        return jobs, p

    def group(self, obs, mask):
        """In place of the network's probabilities for one tournament group.
        The winner is the job that the group's plan starts now and that is
        first by _first(goal): the shortest, or the one with the most work."""
        slots = np.flatnonzero(obs["valid"] > 0)
        jobs, p = self._solve(obs, slots, only_first=True)
        out = np.zeros(self.W * self.M + 1)
        starts_now = False
        for s, (d, q), (t, k) in zip(slots, jobs, p):
            if t == 0 and mask[s * self.M + k]:
                out[s * self.M + k], starts_now = 1.0 + (1.0 / d if self.goal == "completion" else d * sum(q) / 1e6), True
            else:  # only matters if the group may not wait: then the job planned first
                legal = np.flatnonzero(mask[s * self.M:(s + 1) * self.M])
                if len(legal):
                    out[s * self.M + legal[0]] = 0.5 / (2 + t)
        out[-1] = 0.0 if starts_now else 0.9
        return out

    def queue(self, obs, mask, now):
        """The whole queue is visible. The plan is kept until a new job arrives:
        with nothing new to see, the rest of an optimal plan stays optimal."""
        slots = np.flatnonzero(obs["valid"] > 0)
        if not len(slots):
            return self.W * self.M
        jobs = self._read(obs, slots)[0]
        if sorted(jobs) != sorted(j for j, _, _ in self.kept):
            jobs, p = self._solve(obs, slots)
            self.kept = [(j, now + t, k) for j, (t, k) in zip(jobs, p)]
        for i, (j, t, k) in enumerate(self.kept):
            if t == now:
                a = int(slots[jobs.index(j)]) * self.M + k
                if not mask[a]:
                    raise RuntimeError("planned placement does not fit in the engine")
                del self.kept[i]
                return a
        return self.W * self.M

    def act(self, obs, mask, now):
        if (len(mask) - 1) // self.M <= self.W:
            return padded_action(lambda o, k: self.queue(o, k, now), obs, mask, self.W, self.M)
        return tournament_action(self.group, obs, mask, self.W, self.M)


def run_seed(job) -> dict:
    env_kw, seed, W, time_limit, tie_break, goal = job
    env, t0 = SchedEnv(**env_kw), time.time()
    obs, _ = env.reset(seed=seed)
    cap = env.capacity()
    if (cap != cap.flat[0]).any():
        raise ValueError("identical capacities only")
    pol = OnlineOptimal(W, env.dims.n_machines, int(cap.flat[0]), time_limit, tie_break, goal)
    total, slow, done = 0.0, 0.0, False
    while not done:
        a = pol.act(obs, env.action_masks(), env._lib.sim_now(env._h))
        if a != env.action_space.n - 1:  # as in evaluate.py: (wait + duration) / duration
            now = env.raw()
            i = a // env.dims.n_machines
            slow += 1 + (now["now"] - now["arrival"][i]) / now["duration"][i]
        obs, r, term, trunc, info = env.step(a)
        if info["illegal"]:
            raise RuntimeError("illegal action")
        total += r
        done = term or trunc
    return {"seed": seed, "completion": -total / env.dims.max_jobs, "makespan": info["stats"]["makespan"],
            "slowdown": slow / env.dims.max_jobs, "truncated": trunc,
            "solves": pol.solves, "proven": pol.proven, "mean_visible": pol.seen / max(1, pol.solves), "most_visible": pol.most,
            "sec": round(time.time() - t0, 1)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workload", choices=list(WORKLOADS), default="uniform_gamma")
    ap.add_argument("--jobs", type=int, default=100)
    ap.add_argument("--machines", type=int, default=2)
    ap.add_argument("--rate", type=float, default=None)
    ap.add_argument("--group", type=int, default=100, help="job slots of the model to imitate (its --jobs in training)")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--seed-start", type=int, default=EVAL_SEED_START)
    ap.add_argument("--time-limit", type=float, default=2, help="seconds per plan")
    ap.add_argument("--goal", choices=["completion", "makespan"], default="completion", help="what every plan minimizes")
    ap.add_argument("--tie-break", choices=["tight", "none"], default="tight",
                    help="equally good machines: the fullest one (as sjf_best_fit), or whatever the solver returns")
    ap.add_argument("--procs", type=int, default=6, help="episodes solved at the same time")
    ap.add_argument("--out", default="paper/out/online_optimal.json")
    args = ap.parse_args()
    env_kw = with_reward(with_rate(with_machines(with_jobs(WORKLOADS[args.workload], args.jobs), args.machines), args.rate), "completion")
    out, rows = Path(args.out), []
    out.parent.mkdir(parents=True, exist_ok=True)
    work = [(env_kw, args.seed_start + k, args.group, args.time_limit, args.tie_break, args.goal) for k in range(args.episodes)]
    with ProcessPoolExecutor(args.procs) as pool:
        for r in pool.map(run_seed, work):
            rows.append(r)
            print(f"seed {r['seed']}: completion {r['completion']:.2f}  makespan {r['makespan']}  sees {r['mean_visible']:.1f} jobs (most {r['most_visible']})  "
                  f"{r['proven']}/{r['solves']} plans proven optimal  {r['sec']}s", flush=True)
            out.write_text(json.dumps({"env": env_kw, "group": args.group, "time_limit": args.time_limit, "tie_break": args.tie_break, "goal": args.goal, "rows": rows}))
    print(f"mean completion {np.mean([r['completion'] for r in rows]):.2f} over {len(rows)} episodes; saved {out}")


if __name__ == "__main__":
    main()
