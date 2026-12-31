"""paper/optimal.py: best schedules with a proven bound (needs ortools)."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "paper"))
pytest.importorskip("ortools")

import optimal  # noqa: E402
from ptrmcts import WORKLOADS, with_jobs, with_machines, with_reward  # noqa: E402
from sched_env import SchedEnv  # noqa: E402


def _env(workload, jobs, machines):
    return SchedEnv(**with_reward(with_machines(with_jobs(WORKLOADS[workload], jobs), machines), "completion"))


def test_matches_the_exhaustive_solver_on_one_machine():
    import optimum
    env = _env("packing_mixed", 8, 1)
    for seed in range(10**12, 10**12 + 4):
        r = optimal.solve_seed(env, seed, ["sjf", "tetris"], 20, 4, 0.5)
        assert r["best"] == r["bound"] == optimum.optimum(*optimum.batch_jobs(env, seed))


def test_two_machines_with_arrivals_is_proven_and_replays_in_the_engine():
    env = _env("uniform_gamma", 12, 2)
    better = 0
    for seed in range(10**12, 10**12 + 4):
        r = optimal.solve_seed(env, seed, ["sjf", "fifo", "best_fit"], 20, 4, 0.5)  # replays, raises on a mismatch
        assert r["price_bound"] <= r["bound"] == r["best"] <= min(r["sjf"], r["fifo"], r["best_fit"])
        better += r["best"] < r["sjf"]
    assert better


def test_hand_worked_case_needs_waiting_for_a_later_job():
    # One machine, a long job at tick 0 and a short one at tick 1 that do not
    # fit together. Starting the long one at once: 10 + (10 + 1 - 1) = 20.
    # Waiting for the short one: (2 + 10) + 1 = 13.
    jobs = [optimal.Job(0, 10, (60, 10)), optimal.Job(1, 1, (60, 10))]
    warm = optimal.Schedule([0, 10], [0, 0])
    assert warm.total(jobs) == 20
    best, bound, _ = optimal.solve(jobs, (100, 100), 1, warm, 10, 2, 0.5)
    assert best.start == [2, 1] and best.total(jobs) == bound == 13


def test_groups_are_the_maximal_sets_that_fit():
    jobs = [optimal.Job(0, 1, d) for d in ((60, 10), (40, 10), (40, 95), (30, 5))]
    sets = {tuple(map(int, row.nonzero()[0])) for row in optimal.groups(jobs, (100, 100))}
    assert sets == {(0, 1), (0, 3), (1, 3), (2, 3)}


def test_plan_with_running_jobs_matches_brute_force():
    # Every start tick and machine of 3 jobs, on 2 machines that are partly busy.
    import itertools

    import numpy as np
    import online_optimal
    rng = np.random.default_rng(0)
    for _ in range(8):
        T, cap = 8, 10
        free = np.full((2, 2, T), cap)
        for m in range(2):
            free[m, :, :rng.integers(0, 5)] -= rng.integers(1, 10)
        jobs = [(int(rng.integers(1, 5)), tuple(int(x) for x in rng.integers(2, 10, 2))) for _ in range(3)]
        best = 10**9
        for starts in itertools.product(range(13), repeat=3):
            if sum(starts) >= best:
                continue
            for ms in itertools.product(range(2), repeat=3):
                left = np.concatenate([free, np.full((2, 2, 12), cap)], 2)
                for (d, q), t, m in zip(jobs, starts, ms):
                    left[m, :, t:t + d] -= np.array(q)[:, None]
                if (left >= 0).all():
                    best = sum(starts)
                    break
        p, ok = online_optimal.plan(jobs, free, cap, 10)
        assert ok and sum(t for t, _ in p) == best


def test_online_solver_uses_the_tournament_and_sees_only_its_group():
    import online_optimal
    from ptrmcts import with_jobs, with_machines, with_reward
    kw = with_reward(with_machines(with_jobs(WORKLOADS["uniform_gamma"], 30), 2), "completion")
    for W in (4, 30):  # 4: knockout rounds; 30: the whole queue
        r = online_optimal.run_seed((kw, 10**12 + 5, W, 1.0, "tight", "completion"))
        assert not r["truncated"] and r["most_visible"] <= W and r["makespan"] > 0
        assert r["completion"] > 0


def test_group_winner_is_the_shortest_job_started_now():
    import numpy as np
    import online_optimal
    pol = online_optimal.OnlineOptimal(3, 1, 100, 5)
    jobs = np.zeros((3, 2, 20), np.float32)
    for s, (d, q) in enumerate([(6, 0.3), (2, 0.3), (4, 0.3)]):  # all three fit together
        jobs[s, :, :d] = q
    p = pol.group({"jobs": jobs, "valid": np.ones(3), "machines": np.ones((1, 2, 20), np.float32)}, np.ones(4, bool))
    assert int(np.argmax(p)) == 1


def test_tie_break_keeps_the_starts_and_leaves_room_like_best_fit():
    import numpy as np
    import online_optimal
    free = np.full((2, 1, 20), 100)
    free[1] = 40
    jobs = [(3, (40,)), (5, (30,))]
    p, _ = online_optimal.plan(jobs, free, 100, 5)
    assert p == [(0, 0), (0, 0)]  # leaves 30 and 40: a job of 70 would not fit
    assert online_optimal.tighten(jobs, free, 100, p, 5) == [(0, 1), (0, 0)]  # leaves 70


def test_tie_break_matches_brute_force():
    # The shortest job starting now gets the tightest machine for which some
    # assignment of the other jobs keeps every planned start.
    import itertools

    import numpy as np
    import online_optimal
    rng = np.random.default_rng(1)
    changed = 0
    for _ in range(60):
        free = np.full((2, 2, 8), 10)
        for m in range(2):
            free[m, :, :rng.integers(1, 6)] -= rng.integers(0, 7)
        jobs = [(int(rng.integers(1, 5)), tuple(int(x) for x in rng.integers(1, 8, 2))) for _ in range(5)]
        p, _ = online_optimal.plan(jobs, free, 10, 5)

        def fits(ms):
            left = np.concatenate([free, np.full((2, 2, 40), 10)], 2)
            for (d, q), (t, _), m in zip(jobs, p, ms):
                left[m, :, t:t + d] -= np.array(q)[:, None]
            return (left >= 0).all()

        new = online_optimal.tighten(jobs, free, 10, p, 5)
        assert [t for t, _ in new] == [t for t, _ in p] and fits([k for _, k in new])
        options = [ms for ms in itertools.product(range(2), repeat=5) if fits(ms)]
        room = free[:, :, 0].copy()
        for i in sorted((i for i in range(5) if p[i][0] == 0), key=lambda i: jobs[i][0]):
            best = min({ms[i] for ms in options}, key=lambda k: (room[k].sum(), k))
            assert room[new[i][1]].sum() == room[best].sum()
            options = [ms for ms in options if ms[i] == new[i][1]]
            room[new[i][1]] -= jobs[i][1]
        changed += new != p
    assert changed > 5


def test_makespan_goal_matches_brute_force():
    import itertools

    import numpy as np
    import online_optimal
    rng = np.random.default_rng(2)
    differs = 0
    for _ in range(12):
        T, cap = 6, 10
        free = np.full((2, 2, T), cap)
        for m in range(2):
            free[m, :, :rng.integers(0, 4)] -= rng.integers(1, 10)
        jobs = [(int(rng.integers(1, 5)), tuple(int(x) for x in rng.integers(2, 10, 2))) for _ in range(4)]

        def value(p):  # None if it does not fit
            left = np.concatenate([free, np.full((2, 2, 16), cap)], 2)
            for (d, q), (t, m) in zip(jobs, p):
                left[m, :, t:t + d] -= np.array(q)[:, None]
            return (max(t + d for (d, _), (t, _) in zip(jobs, p)), sum(d * sum(q) * t for (d, q), (t, _) in zip(jobs, p))) if (left >= 0).all() else None

        p, ok = online_optimal.plan(jobs, free, cap, 10, "makespan")
        assert ok and value(p) is not None
        end = value(p)[0]
        every = itertools.product(*[[(t, m) for t in range(end - d + 1) for m in range(2)] for d, _ in jobs])
        assert value(p) == min(v for v in map(value, every) if v is not None)
        differs += value(online_optimal.plan(jobs, free, cap, 10)[0])[0] > end
    assert differs > 0  # the two goals really give different schedules


def test_makespan_goal_through_the_tournament():
    import online_optimal
    kw = with_reward(with_machines(with_jobs(WORKLOADS["uniform_gamma"], 30), 2), "completion")
    for W in (4, 30):
        r = online_optimal.run_seed((kw, 10**12 + 5, W, 1.0, "tight", "makespan"))
        assert not r["truncated"] and r["most_visible"] <= W and r["makespan"] > 0
