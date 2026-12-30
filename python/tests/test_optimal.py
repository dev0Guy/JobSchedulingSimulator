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
