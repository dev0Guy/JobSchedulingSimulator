import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "paper"))

from compare_actions import play, summarize  # noqa: E402
from sched_env import SchedEnv  # noqa: E402

KW = dict(machines="random:n=2,caps=100,dur=1-15,demand=1-100", jobs="gamma:n=30,rate=0.5,shape=0.5",
          n_res=2, n_ticks=20, max_jobs=30, reward="neg_in_system", max_ticks=5000)


def test_rule_agrees_with_itself_and_rows_are_json():
    m, rows = play(SchedEnv(**KW), 7, lambda e, o: e.policy_action("sjf"), "sjf")
    s = summarize(rows)
    json.dumps([m, rows])
    assert s["same_action"] == s["same_job"] == s["as_short"] == 1 and s["hold"] == s["longer"] == 0
    assert s["decisions"] == 30  # sjf never waits while a job fits: one decision per job


def test_utilization_is_total_work_over_machine_time():
    env = SchedEnv(**KW)
    a, ra = play(env, 7, lambda e, o: e.policy_action("sjf"), "sjf")
    b, rb = play(env, 7, lambda e, o: e.policy_action("best_fit"), "sjf")
    # the work is the same for every policy, so utilization * makespan is too
    assert abs(a["utilization"] * a["makespan"] - b["utilization"] * b["makespan"]) < 1e-6
    assert 0 < summarize(rb)["same_action"] < 1
    assert 0 < a["utilization"] <= 1
