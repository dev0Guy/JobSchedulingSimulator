"""paper/futurecnn: the fast scheduler agrees with the simulator, and training,
playing and searching run from end to end."""
import importlib
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "paper" / "futurecnn"))
sched = importlib.import_module("fastsched")
net_ = importlib.import_module("net")
learn = importlib.import_module("learn")
find = importlib.import_module("search")
from sched_env import SchedEnv  # noqa: E402

CASES = [(dict(jobs=12), 2), (dict(jobs=15, machines=3, res=2, heavy=False), 3)]


def replay(kw, seed, plan, M):
    """Play (tick, action) pairs in the simulator and read its own makespan."""
    env = SchedEnv(**kw)
    env.reset(seed=seed)
    wait, info = kw["max_jobs"] * M, {}
    for tick, a in plan:
        while env._lib.sim_now(env._h) < tick:
            *_, info = env.step(wait)
        *_, info = env.step(a)
        assert not info["illegal"]
    while "stats" not in info:
        *_, info = env.step(wait)
    assert info["stats"]["placed"] == kw["max_jobs"]
    return info["stats"]["makespan"]


@pytest.mark.parametrize("args,M", CASES)
def test_schedules_have_the_simulators_makespan(args, M):
    kw = sched.env_kw(**args)
    torch.manual_seed(0)
    net = net_.FutureCNN(kw["n_res"], 20)
    L, U = sched.workloads(kw, range(12))
    y, plans = learn.play(net, L, U, M, 20)
    assert [replay(kw, s, p, M) for s, p in enumerate(plans)] == y.tolist()


def test_finish_plays_longest_job_first():
    kw = sched.env_kw(jobs=10)
    L, U = sched.workloads(kw, range(20))
    e = sched.Env(L, U, 2, 20)
    fast = sched.finish(e, sched.priority(L, U))
    while not e.placed.all():
        key = sched.priority(L, U)[:, :, None] + e.use[..., 0].sum(-1)[:, None] * 1e-4
        e.step(key.masked_fill(~e.fits(), -1).flatten(1).argmax(1))
    assert fast.tolist() == e.end.tolist()


def test_strides():
    job = torch.tensor([[[5, 5, 5, 0, 0]]])
    assert net_.j_stride(job)[0, 0].tolist() == [[0, 5, 5, 5, 0]] + [[0, 0, 5, 5, 5]] * 4       # stops at T - length
    machine = torch.tensor([[[1, 2, 3, 4, 5]]])
    assert net_.m_stride(machine)[0, 0, :2].tolist() == [[2, 3, 4, 5, 0], [3, 4, 5, 0, 0]]


def test_batched_scores_equal_single_scores():
    """What training sees equals what playing sees."""
    kw = sched.env_kw(jobs=12)
    net = net_.FutureCNN(3, 20)
    L, U = sched.workloads(kw, range(3))
    d = [learn.lesson(L[i], U[i], 2, 20, 2, torch.Generator().manual_seed(i)) for i in range(3)]
    e, b, a, y, (l, u, row) = learn.batch(d, 2, np.random.default_rng(0), 3, 4)
    need = torch.zeros_like(l, dtype=torch.bool).index_put((row,), ~e.placed, accumulate=True)
    q = net(e, b, a, net.encode(l, u, need)[row])
    assert torch.allclose(q, net_.scores(net, e, net.encode(e.L, e.U))[b, a], atol=1e-5)


def test_teacher_and_search_beat_the_simple_rule():
    kw = sched.env_kw(jobs=20)
    L, U = sched.workloads(kw, range(12))
    rule = sched.finish(sched.Env(L, U, 2, 20), sched.priority(L, U)).numpy()
    teacher = np.array([learn.lesson(L[i], U[i], 2, 20, 4, torch.Generator().manual_seed(i))["makespan"] for i in range(12)])
    found = np.array([find.search(L[i], U[i], 2, 20) for i in range(12)])
    assert teacher.mean() < rule.mean() and (found <= rule).all() and found.mean() < rule.mean()
    guided = np.array([find.search(L[i], U[i], 2, 20, net_.FutureCNN(3, 20)) for i in range(12)])
    assert (guided <= rule).all()


def test_train_and_test_from_end_to_end(tmp_path, capsys):
    spec = importlib.util.spec_from_file_location("futurecnn_run", Path(learn.__file__).with_name("run.py"))   # paper/similar has a run.py too
    run = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run)
    size = ["--jobs", "8", "--out", str(tmp_path)]
    run.main(["train", *size, "--lessons", "4", "--finishes", "2", "--workers", "2", "--copy-minutes", "0.03", "--correct-minutes", "0.03", "--val", "4"])
    run.main(["test", *size, "--tests", "4", "--search-tests", "2"])
    assert "search, futurecnn minus it" in capsys.readouterr().out
