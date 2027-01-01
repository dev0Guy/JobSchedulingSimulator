"""The eight methods in paper/similar: they learn without errors, play legal
schedules, and report the makespan that the simulator itself reports."""
import importlib
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "paper" / "similar"))

from common import Batch, env_kw, play  # noqa: E402
from run import TRAINED, build, main  # noqa: E402
from sched_env import SchedEnv  # noqa: E402

KW = env_kw(jobs=6)


def simulator_makespan(kw, seed, actions):
    """Play the actions with the ordinary env.step() and read its own statistics."""
    env = SchedEnv(**kw)
    env.reset(seed=seed)
    for a in actions:
        *_, info = env.step(a)
        assert not info["illegal"]
    while "stats" not in info:
        *_, info = env.step(kw["max_jobs"] * env.dims.n_machines)
    assert info["stats"]["placed"] == kw["max_jobs"]
    return info["stats"]["makespan"]


@pytest.mark.parametrize("name", TRAINED)
@pytest.mark.parametrize("kw", [KW, env_kw(jobs=5, machines=3, res=3, heavy=True)], ids=["small", "heavy"])
def test_trains_and_plays_what_the_simulator_reports(name, kw):
    torch.manual_seed(0)
    net = build(name, kw)
    before = [p.clone() for p in net.parameters()]
    net.fit(kw, 2, 1, log=lambda *_: None)
    assert any((p != q).any() for p, q in zip(before, net.parameters()))
    b = Batch(kw, range(10))
    y = net.act(b)
    assert [simulator_makespan(kw, s, a) for s, a in zip(b.seeds, b.actions)] == y.tolist()


def test_search_is_never_worse_than_its_policy():
    torch.manual_seed(0)
    net = build("slim2024", KW)
    y = play(Batch(KW, range(12)), net)
    b = Batch(KW, range(12))
    z = importlib.import_module("sgbs2022").Search(net, 3, 3).act(b)
    assert (z <= y).all() and z.mean() < y.mean()
    assert [simulator_makespan(KW, s, a) for s, a in zip(b.seeds, b.actions)] == z.tolist()


def test_scarl_probabilities_sum_to_one_over_legal_actions():
    s = Batch(KW, range(4)).state(np.arange(4))
    p = build("scarl2019", KW)(s).exp()
    assert torch.allclose(p.sum(1), torch.ones(4), atol=1e-5) and p[~s["mask"]].max() < 1e-6


def test_cvdrl_scores_only_the_shortlist_and_only_one_machine_changes():
    net = build("cvdrl2025", KW)
    b = Batch(KW, range(4))
    for i in range(4):
        b.step(i, 0)
    s = b.state(np.arange(4))
    assert (net.shortlist(s).sum(1) <= net.k + 1).all() and net.shortlist(s)[:, -1].all()
    assert ((net(s) > -1e7) == net.shortlist(s)).all()


def test_run_writes_a_table(tmp_path, capsys):
    r = main(["--method", "sgbs2022", "--jobs", "5", "--iters", "1", "--tests", "4", "--out", str(tmp_path)])
    assert set(r) >= {"tetris", "sgbs2022"} and "minus tetris" in capsys.readouterr().out
