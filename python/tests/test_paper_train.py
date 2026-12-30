"""paper/train.py: the max_ticks cut-off penalty (starvation must stay expensive)."""
import os
import sys

import numpy as np
import pytest

pytest.importorskip("torch")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "paper"))
from ptrmcts import make_env, truncation_penalty  # noqa: E402
from train import run_episode  # noqa: E402


def _always_wait(env):
    wait = env.dims.n_actions - 1

    def choose(obs, mask, prefix, expect, step):
        a = wait if mask[wait] else int(np.flatnonzero(mask)[0])
        pi = np.zeros(len(mask), np.float32)
        pi[a] = 1
        return a, pi
    return choose


def test_penalty_formula():
    env = make_env(max_ticks=50)
    env.reset(seed=1)
    wait = env.dims.n_actions - 1
    done = False
    while not done:
        done = any(env.step(wait)[2:4])  # never place: cut off at tick 50
    raw = env.raw()
    dur = raw["duration"][raw["valid"]].astype(float)
    assert len(dur) > 0 and raw["now"] == 50
    want = -sum((50 + d) / d + 10 for d in dur)
    assert truncation_penalty(env) == pytest.approx(want)
    assert truncation_penalty(env, 0.0) == 0.0
    assert truncation_penalty(env, 2.0) == pytest.approx(2 * want)
    env.close()


def test_cut_off_episode_gets_penalty_but_logged_return_does_not():
    env = make_env(max_ticks=50)
    gamma, scale = 0.999, 10.0
    s0, stats, ret0 = run_episode(env, 1, _always_wait(env), gamma, scale, trunc_penalty=0.0)
    s1, _, ret1 = run_episode(env, 1, _always_wait(env), gamma, scale, trunc_penalty=1.0)
    assert stats["placed"] < 80  # really starved, really cut off
    assert ret0 == pytest.approx(ret1)                      # logged return: true reward only
    assert s1[0][3] < s0[0][3] - 1.0                        # training target: much worse
    env.close()


def test_work_conserving_mask_blocks_wait_only_when_a_job_fits():
    from sched_env import SchedEnv
    kw = dict(machines="deeprm:n=1", jobs="poisson:n=40,rate=0.8", n_res=2, n_ticks=20, max_jobs=40,
              reward="slowdown", max_ticks=1000)
    env, ref = SchedEnv(**kw, work_conserving=True), SchedEnv(**kw)
    env.reset(seed=3), ref.reset(seed=3)
    rng = np.random.default_rng(0)
    seen_blocked = seen_free = False
    done = False
    while not done:
        m, r = env.action_masks(), ref.action_masks()
        assert (m[:-1] == r[:-1]).all()            # placements unchanged
        assert m[-1] == (r[-1] and not r[:-1].any())  # wait only when nothing fits
        seen_blocked |= r[:-1].any()
        seen_free |= not r[:-1].any()
        a = int(rng.choice(np.flatnonzero(m)))
        done = any(env.step(a)[2:4])
        ref.step(a)
    assert seen_blocked and seen_free
    env.close(), ref.close()



def test_age_keeps_growing_after_wait_clips():
    env = make_env(max_ticks=200)
    obs, _ = env.reset(seed=1)
    wait_a = env.dims.n_actions - 1
    first = None
    for t in range(60):
        if obs["valid"].any() and first is None:
            first = int(np.flatnonzero(obs["valid"])[0])
        obs, *_ = env.step(wait_a)  # never place anything
        if first is not None and t == 30:
            w30, a30 = obs["wait"][first], obs["age"][first]
    assert w30 == obs["wait"][first] == 1.0           # wait saturates at n_ticks
    assert obs["age"][first] > a30 > 1.0              # age does not
    from ptrmcts import featurize
    assert featurize(obs)["jobs"].shape[1] == env.dims.n_res * env.dims.n_ticks + 3
    env.close()


def test_pointer_net_shared_grid_encoder():
    import torch
    from ptrmcts import JOB_EXTRA, PointerNet, collate, featurize
    env = make_env()
    obs, _ = env.reset(seed=2)
    net = PointerNet.for_env(env).eval()
    d = env.dims
    assert net.grid.conv.kernel_size == (1, d.n_ticks)       # one time row per resource
    # one encoder for both: the same grid gives the same embedding
    g = torch.rand(1, 1, d.n_res * d.n_ticks)
    assert torch.equal(net.grid(g), net.grid(g.clone()))
    # both paths go through it, and nothing else encodes grids
    shapes = []
    hook = net.grid.register_forward_hook(lambda m, i, o: shapes.append(tuple(i[0].shape)))
    G, J, M = d.n_res * d.n_ticks, d.max_jobs, d.n_machines
    with torch.no_grad():
        net(torch.rand(1, J, G + JOB_EXTRA), torch.rand(1, M, G), torch.ones(1, J, dtype=torch.bool),
            torch.ones(1, J * M + 1, dtype=torch.bool))
    hook.remove()
    assert shapes == [(1, J, G), (1, M, G)]
    assert sum(type(m).__name__ == "GridEncoder" for m in net.modules()) == 1
    assert not any("job_in" in k or "mach_in" in k for k, _ in net.named_parameters())
    # logits cover every (job, machine) pair + wait; jobs are a set
    f = featurize(obs)
    assert f["jobs"].shape[1] == d.n_res * d.n_ticks + JOB_EXTRA
    mask = env.action_masks()
    with torch.no_grad():
        logits, v = net(*collate([f], [mask], "cpu"))
        perm = np.random.default_rng(0).permutation(d.max_jobs)
        fp = {"jobs": f["jobs"][perm], "mach": f["mach"], "valid": f["valid"][perm]}
        mp = np.concatenate([mask[:-1].reshape(d.max_jobs, -1)[perm].ravel(), mask[-1:]])
        lp, vp = net(*collate([fp], [mp], "cpu"))
    assert logits.shape == (1, d.n_actions)
    lj = logits[0, :-1].reshape(d.max_jobs, -1)[perm]
    assert torch.allclose(lj, lp[0, :-1].reshape(d.max_jobs, -1), atol=1e-4, equal_nan=True)
    assert torch.allclose(v, vp, atol=1e-4)
    env.close()


def test_value_transform_round_trips():
    from ptrmcts import value_h, value_h_inv
    for x in [-2000.0, -15.0, -0.3, 0.0, 0.7, 40.0]:
        assert value_h_inv(value_h(x)) == pytest.approx(x, rel=1e-4, abs=1e-4)
    assert abs(value_h(-2000.0)) < 50  # squashed


def test_bootstrapped_targets():
    from train import bootstrapped, discounted
    r, g, sc = [-1.0, -2.0, -3.0, -4.0], 0.5, 1.0
    v = [None, 10.0, 20.0, None]
    assert bootstrapped(r, v, g, sc, 0) == pytest.approx(discounted(r, g, sc))
    t = bootstrapped(r, v, g, sc, 2)
    assert t[0] == pytest.approx(-1 + 0.5 * -2 + 0.25 * 20)       # bootstraps from v[2]
    assert t[1] == pytest.approx(discounted(r, g, sc)[1])          # v[3] unknown -> full return
    assert t[2:] == pytest.approx(discounted(r, g, sc)[2:])        # near the end -> full return


def test_batched_search_matches_visit_budget():
    import torch
    from ptrmcts import ENV_KW, MCTS, PointerNet, fingerprint
    env = make_env()
    env.reset(seed=1)
    prefix = []
    for _ in range(30):
        m = env.action_masks()
        a = int(np.flatnonzero(m)[0])
        env.step(a)
        prefix.append(a)
    net = PointerNet.for_env(env).eval()
    for b in (1, 5, 8):
        mc = MCTS(net, ENV_KW, sims=21, batch=b)
        with torch.no_grad():
            c = mc.search(1, prefix, fingerprint(env), noise=True)
        assert c.sum() == 21                                 # every simulation counted once
        assert (c[~env.action_masks()] == 0).all()           # only legal actions
        assert np.isfinite(mc.root_value)
    env.close()


def test_rollout_leaf_value_is_the_rollout_policys_real_return():
    import torch
    from ptrmcts import MCTS, WORKLOADS, PointerNet, fingerprint, with_jobs
    from sched_env import SchedEnv
    kw = with_jobs(WORKLOADS["packing_small"], 8)
    env = SchedEnv(**kw)
    env.reset(seed=3)
    span, done = 0, False
    while not done:
        _, r, term, cut, _ = env.step(env.policy_action("tetris"))
        span -= r
        done = term or cut
    net = PointerNet.for_env(env).eval()
    mc = MCTS(net, kw, sims=12, gamma=1.0, reward_scale=10.0, rollout="tetris")
    mc.rp.restore(3, [])
    assert mc._rollout() == -span / 10.0          # undiscounted, scaled: -makespan / scale
    env.reset(seed=3)
    with torch.no_grad():
        c = mc.search(3, [], fingerprint(env), noise=False)
    assert c.sum() == 12 and (c[~env.action_masks()] == 0).all()
    env.close()


def test_fit_mixes_fixed_teacher_share_into_every_batch(monkeypatch):
    import types
    import train
    seen = []
    monkeypatch.setattr(train, "train_step", lambda net, opt, batch, dev, vc: (seen.append(batch), (0.0, 0.0))[1])
    args = types.SimpleNamespace(batch=8, updates=3, bc_mix=0.25, value_coef=0.5)
    buffer, anchor = [("self",)] * 20, [("teacher",)] * 5
    train.fit(None, None, buffer, args, "cpu", np.random.default_rng(0), anchor)
    assert len(seen) == 3
    for b in seen:
        assert len(b) == 8 and sum(x == ("teacher",) for x in b) == 2


def test_ppo_train_env_uses_training_seeds_and_scales_reward():
    from ppo import TrainEnv
    from ptrmcts import ENV_KW, EVAL_SEED_START, train_seed_range
    seeds = train_seed_range(1, 100)
    env = TrainEnv(dict(ENV_KW), seeds, offset=3, stride=2, scale=10.0, trunc_penalty=0.0)
    ref = make_env()
    obs, _ = env.reset()
    ref_obs, _ = ref.reset(seed=seeds[3])
    assert np.array_equal(obs["jobs"], ref_obs["jobs"]) and seeds[3] < EVAL_SEED_START
    a = int(np.flatnonzero(env.action_masks())[0])
    _, r, *_ = env.step(a)
    _, r_ref, *_ = ref.step(a)
    assert r == pytest.approx(r_ref / 10.0)


def test_ppo_ptr_policy_only_picks_legal_actions():
    import torch
    from ppo import PtrPolicy
    from stable_baselines3.common.utils import obs_as_tensor
    env = make_env()
    pol = PtrPolicy(env.observation_space, env.action_space, lambda _: 1e-4, ptr_kw={"d": 32})
    obs, _ = env.reset(seed=3)
    for _ in range(30):
        mask = env.action_masks()
        o = {k: v[None] for k, v in obs_as_tensor(obs, "cpu").items()}
        a, v, lp = pol(o, action_masks=mask[None])
        assert mask[int(a)] and torch.isfinite(lp).all() and v.shape == (1, 1)
        obs, _, term, trunc, _ = env.step(int(a))
        if term or trunc:
            break


def test_tournament_groups_pad_and_maps_back():
    from tournament import tournament_action, window_mask, window_obs
    W, M, J = 10, 1, 25
    rng = np.random.default_rng(0)
    obs = {"jobs": rng.random((J, 2, 4)).astype(np.float32), "valid": np.ones(J, np.float32),
           "wait": np.zeros(J, np.float32), "age": np.arange(J, dtype=np.float32), "machines": np.zeros((1, 2, 4))}
    mask = np.ones(J * M + 1, bool)
    calls = []

    def probs(o, m):  # prefers the job with the largest age; padded slots must be masked
        calls.append(int(m[:-1].sum()))
        assert o["jobs"].shape[0] == W and not o["valid"][int(m[:-1].sum()):].any()
        p = np.where(m[:-1], o["age"] + 1, 0)
        return np.append(p, 0.0) / p.sum()

    assert tournament_action(probs, obs, mask, W, M) == 24
    assert calls == [10, 10, 5, 3]  # groups 10,10,5 then a final round of 3 winners
    wm = window_mask(mask, np.array([3, 7]), W, M)
    assert wm[:2].all() and not wm[2:-1].any() and wm[-1]
    assert window_obs(obs, np.array([3, 7]), W)["age"][:2].tolist() == [3, 7]


def test_deepsets_cnn_pointer_net_is_permutation_equivariant_and_size_free():
    import torch
    from ptrmcts import PointerNet
    torch.manual_seed(0)
    net = PointerNet(2, 20, d=32, layers=2, mixer="deepsets", conv_layers=3).eval()
    assert not hasattr(net, "enc")
    for J in (5, 12):
        jobs = torch.rand(1, J, 43)
        jobs[..., -1] = 1
        mach = torch.rand(1, 1, 40)
        valid = torch.ones(1, J, dtype=torch.bool)
        mask = torch.ones(1, J + 1, dtype=torch.bool)
        perm = torch.randperm(J)
        l1, v1 = net(jobs, mach, valid, mask)
        l2, v2 = net(jobs[:, perm], mach, valid, mask)
        assert torch.allclose(l1[0, :J][perm], l2[0, :J], atol=1e-5) and torch.allclose(v1, v2, atol=1e-5)


def test_packing_small_is_packing_with_smaller_demand():
    from ptrmcts import BC_TEACHER, WORKLOADS, with_jobs
    from sched_env import SchedEnv
    w = WORKLOADS["packing_small"]
    assert {k: v for k, v in w.items() if k != "machines"} == {k: v for k, v in WORKLOADS["packing"].items() if k != "machines"}
    assert BC_TEACHER["packing_small"] == "tetris"
    env = SchedEnv(**with_jobs(w, 50))
    for seed in range(5):
        obs, _ = env.reset(seed=seed)
        d = obs["jobs"][:, :, 0][obs["valid"] > 0] * 100
        assert len(d) == 50 and d.min() >= 15 - 1e-3 and d.max() <= 55 + 1e-3


def test_packing_mixed_has_half_short_jobs():
    from ptrmcts import WORKLOADS, with_jobs
    from sched_env import SchedEnv
    env = SchedEnv(**with_jobs(WORKLOADS["packing_mixed"], 50))
    durs = []
    for seed in range(10):
        obs, _ = env.reset(seed=seed)
        g = obs["jobs"][obs["valid"] > 0]  # (jobs, res, ticks)
        d = (g.max(axis=1) > 0).sum(axis=1)
        dem = g[:, :, 0] * 100
        assert dem.min() >= 15 - 1e-3 and dem.max() <= 55 + 1e-3
        durs.extend(d.tolist())
    assert set(durs) <= {1, 2, 3, 4, 5}
    frac_short = sum(x < 5 for x in durs) / len(durs)
    assert 0.4 < frac_short < 0.6


def test_jobs_min_gives_random_job_count_per_episode():
    from ptrmcts import WORKLOADS, with_jobs
    from sched_env import SchedEnv
    kw = with_jobs(WORKLOADS["packing_mixed"], 100, 20)
    assert kw["max_jobs"] == 100 and kw["jobs"] == "batch:n=20-100"
    env = SchedEnv(**kw)
    counts = []
    for seed in range(40):
        obs, _ = env.reset(seed=seed)
        counts.append(int(obs["valid"].sum()))
        obs2, _ = env.reset(seed=seed)
        assert int(obs2["valid"].sum()) == counts[-1]
    assert min(counts) >= 20 and max(counts) <= 100 and len(set(counts)) > 10
    # the fixed-count env sees the same first jobs for the same seed
    fixed = SchedEnv(**with_jobs(WORKLOADS["packing_mixed"], 100))
    obs, _ = env.reset(seed=3)
    full, _ = fixed.reset(seed=3)
    k = int(obs["valid"].sum())
    assert np.array_equal(obs["jobs"][:k], full["jobs"][:k])
    with pytest.raises(ValueError):
        with_jobs(WORKLOADS["deeprm"], 20, 10)


def test_packing_workload_return_is_minus_makespan():
    from ptrmcts import WORKLOADS, with_jobs
    from sched_env import SchedEnv
    env = SchedEnv(**with_jobs(WORKLOADS["packing"], 30))
    spans = {}
    for pol in ("sjf", "fifo", "tetris"):
        spans[pol] = []
        for seed in range(20):
            env.reset(seed=seed)
            assert env.raw()["valid"].sum() == 30  # every job is there at tick 0
            assert set(env.raw()["duration"]) == {5}
            ret, done = 0.0, False
            while not done:
                _, r, term, trunc, info = env.step(env.policy_action(pol))
                ret += r
                done = term or trunc
            assert term and info["stats"]["placed"] == 30
            assert ret == -info["stats"]["makespan"]
            spans[pol].append(info["stats"]["makespan"])
    assert spans["sjf"] == spans["fifo"]  # nothing to sort by
    assert np.mean(spans["tetris"]) < np.mean(spans["sjf"])


def test_makespan_cutoff_penalty_is_in_ticks():
    from ptrmcts import WORKLOADS, with_jobs
    from sched_env import SchedEnv
    env = SchedEnv(**{**with_jobs(WORKLOADS["packing"], 4), "max_ticks": 3})
    env.reset(seed=0)
    trunc = False
    while not trunc:
        _, _, _, trunc, _ = env.step(env.action_space.n - 1)
    assert truncation_penalty(env) == -4 * (5 + 10)


def test_checkpoint_is_written_even_if_every_net_is_rejected(tmp_path, monkeypatch):
    import torch
    import train
    monkeypatch.setattr(train, "greedy_score", lambda *a: -1.0)  # never better than the first
    out = tmp_path / "ptr.pt"
    monkeypatch.setattr(sys, "argv", ["train.py", "--workload", "packing", "--jobs", "5", "--iters", "2", "--episodes", "1",
                                      "--sims", "2", "--bc-episodes", "2", "--bc-epochs", "1", "--updates", "1",
                                      "--batch", "8", "--out", str(out)])
    train.main()
    ck = torch.load(out, weights_only=True)
    assert [r["accepted"] for r in ck["log"]] == [False, False]
    assert ck["env"]["reward"] == "makespan" and ck["args"]["bc_teacher"] == "tetris"


def test_cut_off_episode_does_not_report_a_short_makespan(tmp_path):
    import evaluate
    from ptrmcts import WORKLOADS, with_jobs
    from sched_env import SchedEnv
    env = SchedEnv(**{**with_jobs(WORKLOADS["packing"], 4), "max_ticks": 30})
    m, _ = evaluate.run(env, 0, lambda e, o, s, p: e.action_space.n - 1, tmp_path / "t.jsonl")  # always wait
    assert m["truncated"] == 1 and m["unplaced"] == 4 and m["makespan"] == 30


def test_completion_reward_return_is_minus_total_completion_time(tmp_path):
    from evaluate import read_trace
    from ptrmcts import WORKLOADS, with_jobs, with_reward
    from sched_env import SchedEnv
    for wl in ("packing_small", "deeprm"):
        env = SchedEnv(**with_reward(with_jobs(WORKLOADS[wl], 12), "completion"))
        assert env.reward == "neg_in_system"
        for seed in range(3):
            env.start_trace(str(tmp_path / "t.jsonl"))
            env.reset(seed=seed)
            ret, done = 0.0, False
            while not done:
                _, r, term, cut, _ = env.step(env.policy_action("tetris"))
                ret += r
                done = term or cut
            env.stop_trace()
            m, _ = read_trace(tmp_path / "t.jsonl")
            assert m["unplaced"] == 0
            assert ret == pytest.approx(-m["completion"] * 12)  # sum over jobs of (done tick - arrival)
        env.close()
    with pytest.raises(ValueError):
        with_reward(WORKLOADS["packing"], "nope")


def test_completion_cutoff_penalty_charges_age_plus_duration():
    from ptrmcts import CUTOFF_CONST, WORKLOADS, truncation_penalty, with_jobs, with_reward
    from sched_env import SchedEnv
    # online arrivals, so age (now - arrival) differs from now
    env = SchedEnv(**{**with_reward(with_jobs(WORKLOADS["deeprm"], 12), "completion"), "max_ticks": 15})
    env.reset(seed=0)
    done = False
    while not done:  # only wait: every job is still waiting at the cut
        _, _, term, cut, _ = env.step(len(env.action_masks()) - 1)
        done = term or cut
    raw = env.raw()
    v = raw["valid"]
    want = -np.sum(raw["now"] - raw["arrival"][v] + raw["duration"][v] + CUTOFF_CONST)
    assert len(set(raw["arrival"][v])) > 1 and raw["arrival"][v].max() > 0
    assert truncation_penalty(env) == pytest.approx(want)
    env.close()


def test_pooled_encoder_keeps_size_and_permutation_equivariance():
    import torch
    from ptrmcts import GridEncoder, PointerNet
    torch.manual_seed(0)
    enc = GridEncoder(2, 20, 64, channels=64, conv_layers=2, pool=True)
    assert enc.conv.in_channels == 3 * 64  # input + max pool + avg pool
    x = torch.rand(3, 5, 40)
    assert enc(x).shape == (3, 5, 64)
    net = PointerNet(2, 20, channels=64, pool=True, mixer="deepsets", layers=2).eval()
    old = PointerNet(2, 20)  # defaults unchanged: old checkpoints still load
    assert old.grid.conv.in_channels == 1 and not old.grid.pool
    J, M = 6, 2
    jobs, mach = torch.rand(1, J, 43), torch.rand(1, M, 40)
    valid, mask = torch.ones(1, J, dtype=torch.bool), torch.ones(1, J * M + 1, dtype=torch.bool)
    perm = torch.randperm(J)
    l1, v1 = net(jobs, mach, valid, mask)
    l2, v2 = net(jobs[:, perm], mach, valid, mask)
    assert torch.allclose(l1[0, :-1].reshape(J, M)[perm], l2[0, :-1].reshape(J, M), atol=1e-5)
    assert torch.allclose(v1, v2, atol=1e-5)


@pytest.mark.parametrize("reward", ["completion", "makespan", "slowdown"])
def test_cutoff_penalty_charges_running_jobs_what_they_still_owe(reward):
    from ptrmcts import WORKLOADS, truncation_penalty, with_jobs, with_reward
    from sched_env import SchedEnv
    kw = with_reward(with_jobs(WORKLOADS["packing_mixed"], 2), reward)
    total = []
    for max_ticks in (2000, 1):  # to the end / cut while jobs run
        env = SchedEnv(**{**kw, "max_ticks": max_ticks})
        env.reset(seed=3)
        ret, done = 0.0, False
        while not done:
            _, r, term, cut, _ = env.step(env.policy_action("fifo"))
            ret += r
            done = term or cut
        if cut:
            assert not env.raw()["valid"].any() and len(env.running()[0]) > 0
            ret += truncation_penalty(env)
        total.append(ret)
        env.close()
    assert total[0] == pytest.approx(total[1])


def test_completion_counts_jobs_left_unplaced_at_the_cut(tmp_path):
    import evaluate
    from ptrmcts import WORKLOADS, with_jobs
    from sched_env import SchedEnv
    env = SchedEnv(**{**with_jobs(WORKLOADS["packing"], 4), "max_ticks": 30})
    m, _ = evaluate.run(env, 0, lambda e, o, s, p: e.action_space.n - 1, tmp_path / "t.jsonl")
    assert m["wait"] == 30 and m["completion"] == 35 and m["slowdown"] == 7  # 5-tick jobs
    env.close()


def test_padded_action_maps_back_to_the_small_env():
    from tournament import padded_action
    J, W, M = 3, 5, 2
    obs = {"machines": np.zeros((M, 2, 4)), "jobs": np.ones((J, 2, 4)), "valid": np.ones(J),
           "wait": np.zeros(J), "age": np.zeros(J)}
    mask = np.array([1, 0, 1, 1, 0, 1, 1], bool)

    def check(ret):
        def predict(o, m):
            assert o["jobs"].shape[0] == W and o["valid"].tolist() == [1, 1, 1, 0, 0]
            assert m.tolist() == [True, False, True, True, False, True] + [False] * 4 + [True]
            return ret
        return predict
    assert padded_action(check(5), obs, mask, W, M) == 5        # job 2 on machine 1
    assert padded_action(check(W * M), obs, mask, W, M) == J * M  # wait


def test_ppo_smaller_jobs_and_mismatched_sidecar(tmp_path, monkeypatch):
    pytest.importorskip("sb3_contrib")
    import evaluate
    import json
    import ppo
    out = tmp_path / "m.zip"
    monkeypatch.setattr(sys, "argv", ["ppo.py", "--workload", "packing_small", "--jobs", "6", "--steps", "16", "--envs", "1",
                                      "--n-steps", "16", "--batch", "8", "--epochs", "1", "--out", str(out)])
    ppo.main()
    ev = ["evaluate.py", "--ppo", str(out), "--jobs", "4", "--episodes", "1", "--policies", "sjf", "--out", str(tmp_path / "e.json")]
    monkeypatch.setattr(sys, "argv", ev)
    evaluate.main()
    assert json.loads((tmp_path / "e.json").read_text())["episodes"]["ppo"][0]["unplaced"] == 0
    out.write_bytes(out.read_bytes() + b"x")  # weights of another run
    with pytest.raises(SystemExit, match="does not belong"):
        evaluate.main()


def test_old_architecture_checkpoint_gets_a_clear_error():
    import torch
    from ptrmcts import PointerNet, load_weights
    with pytest.raises(SystemExit, match="predates the shared grid encoder"):
        load_weights(PointerNet(2, 20), {"job_in.weight": torch.zeros(1)}, "old.pt")


def test_rejected_iteration_restores_the_optimizer(tmp_path, monkeypatch):
    import train
    seen = []
    real = train.fit

    def spy(net, opt, *a, **k):
        seen.append([float(s["step"]) for s in opt.state_dict()["state"].values()])
        return real(net, opt, *a, **k)
    monkeypatch.setattr(train, "fit", spy)
    monkeypatch.setattr(train, "greedy_score", lambda *a: -1.0)  # reject every iteration
    monkeypatch.setattr(sys, "argv", ["train.py", "--workload", "packing", "--jobs", "5", "--iters", "3", "--episodes", "1",
                                      "--sims", "2", "--bc-episodes", "2", "--bc-epochs", "1", "--updates", "1",
                                      "--batch", "8", "--out", str(tmp_path / "p.pt")])
    train.main()
    assert len(seen) == 3 and seen[0] and seen[0] == seen[1] == seen[2]


def test_with_machines_two_full_machines_equal_lengths_at_tick_0():
    from ptrmcts import WORKLOADS, with_jobs, with_machines
    from sched_env import SchedEnv
    kw = with_jobs(WORKLOADS["packing_small"], 20)
    assert with_machines(kw, None) == kw
    ends = {}
    for m in (1, 2):
        env = SchedEnv(**with_machines(kw, m))
        obs, _ = env.reset(seed=3)
        assert env.dims.n_machines == m and env.dims.n_actions == 20 * m + 1
        raw = env.raw()
        assert raw["valid"].sum() == 20 and set(raw["duration"][raw["valid"]]) == {5}
        assert (obs["machines"] == obs["machines"].max()).all()  # every machine has the full capacity
        done = False
        while not done:
            _, _, term, trunc, info = env.step(env.policy_action("tetris"))
            done = term or trunc
        ends[m] = info["stats"]["makespan"]
        env.close()
    assert ends[2] < ends[1]
    with pytest.raises(ValueError):
        with_machines(kw, 0)


def test_online_fixed_workload_and_rate():
    from ptrmcts import WORKLOADS, with_jobs, with_machines, with_rate
    from sched_env import SchedEnv
    kw = with_machines(with_jobs(WORKLOADS["online_fixed"], 30), 2)
    arrivals = {}
    for rate in (0.5, 2.0):
        env = SchedEnv(**with_rate(kw, rate))
        env.reset(seed=4)
        seen, done = {}, False
        while not done:
            raw = env.raw()
            for d, a in zip(raw["duration"][raw["valid"]], raw["arrival"][raw["valid"]]):
                assert d == 5
                seen[int(a)] = True
            _, _, term, trunc, _ = env.step(env.policy_action("sjf"))
            done = term or trunc
        arrivals[rate] = max(seen)
        env.close()
    assert arrivals[0.5] > arrivals[2.0] > 0  # jobs arrive over time, faster at a higher rate
    with pytest.raises(ValueError):
        with_rate(WORKLOADS["packing_small"], 1.0)


def test_lookahead_never_worse_than_its_base_and_refuses_online():
    from lookahead import Lookahead
    from ptrmcts import WORKLOADS, with_jobs, with_machines, with_reward
    from sched_env import SchedEnv
    kw = with_machines(with_reward(with_jobs(WORKLOADS["packing_mixed"], 12), "completion"), 2)
    look = Lookahead(kw, base="sjf")
    better = 0
    for seed in range(6):
        totals = {}
        for name in ("sjf", "look"):
            env = SchedEnv(**kw)
            env.reset(seed=seed)
            prefix, total, done = [], 0.0, False
            while not done:
                a = env.policy_action("sjf") if name == "sjf" else look.action(env, seed, prefix)
                _, r, term, trunc, _ = env.step(a)
                prefix.append(a)
                total += r
                done = term or trunc
            totals[name] = total
            env.close()
        assert totals["look"] >= totals["sjf"] - 1e-9
        better += totals["look"] > totals["sjf"]
    assert better > 0 and look.rollouts > 0
    with pytest.raises(SystemExit):
        Lookahead(WORKLOADS["online_fixed"])


def test_bimodal_workloads():
    from ptrmcts import WORKLOADS, with_jobs, with_machines
    from sched_env import SchedEnv
    for name, batch in (("bimodal", True), ("bimodal_online", False)):
        env = SchedEnv(**with_machines(with_jobs(WORKLOADS[name], 40), 2))
        env.reset(seed=3)
        durs, arrivals, done = set(), set(), False
        while not done:
            raw = env.raw()
            durs.update(int(d) for d in raw["duration"][raw["valid"]])
            arrivals.update(int(a) for a in raw["arrival"][raw["valid"]])
            _, _, term, trunc, _ = env.step(env.policy_action("sjf"))
            done = term or trunc
        env.close()
        assert durs & {1, 2, 3} and durs & set(range(10, 16))  # both modes appear
        assert durs <= {1, 2, 3} | set(range(10, 16))
        assert (arrivals == {0}) == batch


def test_bimodal_uniform_demand_constant_and_varied():
    from ptrmcts import WORKLOADS, with_jobs
    from sched_env import SchedEnv
    env = SchedEnv(**with_jobs(WORKLOADS["bimodal_uniform"], 60))
    env.reset(seed=5)
    raw = env.raw()
    usage = raw["jobs"][raw["valid"]]
    durs = raw["duration"][raw["valid"]]
    env.close()
    assert set(int(d) for d in durs) <= set(range(1, 16)) and len(set(int(d) for d in durs)) > 5
    vals = set()  # (job, res, tick): constant over the duration, 1..100, varied across jobs
    for u, d in zip(usage, durs):
        for r in range(u.shape[0]):
            line = u[r, :int(d)]
            assert (line == line[0]).all() and 1 <= line[0] <= 100
            vals.add(int(line[0]))
    assert len(vals) > 10
    assert any(v < 45 for v in vals) and any(v > 55 for v in vals)  # both modes


def test_dur_mean_moves_durations():
    import numpy as np
    from ptrmcts import WORKLOADS, with_dur_mean, with_jobs
    from sched_env import SchedEnv
    means = {}
    for m in (4, 7, 11):
        env = SchedEnv(**with_dur_mean(with_jobs(WORKLOADS["bimodal_uniform"], 100), m))
        ds = []
        for seed in range(10):
            env.reset(seed=seed)
            raw = env.raw()
            ds += list(raw["duration"][raw["valid"]])
        env.close()
        means[m] = float(np.mean(ds))
        assert 1 <= min(ds) and max(ds) <= 15
    assert abs(means[7] - 7) < 0.3 and means[4] < means[7] < means[11]
    with pytest.raises(ValueError):
        with_dur_mean(WORKLOADS["packing_small"], 5)


def test_uniform_gamma_workload():
    import numpy as np
    from ptrmcts import WORKLOADS, with_machines, with_rate
    from sched_env import SchedEnv
    w = WORKLOADS["uniform_gamma"]
    assert w["jobs"].startswith("gamma:") and "dur_mean" not in w["machines"]
    assert with_rate(w, 0.3)["jobs"] == "gamma:n=500,rate=0.3,shape=0.5"
    # durations uniform 1..15 (same generator, all jobs visible in batch form)
    env = SchedEnv(**{**with_machines(w, 2), "jobs": "batch:n=500"})
    ds = []
    for seed in range(4):
        env.reset(seed=seed)
        raw = env.raw()
        ds += list(raw["duration"][raw["valid"]])
    env.close()
    counts = np.bincount(ds, minlength=16)[1:]
    assert len(ds) == 2000 and counts.min() > 80  # every length 1..15 common: uniform, not normal
    # gamma arrivals run end to end
    env = SchedEnv(**with_machines(w, 2))
    env.reset(seed=0)
    done, steps = False, 0
    while not done:
        _, _, term, trunc, _ = env.step(env.policy_action("fifo"))
        done, steps = term or trunc, steps + 1
    env.close()
    assert steps > 500


def _plain_return(kw, act, seed):
    """Return of one episode under the env's own reward (minus total completion time)."""
    from sched_env import SchedEnv
    e = SchedEnv(**kw)
    e.reset(seed=seed)
    total, done = 0.0, False
    while not done:
        _, r, term, trunc, _ = e.step(act(e))
        total += r
        done = term or trunc
    return total


def test_vs_sjf_reward_sums_to_completion_time_saved():
    from ppo import TrainEnv
    from ptrmcts import env_config, train_seed_range, with_jobs, with_machines
    kw = with_machines(with_jobs(env_config(None, "uniform_gamma"), 40), 2)
    seeds = train_seed_range(1, 100)
    env = TrainEnv(kw, seeds, offset=0, stride=1, scale=10.0, trunc_penalty=1.0, baseline="sjf")

    def episode(policy):
        env.reset()
        rs, done = [], False
        while not done:
            _, r, term, trunc, info = env.step(env.env.policy_action(policy))
            rs.append(r)
            done = term or trunc
        return np.array(rs), info

    # playing sjf itself: zero at every step, not only in total
    rs, info = episode("sjf")
    assert np.allclose(rs, 0) and info["vs_baseline"] == pytest.approx(0)
    # any other policy: sjf's total completion time minus ours, on the same seed
    for k, name in enumerate(["random", "sjf_best_fit", "tetris", "fifo"], start=1):
        rs, info = episode(name)
        sjf = _plain_return(kw, lambda e: e.policy_action("sjf"), seeds[k])
        own = _plain_return(kw, lambda e: e.policy_action(name), seeds[k])
        assert rs.sum() * 10.0 == pytest.approx(own - sjf) and own != sjf
        assert info["vs_baseline"] == pytest.approx((own - sjf) / -sjf)


def test_vs_sjf_reward_pays_the_rest_when_cut_off():
    from ppo import TrainEnv
    from ptrmcts import ENV_KW, train_seed_range
    kw = {**ENV_KW, "reward": "neg_in_system", "max_ticks": 60}
    seeds = train_seed_range(1, 10)
    env = TrainEnv(kw, seeds, offset=0, stride=1, scale=1.0, trunc_penalty=1.0, baseline="sjf")
    env.reset()
    total, done = 0.0, False
    while not done:  # never place anything
        _, r, term, trunc, info = env.step(env.action_space.n - 1)
        total += r
        done = term or trunc
    assert trunc and total < 0
    own = _plain_return(kw, lambda e: e.action_space.n - 1, seeds[0]) + truncation_penalty(env.env, 1.0)
    assert total == pytest.approx(own - _plain_return(kw, lambda e: e.policy_action("sjf"), seeds[0]))


def test_ppo_trains_and_evaluates_with_vs_sjf_reward(tmp_path, monkeypatch, capsys):
    pytest.importorskip("sb3_contrib")
    import evaluate
    import json
    import ppo
    out = tmp_path / "m.zip"
    monkeypatch.setattr(sys, "argv", ["ppo.py", "--workload", "uniform_gamma", "--reward", "vs_sjf", "--jobs", "6", "--machines", "2",
                                      "--steps", "128", "--envs", "2", "--n-steps", "64", "--batch", "32", "--epochs", "1",
                                      "--out", str(out)])
    ppo.main()
    assert "vs_sjf_pct" in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", ["evaluate.py", "--ppo", str(out), "--episodes", "1", "--policies", "sjf", "--sims", "0",
                                      "--out", str(tmp_path / "e.json")])
    evaluate.main()
    d = json.loads((tmp_path / "e.json").read_text())
    assert d["env"]["reward"] == "neg_in_system" and "ppo" in d["episodes"]


def _cnn3_batch(n_steps=60):
    """Real observations (random play, 2 machines, 12 slots) as network inputs."""
    import torch
    from ppo import obs_to_net
    from ptrmcts import env_config, with_jobs, with_machines
    from sched_env import SchedEnv
    env = SchedEnv(**with_machines(with_jobs(env_config(None, "uniform_gamma"), 12), 2))
    obs, _ = env.reset(seed=3)
    seen, masks = [], []
    for _ in range(n_steps):
        seen.append(obs)
        masks.append(env.action_masks())
        obs, _, term, trunc, _ = env.step(env.policy_action("random"))
        if term or trunc:
            obs, _ = env.reset(seed=4)
    batch = {k: torch.as_tensor(np.stack([o[k] for o in seen])) for k in seen[0]}
    return (*obs_to_net(batch), torch.as_tensor(np.stack(masks)))


def test_depthwise_ticks_equals_torch_depthwise_conv():
    import torch
    from ptrmcts import DepthwiseTicks
    for k, pad in ((3, 1), (5, 0)):
        ours, ref = DepthwiseTicks(8, k, pad), torch.nn.Conv2d(8, 8, (1, k), padding=(0, pad), groups=8)
        ref.weight.data = ours.weight.data[:, None, None].clone()
        ref.bias.data = ours.bias.data.clone()
        x = torch.rand(4, 8, 2, 5)
        assert torch.allclose(ours(x), ref(x), atol=1e-6)


def test_cnn3_size_and_every_weight_is_trained():
    import torch
    from ptrmcts import Cnn3Net
    torch.manual_seed(0)
    net = Cnn3Net(2, 20)
    assert sum(p.numel() for p in net.parameters()) == 419_331
    jobs, mach, valid, mask = _cnn3_batch()
    logits, v = net(jobs, mach, valid, mask)
    assert logits.shape == mask.shape and v.shape == (len(mask),)
    assert torch.isfinite(logits[mask]).all() and (logits[mask] > net.NO_FIT / 2).all()  # every legal pair was scored
    assert torch.isinf(logits[~mask]).all()
    (logits[mask].pow(2).sum() + v.pow(2).sum()).backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in net.parameters())


def test_cnn3_ignores_job_order_and_empty_slots():
    import torch
    from ptrmcts import Cnn3Net
    torch.manual_seed(0)
    net = Cnn3Net(2, 20).eval()
    jobs, mach, valid, mask = _cnn3_batch()
    B, J, M = len(jobs), jobs.shape[1], mach.shape[1]
    logits, v = net(jobs, mach, valid, mask)
    perm = torch.randperm(J)
    pair = mask[:, :-1].reshape(B, J, M)
    l2, v2 = net(jobs[:, perm], mach, valid[:, perm], torch.cat([pair[:, perm].reshape(B, -1), mask[:, -1:]], 1))
    assert torch.allclose(v, v2, atol=1e-5)
    assert torch.allclose(logits[:, :-1].reshape(B, J, M)[:, perm], l2[:, :-1].reshape(B, J, M), atol=1e-4)
    # 5 more empty slots change nothing
    l3, v3 = net(torch.cat([jobs, jobs.new_zeros(B, 5, jobs.shape[2])], 1), mach, torch.cat([valid, valid.new_zeros(B, 5)], 1),
                 torch.cat([mask[:, :-1], mask.new_zeros(B, 5 * M), mask[:, -1:]], 1))
    assert torch.allclose(v, v3, atol=1e-5) and torch.allclose(logits[:, :-1], l3[:, :J * M], atol=1e-4)
    # no waiting job at all: only wait can be scored
    l4, v4 = net(jobs * 0, mach, valid & False, mask)
    assert torch.isfinite(v4).all() and torch.isfinite(l4[:, -1][mask[:, -1]]).all()


def test_ppo_cnn3_trains_and_evaluates_on_more_jobs(tmp_path, monkeypatch):
    pytest.importorskip("sb3_contrib")
    import evaluate
    import json
    import ppo
    out = tmp_path / "m.zip"
    monkeypatch.setattr(sys, "argv", ["ppo.py", "--workload", "uniform_gamma", "--policy", "cnn3", "--reward", "vs_sjf", "--jobs", "6",
                                      "--machines", "2", "--steps", "64", "--envs", "2", "--n-steps", "32", "--batch", "32",
                                      "--epochs", "1", "--out", str(out)])
    ppo.main()
    monkeypatch.setattr(sys, "argv", ["evaluate.py", "--ppo", str(out), "--jobs", "15", "--episodes", "1", "--policies", "sjf",
                                      "--sims", "0", "--max-ticks", "100",  # a barely trained model may only wait
                                      "--out", str(tmp_path / "e.json")])
    evaluate.main()
    e = json.loads((tmp_path / "e.json").read_text())["episodes"]["ppo_tour6"][0]
    assert e["illegal"] == 0
