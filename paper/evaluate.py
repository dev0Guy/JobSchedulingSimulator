"""Evaluate the pointer network (greedy and with MCTS) against the built-in
heuristics on the *same* seeded workloads.

    PYTHONPATH=python:paper python paper/evaluate.py paper/out/ptr.pt --episodes 20 --sims 32

Fairness / reproducibility
  * Every policy runs on seeds EVAL_SEED_START + 0..N-1 (disjoint from the
    training seeds). The seed fixes the arrival process and every job's
    demand profile, so all policies see the same workload.
  * This is checked, not assumed: for every seed a reference run with a
    pool large enough to admit every job records the full workload (job id
    -> arrival tick, duration, demand grid). Each policy's run is recorded
    with the trace observer and must have the same jobs at the same ticks,
    and every job it admitted must have the reference profile -- including
    jobs another policy rejected for a full pool.
  * Training and evaluation seeds must not overlap (checked from the
    checkpoint's training arguments).
  * Engine determinism is checked too: the first policy is run twice per
    seed and the two trace files must be byte-identical.

Metrics per episode (from the trace): average slowdown (wait + dur) / dur,
average wait, makespan, total reward, jobs rejected (full pool, impossible)
admitted jobs left unplaced, and episodes cut off at --max-ticks. Jobs
unplaced at the cut count as placed at that tick (a lower bound).
Writes paper/out/eval.json and prints a mean ± std table.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from tournament import padded_action, tournament_action, window_mask, window_obs

from ptrmcts import (REWARDS, WORKLOADS, EVAL_SEED_START, with_reward, MCTS, PointerNet, act_greedy, atomic_write, fingerprint, with_jobs, with_machines, with_rate, with_dur_mean,
                     train_seed_range, load_weights, read_ppo_meta)
from sched_env import SchedEnv

BUILTIN = ["fifo", "sjf", "best_fit", "tetris", "tetris_srpt", "packer",
           "area_first", "sjf_tetris", "sjf_best_fit", "adaptive_fit", "random"]
# also available with --policies: lpt, l2, knapsack, knapsack_search (docs/heuristics.md)


def read_trace(path: Path) -> tuple[dict, dict]:
    """-> (metrics, workload) of the single episode in `path`."""
    work: dict[int, tuple] = {}
    places = []
    done = None
    for line in path.read_text().splitlines():
        e = json.loads(line)
        if e["type"] == "arrive":
            work[e["id"]] = (e["t"], e["dur"], json.dumps(e["demand"]))
        elif e["type"] == "reject":
            work.setdefault(e["id"], (e["t"], None, None, e["reason"]))  # profile not in the trace
        elif e["type"] == "place":
            places.append(e)
        elif e["type"] == "done":
            done = e
    sd = [(p["t"] - p["arrival"] + p["dur"]) / p["dur"] for p in places]
    wait = [p["t"] - p["arrival"] for p in places]
    comp = [p["t"] - p["arrival"] + p["dur"] for p in places]
    if done and done.get("truncated"):
        # admitted jobs never placed: counted as if placed at the cut-off (a
        # lower bound), or a policy that starves jobs would look better
        placed = {p["id"] for p in places}
        for k, v in work.items():
            if v[1] is not None and k not in placed:
                w = done["t"] - v[0]
                wait.append(w)
                comp.append(w + v[1])
                sd.append((w + v[1]) / v[1])
    m = {"slowdown": float(np.mean(sd)) if sd else float("nan"),
         "wait": float(np.mean(wait)) if wait else float("nan"),
         "completion": float(np.mean(comp)) if comp else float("nan"),
         "makespan": done["makespan"] if done else None,
         "unplaced": sum(1 for v in work.values() if v[1] is not None) - len(places),  # admitted, never placed
         "rejected": sum(1 for v in work.values() if v[1] is None),
         "truncated": int(bool(done and done.get("truncated")))}
    return m, work


def same_workload(ref: dict, run: dict) -> bool:
    """`run` has exactly the reference jobs at the same ticks, and every job
    it admitted has the reference duration and demand. (`ref` admitted every
    job, so this also covers jobs this or another policy rejected.)"""
    if ref.keys() != run.keys():
        return False
    for k, v in run.items():
        if v[0] != ref[k][0]:
            return False
        if v[1] is not None and v[1:3] != ref[k][1:3]:
            return False
    return True


def reference_workload(env_kw: dict, seed: int, path: Path) -> dict:
    """Full workload of `seed`: a run with a pool big enough to admit every job."""
    env = SchedEnv(**{**env_kw, "max_jobs": max(1024, env_kw["max_jobs"])})
    _, work = run(env, seed, lambda e, o, s, p: e.policy_action("fifo"), path)
    env.close()
    full = [k for k, v in work.items() if v[1] is None and v[3] == "pool_full"]
    if full:
        raise SystemExit(f"reference run for seed {seed} still rejected {len(full)} jobs for a full pool")
    return work


def run(env, seed, policy, trace: Path) -> dict:
    """One episode with `policy(env, obs, seed, prefix) -> action`; returns metrics."""
    env.start_trace(str(trace))
    obs, _ = env.reset(seed=seed)
    total, prefix, done = 0.0, [], False
    t0 = time.time()
    while not done:
        a = policy(env, obs, seed, prefix)
        obs, r, term, trunc, info = env.step(a)
        total += r
        prefix.append(a)
        done = term or trunc
    env.stop_trace()
    m, work = read_trace(trace)
    if m["truncated"]:
        # the engine's makespan covers placed jobs only (0 if none was placed),
        # which would make a policy that never finishes look best; the cut-off
        # tick is a lower bound of the real one
        m["makespan"] = info["stats"]["now"]
    m.update(reward=total, sec=time.time() - t0, illegal=info["stats"]["illegal"])
    return m, work


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", nargs="?", help="model from train.py (omit: heuristics only)")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--seed-start", type=int, default=EVAL_SEED_START)
    ap.add_argument("--sims", type=int, default=32, help="MCTS simulations per move (0 = skip ptr+mcts)")
    ap.add_argument("--rollout", default=None,
                    help="ptr+mcts: value leaves by playing this built-in policy to the end (e.g. tetris) instead of the value head")
    ap.add_argument("--policies", default=",".join(BUILTIN))
    ap.add_argument("--max-ticks", type=int, default=None,
                    help="end (truncate) an episode after this many ticks; counted in the 'truncated' column")
    ap.add_argument("--workload", choices=list(WORKLOADS), default=None,
                    help="heuristics only (a model brings its own env). deeprm: Poisson arrivals, slowdown reward; packing: equal-length jobs all at tick 0, makespan reward; packing_small: same, demand 15-55%%; packing_mixed: packing_small with half the jobs 1-4 ticks; online_fixed: packing_small jobs (5 ticks) arriving by Poisson, completion reward; bimodal: DeepRM jobs (80%% short, one dominant resource) all at tick 0, completion reward; bimodal_online: same jobs arriving by Poisson; bimodal_uniform(_online): duration Normal(7,3) in 1-15, demand per resource ~ mode 30 or 70 + Normal(0,10), 1-100; uniform_demand(_online): same durations, demand uniform 1-100")
    ap.add_argument("--reward", choices=list(REWARDS), default=None,
                    help="heuristics only: override the workload's reward (a model brings its own)")
    ap.add_argument("--jobs", type=int, default=None,
                    help="evaluate on this many jobs per episode; a PPO model trained on fewer job slots "
                         "picks actions by tournament (paper/tournament.py)")
    ap.add_argument("--machines", type=int, default=None,
                    help="heuristics only: number of machines (a model brings its own)")
    ap.add_argument("--dur-mean", type=float, default=None,
                    help="heuristics only; bimodal_uniform*: mean job duration (default 7)")
    ap.add_argument("--rate", type=float, default=None,
                    help="heuristics only: Poisson arrivals per tick (a model brings its own)")
    ap.add_argument("--ppo", default=None, help="also evaluate a MaskablePPO model from ppo.py (.zip). Only load files you trust: "
                         "the sb3 format can run code when opened")
    ap.add_argument("--lookahead", default=None, metavar="BASE",
                    help="also run one-step lookahead with this base policy (e.g. sjf): try each candidate "
                         "action, finish the episode with BASE, keep the best (batch workloads only; never "
                         "worse than BASE). Adds BASE+look, and ppo+look with --ppo")
    ap.add_argument("--lookahead-k", type=int, default=3,
                    help="ppo+look: also try PPO's k most probable actions (when the model has enough job slots)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="paper/out/eval.json")
    args = ap.parse_args()

    if (args.workload or args.reward or args.machines is not None or args.rate is not None or args.dur_mean is not None) and (args.checkpoint or args.ppo):
        ap.error("--workload/--reward/--machines/--rate/--dur-mean are for heuristics only: a model is evaluated on the env it was trained on")

    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    device = torch.device(args.device)
    seeds = [args.seed_start + i for i in range(args.episodes)]
    ck = None
    if args.checkpoint:
        # weights_only: plain tensors/containers only, no arbitrary code on load
        ck = torch.load(args.checkpoint, map_location=device, weights_only=True)
        missing = {"model", "d_model", "env", "args"} - set(ck)
        if missing:
            raise SystemExit(f"{args.checkpoint}: not a train.py checkpoint (missing {sorted(missing)})")
        tr = ck["args"]
        used = train_seed_range(tr["seed"], tr["bc_episodes"] + tr["iters"] * tr["episodes"])
        overlap = [s for s in seeds if s in used]
        if overlap:
            raise SystemExit(f"evaluation seeds {overlap[0]}.. were used in training ({used.start}..{used.stop - 1})")
    ppo_meta = None
    if args.ppo:
        ppo_meta = read_ppo_meta(args.ppo)
        lo, hi = ppo_meta["seeds"]
        overlap = [s for s in seeds if lo <= s < hi]
        if overlap:
            raise SystemExit(f"evaluation seeds {overlap[0]}.. were used in PPO training ({lo}..{hi - 1})")
        if ck and with_jobs(ppo_meta["env"], args.jobs) != with_jobs(ck["env"], args.jobs):
            raise SystemExit("ptr checkpoint and PPO model were trained on different envs"
                             + (" (pass --jobs if only the job count differs)" if args.jobs is None else " (not only in the job count)"))
    env_kw = with_jobs(ck["env"] if ck else ppo_meta["env"] if ppo_meta else with_rate(with_machines(with_reward(WORKLOADS[args.workload or "deeprm"], args.reward), args.machines), args.rate), args.jobs)
    if not (ck or ppo_meta):
        env_kw = with_dur_mean(env_kw, args.dur_mean)
    # a policy that keeps choosing "wait" would otherwise never end the episode;
    # every job has arrived long before this, so the cap does not change the workload
    env_kw["max_ticks"] = args.max_ticks or env_kw.get("max_ticks") or 2000  # the flag wins over the workload default
    env = SchedEnv(**env_kw)

    policies = {name: (lambda e, o, s, p, n=name: e.policy_action(n)) for name in args.policies.split(",") if name}
    if ck:
        net = PointerNet.for_env(env, **ck.get("net", {"d": ck["d_model"], "layers": 2})).to(device)
        load_weights(net, ck["model"], args.checkpoint)
        net.eval()
        policies["ptr"] = lambda e, o, s, p: act_greedy(net, o, e.action_masks(), device)
        if args.sims:
            mcts = MCTS(net, env_kw, device, sims=args.sims, gamma=tr["gamma"], reward_scale=tr["reward_scale"],
                        trunc_penalty=tr.get("trunc_penalty", 0.0), rollout=args.rollout)
            policies[f"ptr+mcts{args.sims}" + (f"+{args.rollout}" if args.rollout else "")] = (
                lambda e, o, s, p: int(np.argmax(mcts.search(s, p, fingerprint(e), noise=False))))

    if args.ppo:
        from sb3_contrib import MaskablePPO
        ppo = MaskablePPO.load(args.ppo, device=args.device)
        W = ppo_meta["env"]["max_jobs"]
        M = env.dims.n_machines
        from stable_baselines3.common.utils import obs_as_tensor

        def probs(o, m):
            t = {k: v[None] for k, v in obs_as_tensor(o, ppo.device).items()}
            with torch.no_grad():
                d = ppo.policy.get_distribution(t, action_masks=m[None])
            return d.distribution.probs[0].cpu().numpy()

        if W >= env_kw["max_jobs"]:  # fewer jobs than slots: the rest are empty
            predict = lambda o, m: int(ppo.predict(o, action_masks=m, deterministic=True)[0])  # noqa: E731
            ppo_name = "ppo"
            policies["ppo"] = ppo_act = lambda e, o, s, p: padded_action(predict, o, e.action_masks(), W, M)

            def ppo_top(e, o, k):  # the k most probable legal actions, in env action numbers
                J = env_kw["max_jobs"]
                pr = probs(window_obs(o, np.arange(J), W), window_mask(e.action_masks(), np.arange(J), W, M))
                pr = np.concatenate([pr[:J * M], pr[-1:]])
                return [int(a) for a in np.argsort(-pr)[:k] if pr[a] > 0]
        else:  # trained on W job slots: tournament over groups of W
            ppo_name = f"ppo_tour{W}"
            policies[ppo_name] = ppo_act = lambda e, o, s, p: tournament_action(probs, o, e.action_masks(), W, M)
            ppo_top = lambda e, o, k: []  # noqa: E731

    if args.lookahead:
        from lookahead import Lookahead
        look = Lookahead(env_kw, base=args.lookahead)
        policies[f"{args.lookahead}+look"] = lambda e, o, s, p: look.action(e, s, p)
        if args.ppo:
            policies[f"{ppo_name}+look"] = lambda e, o, s, p: look.action(
                e, s, p, extra=[ppo_act(e, o, s, p)] + ppo_top(e, o, args.lookahead_k))

    results = {name: [] for name in policies}
    checks = {"workload_mismatch": [], "nondeterministic": []}
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for seed in seeds:
            ref_work = reference_workload(env_kw, seed, tmp / "ref.jsonl")
            for k, (name, pol) in enumerate(policies.items()):
                m, work = run(env, seed, pol, tmp / f"{k}.jsonl")
                results[name].append({"seed": seed, **m})
                if not same_workload(ref_work, work):
                    checks["workload_mismatch"].append((seed, name))
                if k == 0:
                    # determinism: same policy, same seed, again -> identical trace bytes
                    run(env, seed, pol, tmp / "again.jsonl")
                    h = [hashlib.sha256((tmp / f).read_bytes()).hexdigest() for f in (f"{k}.jsonl", "again.jsonl")]
                    if h[0] != h[1]:
                        checks["nondeterministic"].append(seed)
            key = {"makespan": "makespan", "neg_in_system": "completion"}.get(env.reward, "slowdown")
            print(f"seed {seed} {key}: " + "  ".join(f"{n} {results[n][-1][key]:.2f}" for n in policies))

    print(f"\n{len(seeds)} seeds from {args.seed_start}; same workload for every policy: "
          f"{'yes' if not checks['workload_mismatch'] else 'NO ' + str(checks['workload_mismatch'])}; "
          f"engine deterministic: {'yes' if not checks['nondeterministic'] else 'NO ' + str(checks['nondeterministic'])}\n")
    cols = ["slowdown", "wait", "completion", "makespan", "reward", "rejected", "unplaced", "truncated", "sec"]
    print(f"{'policy':<14}" + "".join(f"{c:>18}" for c in cols))
    summary = {}
    for name, rows in results.items():
        summary[name] = {}
        line = f"{name:<14}"
        for c in cols:
            x = np.array([r[c] for r in rows], dtype=float)
            summary[name][c] = {"mean": float(np.nanmean(x)), "std": float(np.nanstd(x))}
            line += f"{np.nanmean(x):>11.2f} ±{np.nanstd(x):>5.2f}"
        print(line)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps({"seeds": seeds, "env": env_kw, "checks": checks, "summary": summary,
                       "episodes": results, "checkpoint": args.checkpoint}, indent=1)
    atomic_write(out, lambda p: Path(p).write_text(text))
    print("\nsaved", out)
    if checks["workload_mismatch"] or checks["nondeterministic"]:
        raise SystemExit("seed checks FAILED")


if __name__ == "__main__":
    main()
