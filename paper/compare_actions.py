"""How similar are a PPO model's decisions to a built-in rule's (default sjf)?

Plays each episode with the model. At every decision where at least one job
fits, the rule is asked what it would do in the same state (it never acts).

  same_action   same job on the same machine (or both wait)
  same_job      same job, any machine
  as_short      the model starts a job as short as the shortest one that fits
  longer        the model starts a longer job than the shortest one that fits
  hold          the model waits although a job fits

"chance" is the same_action rate of picking uniformly among the legal
placements in those states: agreement only means something above it.
Decisions with a single legal placement are counted apart ("forced").
Completion, makespan and utilization of model and rule are saved per episode,
and every decision with --decisions, to replay single episodes.

    PYTHONPATH=python:paper python paper/compare_actions.py \\
        --ppo paper/out/m2/ppo_ugamma_j100.zip --jobs 500 --episodes 50
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ptrmcts import EVAL_SEED_START, read_ppo_meta, with_jobs
from sched_env import SchedEnv
from tournament import padded_action, tournament_action

RATES = ("same_action", "same_job", "as_short", "longer", "hold", "chance")


def load_model(path: str, device: str):
    """(env config of training, probs(obs, mask))."""
    import torch
    from sb3_contrib import MaskablePPO
    from stable_baselines3.common.utils import obs_as_tensor

    torch.set_num_threads(1)
    meta, model = read_ppo_meta(path), MaskablePPO.load(path, device=device)

    def probs(o, m):
        t = {k: v[None] for k, v in obs_as_tensor(o, model.device).items()}
        with torch.no_grad():
            d = model.policy.get_distribution(t, action_masks=m[None])
        return d.distribution.probs[0].cpu().numpy()

    return meta["env"], probs


def model_policy(probs, W: int, M: int):
    """act(env, obs): greedy, by tournament when the env has more than W jobs (as evaluate.py)."""
    def act(env, obs):
        mask = env.action_masks()
        if (len(mask) - 1) // M <= W:
            return padded_action(lambda o, m: int(np.argmax(np.where(m, probs(o, m), -1.0))), obs, mask, W, M)
        return tournament_action(probs, obs, mask, W, M)
    return act


def play(env: SchedEnv, seed: int, act, rule: str | None = None) -> tuple[dict, list[dict]]:
    """One episode with act(env, obs) -> action; compares with `rule` before every step."""
    obs, _ = env.reset(seed=seed)
    M, wait, cap = env.dims.n_machines, int(env.action_space.n) - 1, env.capacity()
    total = work = 0.0
    rows, done, info = [], False, {}
    while not done:
        a = int(act(env, obs))
        mask = env.action_masks()
        n_legal = int(mask[:-1].sum())
        s = env.raw() if n_legal else None
        if n_legal and rule:
            b, dur = env.policy_action(rule), s["duration"]
            legal = np.flatnonzero(mask[:-1])
            shortest = int(dur[legal // M].min())
            rows.append({"t": int(s["now"]), "a": a, "rule": b, "legal": n_legal, "queue": int(s["valid"].sum()),
                         "same_action": a == b,
                         "same_job": a == b or (a != wait and b != wait and a // M == b // M),
                         "as_short": a != wait and int(dur[a // M]) == shortest,
                         "longer": a != wait and int(dur[a // M]) > shortest, "hold": a == wait,
                         "chance": 1 / n_legal if b != wait else 0.0,
                         "dur": None if a == wait else int(dur[a // M]), "rule_dur": None if b == wait else int(dur[b // M])})
        if a != wait:
            j = s["jobs"][a // M]  # (n_res, n_ticks) demand
            work += float((j.sum(1) / cap[a % M]).mean())
        obs, r, term, trunc, info = env.step(a)
        total += r
        done = term or trunc
    mk = info["stats"]["makespan"]
    return {"seed": seed, "completion": -total / env.dims.max_jobs, "makespan": int(mk), "truncated": bool(trunc and not term),
            "utilization": work / (M * mk) if mk else 0.0}, rows


def summarize(rows: list[dict]) -> dict:
    free = [r for r in rows if r["legal"] > 1]
    out = {"decisions": len(rows), "forced": len(rows) - len(free)}
    return out | {k: float(np.mean([r[k] for r in free])) if free else None for k in RATES}


_model = None


def _run(job):
    global _model
    path, device, jobs, seed, rule = job
    if _model is None:
        _model = load_model(path, device)
    env_kw, probs = _model
    W = env_kw["max_jobs"]
    env = SchedEnv(**with_jobs(env_kw, jobs))
    if env.reward != "neg_in_system":
        raise SystemExit("the model's env must use the completion reward (neg_in_system)")
    m, rows = play(env, seed, model_policy(probs, W, env.dims.n_machines), rule)
    b, _ = play(env, seed, lambda e, o: e.policy_action(rule))
    return {"seed": seed, "model": m, "rule": b, **summarize(rows)}, rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ppo", required=True, help="MaskablePPO model from ppo.py (.zip). Only load files you trust")
    ap.add_argument("--rule", default="sjf")
    ap.add_argument("--jobs", type=int, default=None, help="jobs per episode (default: as trained)")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--seed-start", type=int, default=EVAL_SEED_START)
    ap.add_argument("--seeds", default=None, help="comma-separated seeds instead of --episodes")
    ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--decisions", action="store_true", help="also save every decision")
    ap.add_argument("--out", default="paper/out/compare_actions.json")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else [args.seed_start + i for i in range(args.episodes)]
    jobs = [(args.ppo, args.device, args.jobs, s, args.rule) for s in seeds]
    if args.procs > 1:
        with ProcessPoolExecutor(args.procs) as ex:
            res = list(ex.map(_run, jobs))
    else:
        res = [_run(j) for j in jobs]
    eps, rows = [r[0] for r in res], [r[1] for r in res]
    allrows = summarize([x for r in rows for x in r])
    gap = np.array([e["model"]["completion"] - e["rule"]["completion"] for e in eps])
    print(f"{len(eps)} episodes, {allrows['decisions']} decisions with a job that fits, {allrows['forced']} forced")
    for k in RATES:
        print(f"  {k:12} {100 * (allrows[k] or 0):5.1f}%")
    for k in ("completion", "makespan", "utilization"):
        print(f"  {k:12} model {np.mean([e['model'][k] for e in eps]):.3f}   {args.rule} {np.mean([e['rule'][k] for e in eps]):.3f}")
    print(f"  model better than {args.rule} in {(gap < 0).sum()} of {len(eps)} episodes")
    if args.decisions:
        for e, r in zip(eps, rows):
            e["rows"] = r
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"ppo": args.ppo, "rule": args.rule, "jobs": args.jobs, "summary": allrows, "episodes": eps}))
    print("saved", out)


if __name__ == "__main__":
    main()
