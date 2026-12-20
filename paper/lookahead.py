"""One-step lookahead with a base policy (the "rollout algorithm", evaluation only).

At each decision, every candidate action is tried on a copy of the episode:
the action is taken, then the base policy (e.g. sjf) plays to the end. The
candidate whose finished episode has the highest total reward wins.

    candidates = {base's own action} ∪ {other heuristics' actions} ∪ {extra, e.g. PPO's}

Because the base policy's own action is always a candidate and the engine is
deterministic, the result is never worse than the base policy alone (the
classic cost-improvement property of rollout, Bertsekas): at every step the
chosen action leads to an episode at least as good as following the base
from there.

The copy is made by replaying the episode's seed and actions so far
(ptrmcts.Replayer). Replaying the seed also replays future arrivals, so the
lookahead would see jobs that have not arrived yet: it is only allowed for
batch workloads, where every job is known at tick 0.
"""

from __future__ import annotations

from ptrmcts import Replayer

CANDIDATE_POLICIES = ("sjf", "area_first", "fifo", "best_fit", "tetris")


def check_batch(env_kw: dict) -> None:
    if not env_kw["jobs"].startswith("batch:"):
        raise SystemExit("lookahead replays the seed, so with arrivals over time it would see future jobs: "
                         "only batch workloads (all jobs at tick 0) are allowed")


class Lookahead:
    def __init__(self, env_kw: dict, base: str = "sjf", policies=CANDIDATE_POLICIES):
        check_batch(env_kw)
        self.rp = Replayer(env_kw)
        self.base = base
        self.policies = [base] + [p for p in policies if p != base]
        self.rollouts = 0  # rollouts played, for reporting

    def value(self, seed: int, prefix: list[int], a: int) -> float:
        """Total reward from now to the end: take `a`, then the base policy."""
        self.rp.restore(seed, prefix)
        g, done, _ = self.rp.step(a)
        env = self.rp.env
        while not done:
            r, done, _ = self.rp.step(env.policy_action(self.base))
            g += r
        self.rollouts += 1
        return g

    def action(self, env, seed: int, prefix: list[int], extra=()) -> int:
        """Best candidate for the current state of `env` (not moved)."""
        mask = env.action_masks()
        cand: list[int] = []
        for a in [env.policy_action(p) for p in self.policies] + [int(a) for a in extra]:
            if mask[a] and a not in cand:
                cand.append(a)
        if len(cand) == 1:
            return cand[0]
        vals = [self.value(seed, prefix, a) for a in cand]
        return cand[max(range(len(cand)), key=lambda i: (vals[i], -i))]  # ties: earlier candidate (base first)
