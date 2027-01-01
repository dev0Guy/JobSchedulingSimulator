"""Choo et al. 2022, SGBS: simulation-guided beam search. https://doi.org/10.48550/arXiv.2207.06190

Summary: a search on top of a trained policy; it trains nothing itself. At each
step it holds `beta` unfinished schedules. The policy proposes `gamma` next
actions for each, every one is played to the end once with the policy, and the
`beta` with the shortest makespan go on. The best finished schedule wins.

From the paper: expansion, simulation and pruning; beta 5 and gamma 6 as in its
flow-shop test. Changed here: it searches over SchedEnv, restoring an unfinished
schedule by replaying its actions. It needs to replay the episode, so it is an
offline planner: fine when all jobs are known at tick 0, as here.
"""
import numpy as np
import torch

from common import Batch, masked, play


class Search:
    def __init__(self, policy, beta=5, gamma=6):
        self.policy, self.beta, self.gamma = policy, beta, gamma

    def act(self, batch: Batch) -> np.ndarray:
        """Plan every episode of the batch, then really play the best plan found."""
        y = play(batch, self.policy)
        plans = [list(a) for a in batch.actions]
        batch.reset()
        beams = [[[]] for _ in batch.envs]                    # action lists, per episode
        pool = Batch(batch.kw, np.zeros(1))
        while any(beams):
            owner = [(e, p) for e, ps in enumerate(beams) for p in ps]
            z = self.replay(pool, batch, owner)
            live = pool.live()
            s = pool.state(live)
            with torch.no_grad():
                p = masked(self.policy(s), s["mask"])
            top = p.topk(min(self.gamma, p.shape[1]), 1).indices
            kids = [(owner[i][0], owner[i][1] + [int(a)]) for n, i in enumerate(live) for a in top[n] if s["mask"][n, a]]
            z = self.replay(pool, batch, kids)
            z = play(pool, self.policy)                       # the simulation: one greedy finish each
            found: list[list] = [[] for _ in batch.envs]
            for i, (e, prefix) in enumerate(kids):
                if z[i] < y[e]:
                    y[e], plans[e] = z[i], list(pool.actions[i])
                done = sum(a < batch.J * batch.M for a in prefix) == batch.J
                if not done:
                    found[e].append((z[i], i, prefix))
            beams = [[p for _, _, p in sorted(f, key=lambda c: c[:2])[:self.beta]] for f in found]
        for i, plan in enumerate(plans):
            for a in plan:
                batch.step(i, a)
        assert (batch.end == y).all() and (batch.left == 0).all()
        return batch.end.copy()

    @staticmethod
    def replay(pool: Batch, batch: Batch, items):
        """Bring one episode of the pool to each unfinished schedule."""
        from sched_env import SchedEnv
        pool.envs += [SchedEnv(**pool.kw) for _ in range(len(items) - len(pool.envs))]
        spare, pool.envs = pool.envs[len(items):], pool.envs[:len(items)]
        pool.reset([batch.seeds[e] for e, _ in items])
        for i, (_, prefix) in enumerate(items):
            for a in prefix:
                pool.step(i, a)
        del spare
