"""Sheng et al. 2025, CVD-RL. https://doi.org/10.48550/arXiv.2503.00537

Summary: three ideas make value learning work with many machines.
 1. The value of the cluster is the sum of one value per machine, and all
    machines share the same small network.
 2. Look-ahead: an action is scored on the machines as they will look after it.
    Only one machine changes, so Q = sum of V(machine after the action).
 3. Top-k filter: a simple rule shortlists k actions, and only those are scored.

From the paper: the three ideas, trained as Q-learning with a target network.
Changed here: jobs with known lengths instead of virtual machines, so the
network also chooses the job, and each machine's network sees the work that is
left. The rule for the shortlist is mine: biggest job first (length x demand),
then the fuller machine.
"""
import copy
import random

import numpy as np
import torch
import torch.nn as nn

from common import Batch, Policy, play


class Net(Policy):
    k = 5

    def __init__(self, M, J, R, T, d=128):
        super().__init__()
        self.M, self.J = M, J
        self.value = nn.Sequential(nn.Linear(R * T + R + 2, d), nn.ReLU(), nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 1))

    def shortlist(self, s):
        area = s["dur"] * s["jobs"][..., 0].sum(2)
        rule = area[:, :, None] + 0.001 * s["used"][..., 0].sum(2)[:, None]
        rule = torch.cat([rule.flatten(1), torch.full((len(rule), 1), 1e3)], 1)   # wait is always on the list
        top = rule.masked_fill(~s["mask"], -1e9).topk(min(self.k + 1, rule.shape[1]), 1).indices
        return torch.zeros_like(s["mask"]).scatter(1, top, True) & s["mask"]

    def q(self, s, b, a):
        """Ticks still to go after action a[i] in state b[i] (negative), as a sum over machines."""
        wait = a == self.J * self.M
        j, m = (a // self.M).clamp(max=self.J - 1), a % self.M
        put = (~wait).float()
        used = s["used"][b].clone()                                           # [n, M, R, T]
        used[torch.arange(len(a)), m] += s["jobs"][b, j] * put[:, None, None]
        used = torch.where(wait[:, None, None, None], nn.functional.pad(used[..., 1:], (0, 1)), used)
        valid = s["valid"][b].clone()
        valid[torch.arange(len(a)), j] -= put
        work = (s["jobs"][b][..., 0] * (s["dur"][b] * valid)[..., None]).sum(1) / self.M
        left = torch.cat([work, valid.sum(1, keepdim=True) / self.J, (s["dur"][b] * valid).amax(1, keepdim=True)], 1)
        x = torch.cat([used.flatten(2), left[:, None].expand(-1, self.M, -1)], 2)
        return self.value(x)[..., 0].sum(1)

    def forward(self, s):
        b, a = self.shortlist(s).nonzero(as_tuple=True)
        return torch.full(s["mask"].shape, -1e8).index_put((b, a), self.q(s, b, a))

    def fit(self, kw, iters, seed, log=print):
        target = copy.deepcopy(self)
        opt = torch.optim.Adam(self.parameters(), self.lr)
        batch = Batch(kw, np.zeros(self.sets * self.copies))
        memory: list = []
        for it in range(iters):
            batch.reset(seed * 10**6 + it * len(batch.envs) + np.arange(len(batch.envs)))
            eps, keep, clock = max(0.05, 0.5 * (1 - 2 * it / iters)), [], []

            def explore(s):
                clock.append(torch.as_tensor(batch.now[batch.live()], dtype=torch.float32))
                r = torch.rand(len(s["mask"]), 1) < eps
                return torch.where(r, torch.rand(s["mask"].shape).masked_fill(~self.shortlist(s), -1e8), self(s))

            y = play(batch, explore, keep=keep)
            where = torch.full((len(batch.envs),), -1)
            for t, (s, a, ep) in enumerate(keep):                             # link each state to the next one
                nxt = torch.full_like(ep, -1)
                if t + 1 < len(keep):
                    where[:] = -1
                    where[keep[t + 1][2]] = torch.arange(len(keep[t + 1][2]))
                    nxt = where[ep]
                end = torch.as_tensor(y[ep.numpy()], dtype=torch.float32)
                later = torch.where(nxt >= 0, clock[t + 1][nxt.clamp(min=0)] if t + 1 < len(keep) else end, end)
                memory.append((s, a, (clock[t] - later) / 10, nxt, keep[t + 1][0] if t + 1 < len(keep) else s))
            memory = memory[-1500:]
            for _ in range(24):
                s, a, r, nxt, s2 = random.choice(memory)
                with torch.no_grad():
                    go = nxt >= 0
                    best = self(s2).argmax(1)                                 # double Q-learning
                    v = target.q(s2, torch.arange(len(best)), best)
                    goal = r + torch.where(go, v[nxt.clamp(min=0)], torch.zeros(len(r)))
                loss = nn.functional.smooth_l1_loss(self.q(s, torch.arange(len(a)), a), goal)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.parameters(), 1.0)
                opt.step()
                with torch.no_grad():
                    for p, q in zip(target.parameters(), self.parameters()):
                        p.lerp_(q, 0.01)
            if it % max(1, iters // 5) == 0:
                log(f"  iteration {it}: makespan {y.mean():.2f} with {eps:.0%} random actions")
