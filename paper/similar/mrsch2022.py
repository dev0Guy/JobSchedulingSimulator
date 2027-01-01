"""Li et al. 2022, MRSch. https://doi.org/10.48550/arXiv.2403.16298

Summary: no pictures. The state is a plain list: each waiting job as numbers,
and each unit of a resource as (free now?, ticks until free). The network
predicts how busy each resource will be some steps later for every action
(direct future prediction). The action is chosen by goal x prediction, and the
goal gives more weight to the resource that is wanted most right now.

From the paper: list state, MLP state module, separate measurement and goal
modules (128), future prediction, goal from resource demand.
Changed here: smaller state module, a machine is chosen too, and a unit is a
tenth of a machine's resource. Near and far predictions count equally: with a
fixed set of jobs, caring only about later use would reward delaying work. NOT included: reservations and backfilling.
"""
import random

import numpy as np
import torch
import torch.nn as nn

from common import Batch, Policy, play


class Net(Policy):
    OFFSETS = (0, 1, 2, 4, 8)                            # ticks ahead, all equally important
    UNITS = 10

    def __init__(self, M, J, R, T, width=(256, 128)):
        super().__init__()
        self.R, self.A, self.T = R, J * M + 1, T
        n = J * (R + 2) + 2 * self.UNITS * M * R
        small = lambda: nn.Sequential(nn.Linear(R, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU())
        self.state = nn.Sequential(nn.Linear(n, width[0]), nn.ReLU(), nn.Linear(width[0], width[1]), nn.ReLU())
        self.measure, self.aim = small(), small()
        O = R * len(self.OFFSETS)
        self.mean, self.gain = nn.Linear(width[1] + 256, O), nn.Linear(width[1] + 256, O * self.A)

    def predict(self, s):
        """-> future change in use of each resource, [B, actions, R, offsets]."""
        level = (torch.arange(self.UNITS) + 0.5) / self.UNITS
        until = (s["used"][..., None] > level).sum(3) / self.T             # ticks until each unit is free
        x = torch.cat([s["jobs"][..., 0].flatten(1), s["dur"], s["valid"], until.flatten(1), (until == 0).flatten(1)], 1)
        h = torch.cat([self.state(x), self.measure(self.now(s)), self.aim(self.goal(s))], 1)
        gain = self.gain(h).view(len(x), self.A, self.R, -1)
        return self.mean(h).view(len(x), 1, self.R, -1) + gain - gain.mean(1, keepdim=True)

    @staticmethod
    def now(s):
        return s["used"][..., 0].mean(1)                                  # use of each resource [B, R]

    @staticmethod
    def goal(s):
        want = (s["jobs"][..., 0] * s["dur"][..., None]).sum(1)
        return want / want.sum(1, keepdim=True).clamp(min=1e-6)

    def forward(self, s):
        return (self.predict(s).mean(3) * self.goal(s)[:, None]).sum(2)

    def fit(self, kw, iters, seed, log=print):
        opt = torch.optim.Adam(self.parameters(), self.lr)
        b = Batch(kw, np.zeros(self.sets * self.copies))
        memory: list = []
        off = torch.tensor(self.OFFSETS)
        for it in range(iters):
            b.reset(seed * 10**6 + it * len(b.envs) + np.arange(len(b.envs)))
            eps, keep, clock = max(0.05, 1 - 2 * it / iters), [], []

            def explore(s):
                clock.append(torch.as_tensor(b.now[b.live()]).long())
                r = torch.rand(len(s["mask"]), 1) < eps
                return torch.where(r, torch.rand(s["mask"].shape), self(s))

            y = play(b, explore, keep=keep)
            s, a, ep = (torch.cat(x) if not isinstance(x[0], dict) else {k: torch.cat([d[k] for d in x]) for k in x[0]}
                        for x in zip(*keep))
            t, M = torch.cat(clock), b.M
            put = a < b.J * M
            curve = torch.zeros(len(b.envs), self.R, int(y.max()) + max(self.OFFSETS) + self.T + 1)
            tick = torch.arange(curve.shape[2])                           # real use of each resource at every tick
            for e, job, start, x in zip(ep[put], a[put] // M, t[put], put.nonzero()[:, 0]):
                runs = (tick >= start) & (tick < start + round(float(s["dur"][x, job]) * self.T))
                curve[e] += s["jobs"][x, job, :, 0][:, None] * runs / M
            target = curve[ep[:, None], :, t[:, None] + off].transpose(1, 2) - self.now(s)[..., None]
            memory.append((s, a, target))
            memory = memory[-20:]
            for _ in range(8):
                s, a, target = random.choice(memory)
                i = torch.randint(len(a), (256,))
                loss = (self.predict({k: v[i] for k, v in s.items()})[torch.arange(256), a[i]] - target[i]).pow(2).mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.parameters(), 1.0)
                opt.step()
            if it % max(1, iters // 5) == 0:
                log(f"  iteration {it}: makespan {y.mean():.2f} with {eps:.0%} random actions")


