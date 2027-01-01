"""Gergely 2024, several agents. https://doi.org/10.5220/0012434700003636

Summary: every agent owns one or more machines and has its own network. It
sees its machines and the waiting jobs, and picks one of its own placements or
passes. All agents share one goal. Trained with PPO, each agent on its own.

From the paper: agents with own machines, short action list (N*J + 1), PPO.
Changed here: makespan instead of slowdown. The simulator takes one action at a
time, so agents act in turn; when all have passed, the clock moves one tick.
"""
import numpy as np
import torch
import torch.nn as nn

from common import Batch, Policy, masked


class Agent(nn.Module):
    def __init__(self, N, J, R, T, hidden=128):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(N * R * T + J * (R + 2), hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh())
        self.pi, self.v = nn.Linear(hidden, N * J + 1), nn.Linear(hidden, 1)

    def forward(self, x):
        h = self.body(x)
        return self.pi(h), self.v(h)[:, 0]


class Net(Policy):
    lr = 1e-3
    clip, epochs = 0.2, 4

    def __init__(self, M, J, R, T, agents=None):
        super().__init__()
        self.K = agents or M
        assert M % self.K == 0, "every agent needs the same number of machines"
        self.N, self.M, self.J = M // self.K, M, J
        self.agents = nn.ModuleList(Agent(self.N, J, R, T) for _ in range(self.K))

    def view(self, s, k):
        """What agent k sees, and its legal actions: its placements, then pass."""
        own = slice(k * self.N, (k + 1) * self.N)
        x = torch.cat([s["used"][:, own].flatten(1), s["jobs"][..., 0].flatten(1), s["dur"], s["valid"]], 1)
        place = s["mask"][:, :-1].view(-1, self.J, self.M)[:, :, own].flatten(1)
        # if nothing runs, the last agent must place a job: passing would stop the schedule
        may_pass = s["mask"][:, -1:] | (k < self.K - 1) | ~place.any(1, keepdim=True)
        return x, torch.cat([place, may_pass], 1)

    @torch.no_grad()
    def rollout(self, b: Batch, sample=False, keep=None):
        turn = np.zeros(len(b.envs), int)
        for _ in range(60 * b.J):
            live = b.live()
            if len(live) == 0:
                return b.end.copy()
            for k in range(self.K):
                idx = live[turn[live] == k]
                if len(idx) == 0:
                    continue
                x, ok = self.view(b.state(idx), k)
                z, v = self.agents[k](x)
                p = torch.distributions.Categorical(logits=masked(z, ok))
                a = p.sample() if sample else p.logits.argmax(1)
                if keep is not None:
                    keep[k].append((x, ok, a, p.log_prob(a), v, torch.as_tensor(b.now[idx]), torch.as_tensor(idx)))
                for i, c in zip(idx, a.tolist()):
                    if c < self.N * self.J:
                        b.step(i, c // self.N * self.M + k * self.N + c % self.N)
                    elif k == self.K - 1:
                        b.step(i, self.J * self.M)
                        turn[i] = 0
                    else:
                        turn[i] = k + 1
        raise RuntimeError("the agents wait for ever")

    def act(self, batch):
        return self.rollout(batch)

    def fit(self, kw, iters, seed, log=print):
        opt = [torch.optim.Adam(a.parameters(), self.lr) for a in self.agents]
        b = Batch(kw, np.zeros(self.sets * self.copies))
        for it in range(iters):
            b.reset(np.repeat(seed * 10**6 + it * self.sets + np.arange(self.sets), self.copies))
            keep = [[] for _ in self.agents]
            y = self.rollout(b, True, keep)
            for agent, o, kept in zip(self.agents, opt, keep):
                x, ok, a, old, v, now, ep = (torch.cat(c) for c in zip(*kept))
                ret = -(torch.as_tensor(y)[ep] - now).float() / 10      # ticks still to go
                adv = ret - v
                adv = (adv - adv.mean()) / (adv.std() + 1e-6)
                for _ in range(self.epochs):
                    for i in torch.randperm(len(a)).split(512):
                        z, val = agent(x[i])
                        p = torch.distributions.Categorical(logits=masked(z, ok[i]))
                        r = (p.log_prob(a[i]) - old[i]).exp()
                        loss = (-torch.min(r * adv[i], r.clamp(1 - self.clip, 1 + self.clip) * adv[i]).mean()
                                + 0.5 * (val - ret[i]).pow(2).mean() - self.entropy * (1 - it / iters) * p.entropy().mean())
                        o.zero_grad()
                        loss.backward()
                        nn.utils.clip_grad_norm_(agent.parameters(), 0.5)
                        o.step()
            if it % max(1, iters // 5) == 0:
                log(f"  iteration {it}: sampled makespan {y.mean():.2f}")
