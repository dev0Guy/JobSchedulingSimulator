"""Corsini et al. 2024, SLIM: self-labeling. https://doi.org/10.48550/arXiv.2401.11849

Summary: for each job set, the network samples many schedules. The shortest one
becomes the lesson, and the network is trained to repeat its decisions
(cross-entropy). No reward signal, no value network, no optimal solutions.

From the paper: the training method.
Changed here: the paper solves job-shop problems with a graph network; this is
a small attention network that scores every (job, machine) pair. Equally short
schedules are kept out of the lesson after the first one.
"""
import numpy as np
import torch
import torch.nn as nn

from common import Batch, Policy, features, masked, merge, play


class Net(Policy):
    sets, copies = 4, 32         # copies = schedules sampled per job set (beta in the paper)
    samples = 0                  # > 0: also sample this many schedules when used, and keep the best

    def __init__(self, M, J, R, T, d=64):
        super().__init__()
        self.M = M
        self.job, self.machine = nn.Linear(R + 2, d), nn.Sequential(nn.Linear(R * T, d), nn.ReLU(), nn.Linear(d, d))
        self.mix = nn.TransformerEncoderLayer(d, 4, 2 * d, dropout=0.0, batch_first=True)
        self.score = nn.Sequential(nn.Linear(4 * d + R, d), nn.ReLU(), nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 1))
        self.wait = nn.Sequential(nn.Linear(2 * d, d), nn.ReLU(), nn.Linear(d, 1))

    def forward(self, s):
        fj, fm = features(s)
        j = self.mix(self.job(fj), src_key_padding_mask=s["valid"] < 0.5)
        m, w = self.machine(fm), s["valid"][..., None]
        ctx = torch.cat([(j * w).sum(1) / w.sum(1).clamp(min=1), m.mean(1)], 1)
        B, J, M = len(j), j.shape[1], self.M
        full = s["used"][..., 0][:, None] + s["jobs"][..., 0][:, :, None]          # use now if the job starts here
        x = torch.cat([j[:, :, None].expand(-1, -1, M, -1), m[:, None].expand(-1, J, -1, -1),
                       ctx[:, None, None].expand(-1, J, M, -1), full], 3)
        return torch.cat([self.score(x).flatten(1), self.wait(ctx)], 1)

    def act(self, batch):
        best = play(batch, self)
        for _ in range(self.samples):
            batch.reset()
            best = np.minimum(best, play(batch, self, sample=True))
        return best

    def fit(self, kw, iters, seed, log=print):
        opt = torch.optim.Adam(self.parameters(), self.lr)
        b = Batch(kw, np.zeros(self.sets * self.copies))
        for it in range(iters):
            b.reset(np.repeat(seed * 10**6 + it * self.sets + np.arange(self.sets), self.copies))
            keep: list = []
            y = play(b, self, sample=True, keep=keep).reshape(self.sets, self.copies)
            best = torch.as_tensor(y.argmin(1) + np.arange(self.sets) * self.copies)
            s, a, ep = merge(keep)
            i = torch.isin(ep, best)
            s, a = {k: v[i] for k, v in s.items()}, a[i]
            loss = nn.functional.cross_entropy(masked(self(s), s["mask"]), a)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 1.0)
            opt.step()
            if it % max(1, iters // 5) == 0:
                log(f"  iteration {it}: sampled makespan {y.mean():.2f}, best of {self.copies} {y.min(1).mean():.2f}")
