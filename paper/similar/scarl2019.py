"""Cheong et al. 2019, SCARL. https://doi.org/10.1109/access.2019.2948150

Summary: attention compares every waiting job with every machine, so the network
works for any number of jobs and machines. The decision has two parts: first
pick the job, then the machine for it.

From the paper: attention between jobs and machines, job first and machine second.
Changed here: makespan instead of slowdown, a wait option, and layer sizes of my
choice. I read only a summary of this paper, so details can differ.
"""
import torch
import torch.nn as nn

from common import Policy, features


class Net(Policy):
    def __init__(self, M, J, R, T, d=64):
        super().__init__()
        self.M = M
        self.job, self.machine = nn.Linear(R + 2, d), nn.Linear(R * T, d)
        self.among = nn.MultiheadAttention(d, 4, batch_first=True)        # jobs look at jobs
        self.across = nn.MultiheadAttention(d, 4, batch_first=True)       # jobs look at machines
        self.pick = nn.Sequential(nn.Linear(3 * d, d), nn.ReLU(), nn.Linear(d, 1))
        self.wait = nn.Sequential(nn.Linear(2 * d, d), nn.ReLU(), nn.Linear(d, 1))
        self.place = nn.Sequential(nn.Linear(2 * d, d), nn.ReLU(), nn.Linear(d, 1))

    def forward(self, s):
        fj, fm = features(s)
        j, m = self.job(fj), self.machine(fm)
        j = j + self.among(j, j, j, key_padding_mask=s["valid"] < 0.5, need_weights=False)[0]
        j = j + self.across(j, m, m, need_weights=False)[0]
        w = s["valid"][..., None]
        ctx = torch.cat([(j * w).sum(1) / w.sum(1).clamp(min=1), m.mean(1)], 1)
        B, J, d = j.shape
        ok = s["mask"][:, :-1].view(B, J, self.M)
        job = self.pick(torch.cat([j, ctx[:, None].expand(-1, J, -1)], 2))[..., 0].masked_fill(~ok.any(2), -1e9)
        first = torch.cat([job, self.wait(ctx).masked_fill(~s["mask"][:, -1:], -1e9)], 1).log_softmax(1)
        pair = self.place(torch.cat([j[:, :, None].expand(-1, -1, self.M, -1), m[:, None].expand(-1, J, -1, -1)], 3))[..., 0]
        second = pair.masked_fill(~ok, -1e9).log_softmax(2)               # machine, given the job
        return torch.cat([(first[:, :-1, None] + second).flatten(1), first[:, -1:]], 1)
