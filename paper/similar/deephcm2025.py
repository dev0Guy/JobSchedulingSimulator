"""Yao et al. 2025, DeepHCM. https://doi.org/10.1186/s40537-025-01325-0

Summary: the same kind of picture plus a small strip of extra information, one
conv layer with 64 maps, a dense layer of 64, and a softmax over job x machine
or wait. Its training baseline mixes two averages: over episodes of the same
job set (weight 0.9) and over other job sets (0.1).

From the paper: layer sizes, extra strip, mixed baseline.
Changed here: makespan only; kernel 3 and stride 2 (my choice, the summary I
read gives no kernel size). NOT included: machines that slow down when busy,
because the simulator has fixed job lengths.
"""
import torch
import torch.nn as nn

from common import Policy, image


class Net(Policy):
    beta = 0.9

    def __init__(self, M, J, R, T):
        super().__init__()
        self.average = None
        self.conv = nn.Sequential(nn.Conv2d(1, 64, 3, stride=2, padding=1), nn.ReLU(), nn.Flatten())
        self.head = nn.Sequential(nn.Linear(64 * ((R * (M + J) + 3 + 1) // 2) * ((T + 1) // 2), 64), nn.ReLU(),
                                  nn.Linear(64, J * M + 1))

    def forward(self, s):
        T = s["used"].shape[-1]
        extra = torch.stack([s["valid"].mean(1), s["dur"].mean(1), s["used"].mean((1, 2, 3))], 1)
        return self.head(self.conv(torch.cat([image(s), extra[:, None, :, None].expand(-1, 1, -1, T)], 2)))

    def baseline(self, y):
        self.average = y.mean() if self.average is None else 0.9 * self.average + 0.1 * y.mean()
        return self.beta * y.mean(1, keepdims=True) + (1 - self.beta) * self.average
