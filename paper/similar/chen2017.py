"""Chen et al. 2017, DeepRM with a CNN and several machines. https://doi.org/10.48550/arXiv.1711.07440

Summary: the machines and the waiting jobs are drawn as one picture (time x
resource). One small CNN (16 filters of 2x2) reads it, and a softmax picks
job x machine or wait. Trained with policy gradients, like DeepRM.

From the paper: picture input, 16 2x2 filters, ReLU, softmax, action list.
Changed here: makespan instead of slowdown, all jobs visible (paper: a queue).
"""
import torch.nn as nn

from common import Policy, image


class Net(Policy):
    def __init__(self, M, J, R, T):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(1, 16, 2), nn.ReLU(), nn.Flatten(),
                                 nn.Linear(16 * (R * (M + J) - 1) * (T - 1), J * M + 1))

    def forward(self, s):
        return self.net(image(s))
