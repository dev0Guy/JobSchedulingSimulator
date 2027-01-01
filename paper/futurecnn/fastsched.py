"""A fast batched copy of the scheduler for training: all jobs wait at tick 0.

Same rules as the simulator (percent units, job * M + machine, last = wait). The
workloads come from the simulator, and the tests replay schedules in it.
When no waiting job fits anywhere, the clock moves on by itself.
"""
from __future__ import annotations

import copy
import ctypes
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from sched_env import SchedEnv

TEST_SEEDS = 10**12
VAL_SEEDS = 5 * 10**11


def env_kw(jobs=200, machines=2, res=3, heavy=True, ticks=20) -> dict:
    spec = f"deeprm:n={machines}" + (",main=50-100,other=10-20" if heavy else "")
    return dict(machines=spec, jobs=f"batch:n={jobs}", n_res=res, n_ticks=ticks, max_jobs=jobs,
                reward="makespan", max_ticks=100 * jobs)


_ENVS: dict = {}


def workloads(kw: dict, seeds) -> tuple[torch.Tensor, torch.Tensor]:
    """Job lengths [n, J] and demands [n, J, R] in percent, from the simulator."""
    env = _ENVS.setdefault(repr(sorted(kw.items())), None) or SchedEnv(**kw)
    _ENVS[repr(sorted(kw.items()))] = env
    L, U = [], []
    for s in seeds:
        env.reset(seed=int(s))
        raw = env.raw()
        L.append(raw["duration"].astype(np.int64))
        U.append(raw["jobs"][:, :, 0].astype(np.int64))
    return torch.tensor(np.stack(L)), torch.tensor(np.stack(U))


def tile(U, L, T):
    """A job as a picture over time: [..., R, T]."""
    return U[..., None] * (torch.arange(T) < L[..., None])[..., None, :]


class Env:
    def __init__(self, L, U, M: int, T: int):
        self.L, self.U, self.M, self.T = L, U, M, T
        self.B, self.J, self.R = U.shape
        self.use = torch.zeros(self.B, M, self.R, T, dtype=torch.long)
        self.placed = torch.zeros(self.B, self.J, dtype=torch.bool)
        self.now = torch.zeros(self.B, dtype=torch.long)
        self.end = torch.zeros(self.B, dtype=torch.long)

    def pick(self, i):
        e = copy.copy(self)
        e.B = len(i)
        for k in ("L", "U", "use", "placed", "now", "end"):
            setattr(e, k, getattr(self, k)[i].clone())
        return e

    def repeat(self, n):
        return self.pick(torch.zeros(n, dtype=torch.long))

    def fits(self):                                   # running jobs only shrink, so tick 0 decides
        return ((self.use[:, None, :, :, 0] + self.U[:, :, None]) <= 100).all(-1) & ~self.placed[:, :, None]

    def legal(self):
        """Mask of valid actions [B, J*M+1]. Waiting needs a busy machine."""
        busy = self.use.flatten(1).any(1, keepdim=True)
        return torch.cat([self.fits().flatten(1), busy], 1) & ~self.placed.all(1, keepdim=True)

    def tick(self, w):
        self.use[w] = F.pad(self.use[w][..., 1:], (0, 1))
        self.now[w] += 1

    def skip(self):
        while (w := ~self.fits().flatten(1).any(1) & ~self.placed.all(1)).any():
            self.tick(w)

    def step(self, a):
        live = ~self.placed.all(1)
        wait = live & (a == self.J * self.M)
        if wait.any():
            self.tick(wait)
        i = (live & ~wait).nonzero()[:, 0]
        j, m = a[i] // self.M, a[i] % self.M
        self.use[i, m] += tile(self.U[i, j], self.L[i, j], self.T)
        self.placed[i, j] = True
        self.end[i] = torch.maximum(self.end[i], self.now[i] + self.L[i, j])
        self.skip()


def _library():
    src = Path(__file__).with_name("finish.c")
    out = Path(__file__).resolve().parents[1] / "out" / f"finish-{sys.platform}-{os.uname().machine}.so"
    if not out.exists() or out.stat().st_mtime < src.stat().st_mtime:
        out.parent.mkdir(exist_ok=True)
        cc = [os.environ["CC"]] if os.environ.get("CC") else ["cc"] if shutil.which("cc") else ["zig", "cc"]
        tmp = out.with_suffix(f".{os.getpid()}")
        subprocess.run([*cc, "-O3", "-shared", "-fPIC", "-o", str(tmp), str(src)], check=True)
        tmp.replace(out)
    return ctypes.CDLL(str(out))


_C = None


def priority(L, U):
    """Longest job first; equal lengths: the bigger job first."""
    return L * 1000.0 + U.sum(-1)


def finish(e: Env, pri) -> torch.Tensor:
    """Makespan of every schedule when the simple rule finishes it."""
    global _C
    _C = _C or _library()
    out = torch.zeros(e.B, dtype=torch.long)
    x = [t.contiguous() for t in (e.L, e.U, e.use, e.placed, e.now, e.end, pri.expand(e.B, -1).double(), out)]
    _C.finish(e.B, e.J, e.R, e.M, e.T, *[ctypes.c_void_p(t.data_ptr()) for t in x])
    return x[-1].float()
