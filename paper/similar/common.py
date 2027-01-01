"""Shared by the eight methods: playing many SchedEnv episodes at once, and REINFORCE.

Every method uses the same problem, so the numbers can be compared:
all jobs are there at tick 0, every waiting job is visible, and the goal is a
short makespan. Action = job * M + machine; the last action is wait.
"""
from __future__ import annotations

import ctypes as C

import numpy as np
import torch
import torch.nn as nn

from sched_env import SchedEnv, _lib

TEST_SEEDS = 10**12        # the same block as the other experiments
VAL_SEEDS = 5 * 10**11


def env_kw(jobs=20, machines=2, res=2, heavy=False, ticks=20) -> dict:
    spec = f"deeprm:n={machines}" + (",main=50-100,other=10-20" if heavy else "")
    return dict(machines=spec, jobs=f"batch:n={jobs}", n_res=res, n_ticks=ticks, max_jobs=jobs,
                reward="makespan", max_ticks=100 * jobs)


class Batch:
    """Several episodes played side by side. An episode is over once every job
    has been placed: the makespan is known then. `seeds` may repeat."""

    def __init__(self, kw: dict, seeds):
        self.kw, self.seeds = kw, [int(s) for s in seeds]
        self.envs = [SchedEnv(**kw) for _ in self.seeds]
        self.M, self.J = self.envs[0].dims.n_machines, self.envs[0].dims.max_jobs
        self.res = _lib.SimStep()
        self.reset()

    def reset(self, seeds=None):
        if seeds is not None:
            self.seeds = [int(s) for s in seeds]
        n = len(self.envs)
        self.end, self.now = np.zeros(n), np.zeros(n)
        self.left = np.full(n, self.J)
        self.actions: list[list[int]] = [[] for _ in range(n)]
        for e, s in zip(self.envs, self.seeds):
            e.reset(seed=s)
        self.dur = np.stack([e.raw()["duration"] for e in self.envs]).astype(np.float32)

    def live(self) -> np.ndarray:
        return np.flatnonzero(self.left > 0)

    def step(self, i: int, a: int):
        """One action in episode i (no observation is built, so it is fast)."""
        e = self.envs[i]
        if a < self.J * self.M:
            self.end[i] = max(self.end[i], self.now[i] + self.dur[i, a // self.M])
            self.left[i] -= 1
        if e._lib.sim_step(e._h, int(a), C.byref(self.res)) != 0 or self.res.illegal:
            raise RuntimeError(f"illegal action {a}")
        self.now[i] = e._lib.sim_now(e._h)
        self.actions[i].append(int(a))

    def state(self, idx) -> dict[str, torch.Tensor]:
        obs, mask = [], []
        for i in idx:
            o = self.envs[i]._obs()
            m = self.envs[i].action_masks()
            m[-1] = (o["machines"] < 1).any()          # waiting for nothing is never useful
            obs.append(o)
            mask.append(m)
        v = np.stack([o["valid"] for o in obs])
        t = lambda x: torch.as_tensor(np.asarray(x, dtype=np.float32))
        return {"used": 1 - t(np.stack([o["machines"] for o in obs])),          # [B, M, R, T]
                "jobs": t(np.stack([o["jobs"] for o in obs])),                   # [B, J, R, T]
                "valid": t(v), "dur": t(self.dur[idx] * v) / self.kw["n_ticks"],  # [B, J]
                "mask": torch.as_tensor(np.stack(mask))}                         # [B, J*M+1]


def features(s: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """Short job vectors [B, J, R+2] (demand, length, waiting?) and flat machines [B, M, R*T]."""
    demand = s["jobs"][..., 0]
    return torch.cat([demand, s["dur"][..., None], s["valid"][..., None]], -1), s["used"].flatten(2)


def masked(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return logits.masked_fill(~mask, -1e9)


def image(s: dict) -> torch.Tensor:
    """DeepRM's picture: every machine and job tile side by side, [B, 1, R*(M+J), T]."""
    return torch.cat([s["used"].flatten(1, 2), s["jobs"].flatten(1, 2)], 1)[:, None]


@torch.no_grad()
def play(batch: Batch, logits_fn, sample=False, keep=None, limit=None) -> np.ndarray:
    """Finish every episode with the policy. -> makespans. `keep` collects (state, action, episode)."""
    limit = limit or 20 * batch.J
    for _ in range(limit):
        idx = batch.live()
        if len(idx) == 0:
            return batch.end.copy()
        s = batch.state(idx)
        z = masked(logits_fn(s), s["mask"])
        a = torch.distributions.Categorical(logits=z).sample() if sample else z.argmax(1)
        if keep is not None:
            keep.append((s, a, torch.as_tensor(idx)))
        for i, x in zip(idx, a.tolist()):
            batch.step(i, x)
    raise RuntimeError("the policy waits for ever")


def merge(keep) -> tuple[dict, torch.Tensor, torch.Tensor]:
    return ({k: torch.cat([s[k] for s, _, _ in keep]) for k in keep[0][0]},
            torch.cat([a for _, a, _ in keep]), torch.cat([i for _, _, i in keep]))


def evaluate(act, kw: dict, n: int, first=TEST_SEEDS) -> np.ndarray:
    """`act(batch)` plays a batch to the end and returns its makespans."""
    return np.concatenate([act(Batch(kw, range(first + lo, first + min(lo + 50, n)))) for lo in range(0, n, 50)])


class Policy(nn.Module):
    """A network with `forward(state) -> logits [B, J*M+1]`, trained by REINFORCE
    unless a method brings its own `fit`."""
    lr = 1e-3
    sets, copies = 8, 8          # job sets per update, episodes per job set
    entropy = 0.01

    def act(self, batch: Batch) -> np.ndarray:
        return play(batch, self)

    def baseline(self, y: np.ndarray) -> np.ndarray:
        """y [sets, copies]: DeepRM's baseline, the mean over episodes of the same job set."""
        return y.mean(1, keepdims=True)

    def fit(self, kw: dict, iters: int, seed: int, log=print):
        opt = torch.optim.Adam(self.parameters(), self.lr)
        b = Batch(kw, np.zeros(self.sets * self.copies))
        for it in range(iters):
            b.reset(np.repeat(seed * 10**6 + it * self.sets + np.arange(self.sets), self.copies))
            keep: list = []
            y = play(b, self, sample=True, keep=keep).reshape(self.sets, self.copies)
            adv = self.baseline(y) - y
            adv = torch.as_tensor((adv / (adv.std() + 1e-6)).ravel(), dtype=torch.float32)
            s, a, ep = merge(keep)
            p = torch.distributions.Categorical(logits=masked(self(s), s["mask"]))
            loss = -(adv[ep] * p.log_prob(a)).mean() - self.entropy * (1 - it / iters) * p.entropy().mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 1.0)
            opt.step()
            if it % max(1, iters // 5) == 0:
                log(f"  iteration {it}: sampled makespan {y.mean():.2f}")
