"""Pointer network + Monte Carlo tree search for the scheduling simulator.

Shared by paper/train.py and paper/evaluate.py.

Model (`PointerNet`)
    Waiting jobs and machines are encoded as one set with a transformer
    encoder (jobs carry their demand grid, wait time and a valid flag;
    machines their free-capacity grid). A glimpse over the set gives a
    context vector q. Like a pointer network (Vinyals et al., 2015), the
    output points at input elements instead of a fixed vocabulary:

        job pointer   u_j  = vᵀ tanh(W1 h_j + W2 q)
        pair logit    l_jm = u_j + ⟨W3 h_j, W4 h_m⟩ / √d
        wait logit    l_w  = wᵀ q

    so the action space (max_jobs·n_machines + 1, same order as SchedEnv)
    is scored by attention and illegal actions are masked out. A value head
    on q estimates the (scaled, discounted) return for MCTS.

Search (`MCTS`)
    AlphaZero-style PUCT with the network as prior and leaf evaluator.
    The engine has no clone(), so every simulation restores the root by
    replaying it: reset(seed) + the episode's actions so far. This only
    works because the Zig engine is deterministic for a given seed; every
    restore checks that the replayed state matches the recorded one.
"""

from __future__ import annotations

import ctypes as C
import hashlib
import json
import math
import os
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# find python/sched_env without PYTHONPATH (also in spawned worker processes)
_PY = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python")
if _PY not in sys.path:
    sys.path.insert(0, _PY)

from sched_env import SchedEnv  # noqa: E402
from sched_env import _lib  # noqa: E402

# Environment used in the paper experiments. Small enough for MCTS on a CPU.
# The waiting pool has one slot per job in the episode, so it can never be
# full: no job is rejected and the model always sees every waiting job (the
# pointer network handles any number of jobs; empty slots are masked).
N_JOBS = 20
ENV_KW = dict(
    machines="deeprm:n=1",
    jobs=f"poisson:n={N_JOBS},rate=0.8",
    n_res=2,
    n_ticks=20,
    max_jobs=N_JOBS,
    reward="slowdown",
    # Hard episode limit. Without it a policy that keeps choosing "wait" never
    # ends the episode (and MCTS replay makes each step slower): training
    # would hang. A normal episode ends long before this.
    max_ticks=2000,
)

# Second scenario: packing. Every job is at the machine from tick 0 and runs
# 5 ticks, so there is no short job to put first (sjf = fifo) and only how well
# demands fit together matters. The objective is makespan. With no future
# arrivals, MCTS (which replays the episode's real seed) also has no unfair
# knowledge over online policies here, unlike with Poisson arrivals.
WORKLOADS = {
    "deeprm": ENV_KW,
    "packing": {**ENV_KW, "machines": "random:n=1,caps=100/100,dur=5-5,demand=10-70",
                "jobs": f"batch:n={N_JOBS}", "reward": "makespan"},
}
# packing_small: the same with demand 15-55%, about 3 jobs per round. Greedy
# packing is furthest from optimal here (10 jobs: tetris misses the optimum in
# 28% of episodes vs 2% for 10-70; 100 jobs: ~3 rounds above the lower bound),
# so a learned policy has the most room to beat tetris.
WORKLOADS["packing_small"] = {**WORKLOADS["packing"],
                              "machines": "random:n=1,caps=100/100,dur=5-5,demand=15-55"}
# packing_mixed: packing_small where half the jobs are short (1-4 ticks
# instead of 5), so the order of jobs matters as well as the packing.
WORKLOADS["packing_mixed"] = {**WORKLOADS["packing"],
                              "machines": "random:n=1,caps=100/100,dur=5-5,short=1-4,short_prob=0.5,demand=15-55"}
# online_fixed: packing_small machines and jobs (every job 5 ticks, demand
# 15-55%), but jobs arrive over time (Poisson, rate 0.8 jobs/tick; change it
# with --rate), with the completion reward.
WORKLOADS["online_fixed"] = {**WORKLOADS["packing_small"], "jobs": f"poisson:n={N_JOBS},rate=0.8",
                             "reward": "neg_in_system"}
# bimodal / bimodal_online: DeepRM-style jobs (80% short 1-3 ticks, 20% long
# 10-15 ticks; one dominant resource at 25-50% of capacity, the other 5-10%)
# with the completion reward. bimodal: all jobs at tick 0 (batch);
# bimodal_online: Poisson arrivals (rate 0.8, change with --rate). Length and
# packing both matter here, so sjf and tetris disagree (see WORKLOAD_LITERATURE.md).
WORKLOADS["bimodal"] = {**ENV_KW, "jobs": f"batch:n={N_JOBS}", "reward": "neg_in_system"}
WORKLOADS["bimodal_online"] = {**ENV_KW, "reward": "neg_in_system"}
# bimodal_uniform / bimodal_uniform_online: duration round(Normal(7, 3)) clamped
# to 1..15 ticks (change the mean with --dur-mean); no
# dominant resource: every job draws its demand on each resource (independently
# per job and per resource) from a bimodal mixture: mode 30 or 70 with equal
# probability, plus Normal(0, 10), rounded and clamped to 1..100; constant over
# the job's duration. Mean duration ~7, mean demand 50 per resource: nominal
# load ~1.75 x rate with 2 machines (packing waste makes the real load higher).
_UNIFORM = "random:n=1,caps=100,dur=1-15,dur_mean=7,dur_sd=3,demand=1-100,modes=30/70,sd=10"
WORKLOADS["bimodal_uniform"] = {**WORKLOADS["bimodal"], "machines": _UNIFORM}
WORKLOADS["bimodal_uniform_online"] = {**WORKLOADS["bimodal_online"], "machines": _UNIFORM}
# uniform_demand / uniform_demand_online: bimodal_uniform's durations
# (Normal(7, 3) in 1..15, --dur-mean) but demand uniform 1..100 on each resource.
_UNIFORM_DEMAND = "random:n=1,caps=100,dur=1-15,dur_mean=7,dur_sd=3,demand=1-100"
WORKLOADS["uniform_demand"] = {**WORKLOADS["bimodal_uniform"], "machines": _UNIFORM_DEMAND}
WORKLOADS["uniform_demand_online"] = {**WORKLOADS["bimodal_uniform_online"], "machines": _UNIFORM_DEMAND}
# uniform_gamma: duration uniform 1..15, demand uniform 1..100 per resource
# (constant over the job), 500 jobs arriving as a Gamma renewal process: gaps
# ~ Gamma(shape 0.5) with mean 1/rate ticks (CV = 1/sqrt(0.5) ~ 1.41, burstier
# than Poisson). Rate 0.5 (change with --rate): nominal load ~ 0.5*8*50.5/200 ~ 1.0
# on 2 machines.
WORKLOADS["uniform_gamma"] = {**WORKLOADS["uniform_demand_online"],
                              "machines": "random:n=1,caps=100,dur=1-15,demand=1-100",
                              "jobs": "gamma:n=500,rate=0.5,shape=0.5", "max_jobs": 500, "max_ticks": 20000}
BC_TEACHER = {"deeprm": "sjf", "packing": "tetris", "packing_small": "tetris", "packing_mixed": "tetris",
              "online_fixed": "tetris", "bimodal": "sjf", "bimodal_online": "sjf",
              "bimodal_uniform": "sjf", "bimodal_uniform_online": "sjf",
              "uniform_demand": "sjf", "uniform_demand_online": "sjf", "uniform_gamma": "sjf"}  # default teacher per workload

# Seed ranges: training and evaluation never share a workload.
EVAL_SEED_START = 10**12  # training uses seed·10⁶ + episode
TRAIN_SEED_BLOCK = 10**6   # episodes per --seed value


def train_seed_range(seed: int, n_episodes: int) -> range:
    """Seeds a training run with `--seed seed` uses (must stay below EVAL_SEED_START)."""
    if n_episodes > TRAIN_SEED_BLOCK:
        raise ValueError(f"at most {TRAIN_SEED_BLOCK} training episodes per --seed")
    r = range(seed * TRAIN_SEED_BLOCK, seed * TRAIN_SEED_BLOCK + n_episodes)
    if r.stop > EVAL_SEED_START:
        raise ValueError(f"training seeds {r.start}..{r.stop - 1} would reach the evaluation seeds")
    return r


def atomic_write(path, write) -> None:
    """write(tmp_path) then rename over `path`: a failed write never
    destroys the previous complete file."""
    path = os.fspath(path)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path) or ".", suffix=".tmp")
    os.close(fd)
    try:
        write(tmp)
        os.replace(tmp, path)
    except BaseException:
        os.unlink(tmp)
        raise


def env_config(psplib: str | None = None, workload: str = "deeprm") -> dict:
    """WORKLOADS[workload], or ENV_KW with job profiles from PSPLIB instances (a .sm file or a
    directory of them): 4 renewable resources, demand / availability x 100."""
    if not psplib:
        return dict(WORKLOADS[workload])
    if workload != "deeprm":
        raise ValueError("--psplib cannot be combined with --workload")
    path = os.path.abspath(psplib)
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    if "," in path or "=" in path:
        raise ValueError(f"PSPLIB path must not contain ',' or '=': {path}")
    return {**ENV_KW, "machines": f"psplib:path={path},n=1", "n_res": 4}


# Reward names accepted by --reward, mapped to the engine's reward kinds.
# completion: -(jobs waiting + running) per tick, so an episode's return is
# minus the sum over jobs of (completion tick - arrival tick).
REWARDS = {"completion": "neg_in_system", "makespan": "makespan", "slowdown": "slowdown"}


def with_reward(env_kw: dict, reward: str | None) -> dict:
    """env_kw with its reward replaced (unchanged if reward is None)."""
    if reward is None:
        return dict(env_kw)
    if reward not in REWARDS:
        raise ValueError(f"unknown reward {reward!r} (choose from {sorted(REWARDS)})")
    return {**env_kw, "reward": REWARDS[reward]}


def with_jobs(env_kw: dict, n: int | None, n_min: int | None = None) -> dict:
    """env_kw with n jobs per episode and n job slots (unchanged if n is None).
    n_min: each episode draws its job count uniformly in n_min..n (batch arrivals only)."""
    if n is None:
        if n_min is not None:
            raise ValueError("--jobs-min needs --jobs")
        return dict(env_kw)
    kind, _, params = env_kw["jobs"].partition(":")
    kv = dict(p.split("=") for p in params.split(",") if p)
    kv["n"] = str(n)
    if n_min is not None:
        if kind != "batch" or not 1 <= n_min <= n:
            raise ValueError(f"--jobs-min needs batch arrivals and 1 <= jobs-min <= jobs (got {kind}, {n_min}, {n})")
        kv["n"] = f"{n_min}-{n}"
    return {**env_kw, "jobs": f"{kind}:" + ",".join(f"{k}={v}" for k, v in kv.items()), "max_jobs": n}


def with_machines(env_kw: dict, n: int | None) -> dict:
    """env_kw with n machines, each with the workload's full capacity (unchanged if n is None)."""
    if n is None:
        return dict(env_kw)
    if n < 1:
        raise ValueError(f"--machines must be at least 1 (got {n})")
    kind, _, params = env_kw["machines"].partition(":")
    kv = dict(p.split("=") for p in params.split(",") if p)
    kv["n"] = str(n)
    return {**env_kw, "machines": f"{kind}:" + ",".join(f"{k}={v}" for k, v in kv.items())}


def with_rate(env_kw: dict, rate: float | None) -> dict:
    """env_kw with Poisson or Gamma arrivals at `rate` jobs per tick (unchanged if rate is None)."""
    if rate is None:
        return dict(env_kw)
    kind, _, params = env_kw["jobs"].partition(":")
    if kind not in ("poisson", "gamma") or not rate > 0:
        raise ValueError(f"--rate needs Poisson or Gamma arrivals and rate > 0 (got {kind}, {rate})")
    kv = dict(p.split("=") for p in params.split(",") if p)
    kv["rate"] = repr(float(rate))
    return {**env_kw, "jobs": f"{kind}:" + ",".join(f"{k}={v}" for k, v in kv.items())}


def with_dur_mean(env_kw: dict, mean: float | None) -> dict:
    """env_kw with normal job durations of this mean (unchanged if mean is None).
    Only for workloads whose machines spec already has dur_mean."""
    if mean is None:
        return dict(env_kw)
    kind, _, params = env_kw["machines"].partition(":")
    kv = dict(p.split("=") for p in params.split(",") if p)
    if "dur_mean" not in kv or not mean > 0:
        raise ValueError(f"--dur-mean needs a workload with normal durations (bimodal_uniform*) and mean > 0 (got {mean})")
    kv["dur_mean"] = repr(float(mean))
    return {**env_kw, "machines": f"{kind}:" + ",".join(f"{k}={v}" for k, v in kv.items())}


def make_env(**overrides) -> SchedEnv:
    return SchedEnv(**{**ENV_KW, **overrides})


# ----------------------------------------------------------------------------- features


def featurize(obs: dict) -> dict[str, np.ndarray]:
    """SchedEnv observation -> per-element feature arrays (unbatched)."""
    jobs = obs["jobs"].reshape(obs["jobs"].shape[0], -1)
    # wait (clipped at n_ticks) + age (log scale, not clipped): without age a
    # job waiting 30 ticks looked the same as one waiting 900, and the net
    # learned to leave jobs unplaced for the rest of the episode
    jobs = np.concatenate([jobs, obs["wait"][:, None], obs["age"][:, None], obs["valid"][:, None]], axis=1)
    mach = obs["machines"].reshape(obs["machines"].shape[0], -1)
    return {"jobs": jobs.astype(np.float32), "mach": mach.astype(np.float32),
            "valid": obs["valid"] > 0}


def collate(feats: list[dict], masks: list[np.ndarray], device) -> tuple:
    j = torch.as_tensor(np.stack([f["jobs"] for f in feats]), device=device)
    m = torch.as_tensor(np.stack([f["mach"] for f in feats]), device=device)
    v = torch.as_tensor(np.stack([f["valid"] for f in feats]), device=device)
    a = torch.as_tensor(np.stack(masks), device=device)
    return j, m, v, a


# ----------------------------------------------------------------------------- model


JOB_EXTRA = 3  # per-job scalars after the demand grid: wait, age, valid (see featurize)


class GridEncoder(nn.Module):
    """Shared encoder of an (n_res, n_ticks) grid -- a job's demand or a
    machine's free capacity. A Conv2d with kernel 1 x n_ticks reads each
    resource's whole time row with the same filters (weights shared across
    resources), giving `channels` features per resource; an MLP mixes the
    n_res x channels features into one vector of size d.

    conv_layers > 0 first stacks that many 1x3 convolutions along time (same
    padding, ReLU), so local patterns (a demand step, a free gap) are found
    before the full-row filter.

    pool: the full-row filter also sees a 1x3 max pool and a 1x3 average pool
    of its input (stride 1, padding 1, so the time length stays n_ticks),
    stacked as extra channels next to the input itself."""

    def __init__(self, n_res: int, n_ticks: int, d: int, channels: int = 32, conv_layers: int = 0,
                 pool: bool = False):
        super().__init__()
        self.n_res, self.n_ticks = n_res, n_ticks
        pre, c_in = [], 1
        for _ in range(conv_layers):
            pre += [nn.Conv2d(c_in, channels, kernel_size=(1, 3), padding=(0, 1)), nn.ReLU()]
            c_in = channels
        self.pre = nn.Sequential(*pre)  # empty: old checkpoints load unchanged
        self.pool = pool
        if pool:
            self.maxp = nn.MaxPool2d((1, 3), stride=1, padding=(0, 1))
            self.avgp = nn.AvgPool2d((1, 3), stride=1, padding=(0, 1))
            c_in *= 3
        self.conv = nn.Conv2d(c_in, channels, kernel_size=(1, n_ticks))
        self.mlp = nn.Sequential(nn.Linear(n_res * channels, d), nn.ReLU(), nn.Linear(d, d))

    def forward(self, grid):  # (B, N, n_res*n_ticks) -> (B, N, d)
        B, N, _ = grid.shape
        x = grid.reshape(B * N, 1, self.n_res, self.n_ticks)
        x = self.pre(x)
        if self.pool:  # (B*N, 3C, n_res, n_ticks)
            x = torch.cat([x, self.maxp(x), self.avgp(x)], 1)
        x = torch.relu(self.conv(x))  # (B*N, C, n_res, 1)
        return self.mlp(x.flatten(1)).reshape(B, N, -1)


class DeepSetsBlock(nn.Module):
    """Transformer-free context mixing: every token is updated from itself and
    the masked mean of all tokens, h <- h + MLP([h, mean(h)]). Permutation
    equivariant and works for any number of tokens, like attention, but
    linear in the number of jobs."""

    def __init__(self, d: int):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(2 * d, 2 * d), nn.ReLU(), nn.Linear(2 * d, d))
        self.norm = nn.LayerNorm(d)

    def forward(self, h, keep):  # keep (B, N) bool
        w = keep.float()[..., None]
        mean = (h * w).sum(1, keepdim=True) / w.sum(1, keepdim=True).clamp(min=1)
        return self.norm(h + self.mlp(torch.cat([h, mean.expand_as(h)], -1)))


def masked_pool(h, keep):
    """(B, N, d), (B, N) -> (B, 2d): masked mean and max over tokens."""
    w = keep.float()[..., None]
    mean = (h * w).sum(1) / w.sum(1).clamp(min=1)
    mx = h.masked_fill(~keep[..., None], float("-inf")).max(1).values
    return torch.cat([mean, mx], -1)


class PointerNet(nn.Module):
    def __init__(self, n_res: int, n_ticks: int, d: int = 64, heads: int = 4, layers: int = 1,
                 channels: int = 32, mixer: str = "transformer", conv_layers: int = 0, pool: bool = False):
        """mixer: "transformer" (attention between jobs and machines, then an
        attention glimpse) or "deepsets" (DeepSetsBlock x layers, then mean+max
        pooling for q). conv_layers: extra 1x3 convs in the grid encoder.
        channels: filters per conv layer. pool: 1x3 max/avg pools next to
        the grid encoder's full-row filter (see GridEncoder)."""
        super().__init__()
        if mixer not in ("transformer", "deepsets"):
            raise ValueError(f"unknown mixer {mixer!r}")
        self.mixer = mixer
        self.d, self.grid_len = d, n_res * n_ticks
        # jobs and machines share the grid encoder and the token projection;
        # a job's token also sees its JOB_EXTRA scalars (zeros for machines),
        # and the type embedding tells the two apart
        self.grid = GridEncoder(n_res, n_ticks, d, channels, conv_layers, pool)
        self.token = nn.Linear(d + JOB_EXTRA, d)  # merges the scalars in; one layer is enough
        self.type_emb = nn.Parameter(torch.zeros(2, d))  # job / machine
        if mixer == "transformer":
            layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True)
            self.enc = nn.TransformerEncoder(layer, layers)
            self.glimpse = nn.MultiheadAttention(d, heads, batch_first=True)
            self.q0 = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        else:
            self.blocks = nn.ModuleList(DeepSetsBlock(d) for _ in range(layers))
            self.pool = nn.Sequential(nn.Linear(2 * d, d), nn.ReLU())
        # pointer
        self.W1 = nn.Linear(d, d, bias=False)
        self.W2 = nn.Linear(d, d)
        self.v = nn.Linear(d, 1, bias=False)
        self.W3 = nn.Linear(d, d, bias=False)
        self.W4 = nn.Linear(d, d, bias=False)
        self.wait = nn.Linear(d, 1)
        self.value = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 1))

    def forward(self, jobs, mach, valid, mask):
        """jobs (B,J,Fj), mach (B,M,Fm), valid (B,J) bool, mask (B,J·M+1) bool
        -> logits (B,J·M+1) with illegal = -inf, value (B,)"""
        B, J, _ = jobs.shape
        M = mach.shape[1]
        G = self.grid_len
        tj = self.token(torch.cat([self.grid(jobs[..., :G]), jobs[..., G:]], -1))
        tm = self.token(torch.cat([self.grid(mach), mach.new_zeros(B, M, JOB_EXTRA)], -1))
        x = torch.cat([tj + self.type_emb[0], tm + self.type_emb[1]], 1)
        pad = torch.cat([~valid, torch.zeros(B, M, dtype=torch.bool, device=jobs.device)], 1)
        if self.mixer == "transformer":
            h = self.enc(x, src_key_padding_mask=pad)
            q, _ = self.glimpse(self.q0.expand(B, 1, self.d), h, h, key_padding_mask=pad)
            q = q[:, 0]
        else:
            h = x
            for blk in self.blocks:
                h = blk(h, ~pad)
            q = self.pool(masked_pool(h, ~pad))
        hj, hm = h[:, :J], h[:, J:]
        u = self.v(torch.tanh(self.W1(hj) + self.W2(q)[:, None])).squeeze(-1)          # (B,J)
        pair = torch.einsum("bjd,bmd->bjm", self.W3(hj), self.W4(hm)) / math.sqrt(self.d)
        logits = torch.cat([(u[:, :, None] + pair).reshape(B, J * M), self.wait(q)], 1)
        logits = logits.masked_fill(~mask, float("-inf"))
        return logits, self.value(q).squeeze(-1)

    @classmethod
    def for_env(cls, env: SchedEnv, **kw) -> "PointerNet":
        d = env.dims
        return cls(d.n_res, d.n_ticks, **kw)


class DepthwiseTicks(nn.Module):
    """nn.Conv2d(d, d, (1, k), padding=(0, pad), groups=d) written as a sum of
    k shifted products: same weights, init and result, without PyTorch's very
    slow CPU kernel for small depthwise convolutions."""

    def __init__(self, d: int, k: int, pad: int = 0):
        super().__init__()
        self.k, self.pad = k, pad
        self.weight = nn.Parameter(torch.empty(d, k).uniform_(-k ** -0.5, k ** -0.5))
        self.bias = nn.Parameter(torch.empty(d).uniform_(-k ** -0.5, k ** -0.5))

    def forward(self, x):  # (N, d, n_res, L) -> (N, d, n_res, L + 2 pad - k + 1)
        x = F.pad(x, (self.pad, self.pad))
        L = x.shape[-1] - self.k + 1
        out = self.bias[:, None, None]
        for i in range(self.k):
            out = out + self.weight[:, i, None, None] * x[..., i:i + L]
        return out


class TickCNN(nn.Module):
    """Encoder of (n_res, n_ticks) grids given as two channels, used and free
    capacity (both, so that max pooling keeps the fullest tick as well as the
    emptiest). Every filter runs along time on each resource separately, with
    the same weights for all resources, jobs and machines:

        1 x n_ticks conv, d filters, padded: keeps n_ticks ticks
        2 x [1x2 max pool -> separable 1x3 conv]: n_ticks/4 ticks
        depthwise conv over the ticks left: one value per filter and resource

    (N, 2, n_res, n_ticks) -> (N, n_res * d)"""

    def __init__(self, n_ticks: int, d: int):
        super().__init__()
        if n_ticks < 4:
            raise ValueError(f"cnn3 needs n_ticks >= 4 (got {n_ticks})")
        self.pad = ((n_ticks - 1) // 2, n_ticks // 2)
        self.first = nn.Conv2d(2, d, (1, n_ticks))
        self.small = nn.ModuleList(nn.Sequential(
            nn.MaxPool2d((1, 2)),
            DepthwiseTicks(d, 3, pad=1), nn.Conv2d(d, d, 1), nn.ReLU()) for _ in range(2))
        self.ticks = DepthwiseTicks(d, n_ticks // 2 // 2)

    def forward(self, x):
        x = torch.relu(self.first(F.pad(x, self.pad)))
        for layer in self.small:
            x = layer(x)
        return torch.relu(self.ticks(x)).flatten(1)


class Cnn3Net(nn.Module):
    """Three-stage CNN policy (ppo.py --policy cnn3), same inputs and outputs
    as PointerNet:

        1. TickCNN + merge: every job and machine -> d features
        2. 1x1 conv to `wide` features on each of them, then pooled over all
           (max of the wide features, mean of the d features) and squeezed
           into one summary of d numbers, as in PointNet (Qi et al. 2017)
        3. 1x1 conv on each job/machine's own features + the summary

    A placement is scored by an MLP on the job, the machine and the leftover
    space (machine free - job demand, through the same TickCNN). Wait and
    value read the summary. Pooling makes it independent of the number and
    the order of jobs. The 1x1 convs are written as nn.Linear on the last axis
    (the same operation).

    Only occupied slots and pairs where the job fits now are encoded: other
    pairs can never be legal, and get the score NO_FIT."""

    NO_FIT = -1e8

    def __init__(self, n_res: int, n_ticks: int, d: int = 128, wide: int = 1024):
        super().__init__()
        self.n_res, self.n_ticks, self.d = n_res, n_ticks, d
        self.grid = TickCNN(n_ticks, d)
        self.merge = nn.Linear(n_res * d + JOB_EXTRA, d)
        self.type_emb = nn.Parameter(torch.zeros(2, d))  # job / machine
        self.cnn2 = nn.Linear(d, wide)
        self.squeeze = nn.Linear(wide + d, d)
        self.cnn3 = nn.Linear(2 * d, d)
        self.pair = nn.Sequential(nn.Linear(3 * d, d // 2), nn.ReLU(), nn.Linear(d // 2, 1))
        self.wait = nn.Linear(d, 1)
        self.value = nn.Sequential(nn.Linear(d, d // 2), nn.ReLU(), nn.Linear(d // 2, 1))

    def encode(self, used, extra=None, kind: int | None = None):
        """(N, n_res, n_ticks) used capacity -> (N, d)"""
        h = self.grid(torch.stack([used, 1 - used], 1))
        if extra is None:
            extra = h.new_zeros(len(h), JOB_EXTRA)
        h = self.merge(torch.cat([h, extra], 1))
        return torch.relu(h if kind is None else h + self.type_emb[kind])

    def forward(self, jobs, mach, valid, mask):
        """See PointerNet.forward."""
        B, J, _ = jobs.shape
        M, R, T = mach.shape[1], self.n_res, self.n_ticks
        demand = jobs[..., :R * T].reshape(B, J, R, T)
        free = mach.reshape(B, M, R, T)
        hj = jobs.new_zeros(B, J, self.d)
        hj[valid] = self.encode(demand[valid], jobs[..., R * T:][valid], 0).to(hj.dtype)
        hm = self.encode(1 - free.flatten(0, 1), kind=1).reshape(B, M, self.d)

        h = torch.cat([hj, hm], 1)
        keep = torch.cat([valid, valid.new_ones(B, M)], 1)[..., None]
        top = torch.relu(self.cnn2(h)).masked_fill(~keep, 0).max(1).values  # relu >= 0: empty slots never win
        mean = (h * keep).sum(1) / keep.sum(1)
        q = torch.relu(self.squeeze(torch.cat([top, mean], 1)))
        h = h + torch.relu(self.cnn3(torch.cat([h, q[:, None].expand_as(h)], -1)))

        left = free[:, None] - demand[:, :, None]  # (B, J, M, R, T)
        fits = (left > -1e-6).all(-1).all(-1) & valid[..., None]
        b, j, m = fits.nonzero(as_tuple=True)
        s = self.pair(torch.cat([h[b, j], h[b, J + m], self.encode(1 - left[b, j, m])], 1)).squeeze(1)
        scores = jobs.new_full((B, J, M), self.NO_FIT)
        scores[b, j, m] = s.to(scores.dtype)
        logits = torch.cat([scores.reshape(B, J * M), self.wait(q)], 1).masked_fill(~mask, float("-inf"))
        return logits, self.value(q).squeeze(-1)


# Value transform (MuZero, Pohlen et al. 2018): the value head predicts
# h(G) instead of the return G. With gamma near 1 returns span a wide range
# (and cut-off penalties are large); h squashes them so the value loss stays
# well scaled. evaluate_* undo it, so callers always see returns.
VALUE_EPS = 1e-3


def value_h(x):
    if isinstance(x, torch.Tensor):
        return torch.sign(x) * (torch.sqrt(x.abs() + 1) - 1) + VALUE_EPS * x
    return math.copysign(math.sqrt(abs(x) + 1) - 1, x) + VALUE_EPS * x


def value_h_inv(y: float) -> float:
    e = VALUE_EPS
    return math.copysign(((math.sqrt(1 + 4 * e * (abs(y) + 1 + e)) - 1) / (2 * e)) ** 2 - 1, y)


@torch.no_grad()
def evaluate_batch(net: PointerNet, obs_list: list[dict], masks: list[np.ndarray], device
                   ) -> list[tuple[np.ndarray, float]]:
    """Prior probabilities over actions and value (a return, h undone) for
    several states in one forward pass.

    Each state keeps only its occupied job slots (empty slots are masked out
    of attention anyway, so the result is the same), padded to the largest
    count in the batch; probabilities are scattered back to the full action
    space. Fewer tokens and one call per batch: much faster than one full
    call per state."""
    feats = [featurize(o) for o in obs_list]
    J, M = len(feats[0]["valid"]), len(feats[0]["mach"])
    keeps = [np.flatnonzero(f["valid"]) for f in feats]
    K = max(1, max(len(k) for k in keeps))  # >= 1 token so attention has a key
    Fj = feats[0]["jobs"].shape[1]
    subs, sub_masks = [], []
    for f, k, mk in zip(feats, keeps, masks):
        jobs = np.zeros((K, Fj), np.float32)
        jobs[:len(k)] = f["jobs"][k]
        valid = np.zeros(K, bool)
        valid[:len(k)] = True
        pm = np.zeros((K, M), bool)
        pm[:len(k)] = mk[:-1].reshape(J, M)[k]
        subs.append({"jobs": jobs, "mach": f["mach"], "valid": valid})
        sub_masks.append(np.concatenate([pm.ravel(), mk[-1:]]))
    logits, v = net(*collate(subs, sub_masks, device))
    p = torch.softmax(logits, 1).cpu().numpy()
    out = []
    for i, (k, mk) in enumerate(zip(keeps, masks)):
        full = np.zeros(len(mk), dtype=np.float32)
        full[:-1].reshape(J, M)[k] = p[i, :-1].reshape(K, M)[:len(k)]
        full[-1] = p[i, -1]
        out.append((full, value_h_inv(float(v[i]))))
    return out


def evaluate_net(net: PointerNet, obs: dict, mask: np.ndarray, device) -> tuple[np.ndarray, float]:
    """Prior probabilities over actions and value (a return) for one state."""
    return evaluate_batch(net, [obs], [mask], device)[0]


def load_weights(net: PointerNet, state: dict, path) -> None:
    """load_state_dict with a readable error for nets of another architecture."""
    try:
        net.load_state_dict(state)
    except RuntimeError as e:
        old = any(k.startswith(("job_in", "mach_in")) for k in state)
        why = "it predates the shared grid encoder" if old else "its layers differ from this code's"
        raise SystemExit(f"{path}: cannot load, {why}; retrain it or evaluate it with the commit it was trained on") from e


def ppo_meta_path(model) -> Path:
    return Path(model).with_suffix(".json")


def read_ppo_meta(model) -> dict:
    """Sidecar of a ppo.py model; refuses one written for other weights."""
    meta = json.loads(ppo_meta_path(model).read_text())
    want = meta.get("sha256")  # absent in models saved before it was recorded
    if want and hashlib.sha256(Path(model).read_bytes()).hexdigest() != want:
        raise SystemExit(f"{ppo_meta_path(model)} does not belong to {model} (checksum differs): copy both files of the same run")
    return meta


# ----------------------------------------------------------------------------- replay


class Replayer:
    """Restores an episode state by reset(seed) + replaying actions.

    Uses its own engine handle (so the caller's env is untouched) and raw
    ctypes steps (no observation copies) for speed.
    """

    def __init__(self, env_kw: dict):
        self.env = SchedEnv(**env_kw)
        self._res = _lib.SimStep()
        self._st = _lib.SimStats()

    def fingerprint(self) -> tuple:
        return fingerprint(self.env)

    def restore(self, seed: int, actions: list[int], expect: tuple | None = None) -> None:
        lib, h = self.env._lib, self.env._h
        if lib.sim_reset(h, seed) != 0:
            raise RuntimeError("sim_reset failed")
        for a in actions:
            if lib.sim_step(h, a, C.byref(self._res)) != 0:
                raise RuntimeError(f"replay failed: step after the episode ended (seed {seed})")
        if expect is not None and self.fingerprint() != expect:
            raise RuntimeError(f"replay diverged (seed {seed}): {self.fingerprint()} != {expect}. "
                               "The engine is not deterministic for this seed.")

    def step(self, a: int) -> tuple[float, bool, bool]:
        """-> (reward, done, cut off at max_ticks)."""
        if self.env._lib.sim_step(self.env._h, a, C.byref(self._res)) != 0:
            raise RuntimeError("search stepped past the end of the episode")
        r = self._res
        trunc = bool(r.truncated) and not bool(r.terminated)
        return float(r.reward), bool(r.terminated or r.truncated), trunc


CUTOFF_CONST = 10.0


def truncation_penalty(env, mult: float = 1.0) -> float:
    """Extra reward for the step that hit max_ticks, read from `env` right
    after that step. Every job still waiting is charged as if it were placed
    only at the end of the simulation: its slowdown would be
    (sim length + dur) / dur, plus a constant CUTOFF_CONST:

        -mult * sum_j [ (now + dur_j) / dur_j + CUTOFF_CONST ]

    Without it, a policy that never places some job pays only 1/dur per tick
    until the cut, which looks cheap and teaches it to starve jobs.

    With the makespan reward (-1 per tick) the same idea in its units: the
    waiting jobs are run one after another after the cut, so each costs
    dur_j + CUTOFF_CONST ticks.

    Jobs still running at the cut are charged exactly what the reward would
    still have taken from them until they finish (no constant: they were placed)."""
    raw = env.raw()
    left, run_dur = env.running()
    left = left.astype(np.float64)
    dur = np.maximum(raw["duration"][raw["valid"]].astype(np.float64), 1.0)
    if env.reward == "makespan":
        return -mult * float(np.sum(dur + CUTOFF_CONST) + left.max(initial=0.0))
    if env.reward == "neg_in_system":  # completion time: placed at the cut, done dur later
        age = raw["now"] - raw["arrival"][raw["valid"]].astype(np.float64)
        return -mult * float(np.sum(age + dur + CUTOFF_CONST) + left.sum())
    return -mult * float(np.sum((raw["now"] + dur) / dur + CUTOFF_CONST) + np.sum(left / run_dur))


# ----------------------------------------------------------------------------- MCTS


@dataclass
class Node:
    prior: float
    reward: float = 0.0          # reward of the transition into this node
    terminal: bool = False
    n: int = 0
    w: float = 0.0
    vl: int = 0                  # virtual visits of simulations still waiting for their leaf value
    children: dict[int, "Node"] = field(default_factory=dict)

    @property
    def expanded(self) -> bool:
        return bool(self.children) or self.terminal

    def q(self) -> float:
        return self.w / self.n if self.n else 0.0


class MinMax:
    def __init__(self):
        self.lo, self.hi = math.inf, -math.inf

    def update(self, x: float):
        self.lo, self.hi = min(self.lo, x), max(self.hi, x)

    def norm(self, x: float) -> float:
        return (x - self.lo) / (self.hi - self.lo) if self.hi > self.lo else 0.5


class MCTS:
    """PUCT search. Rewards are divided by `reward_scale`; Q values are
    min-max normalized inside the tree (MuZero), so the scale only matters
    for the value head's targets."""

    def __init__(self, net: PointerNet, env_kw: dict, device="cpu", sims: int = 32, c_puct: float = 1.5,
                 gamma: float = 0.999, reward_scale: float = 10.0, dirichlet: float = 0.3,
                 noise_frac: float = 0.25, rng: np.random.Generator | None = None,
                 trunc_penalty: float = 1.0, batch: int = 8, rollout: str | None = None):
        """`env_kw`: the exact SchedEnv config of the episodes searched (required:
        the search replays them on its own engine). `batch`: leaves evaluated
        per network call (virtual loss spreads one batch over different
        leaves); 1 = classic one-at-a-time search.
        `rollout`: a built-in policy (e.g. "tetris"). A new leaf is then valued
        by playing that policy to the end of the episode (its real discounted
        return) instead of by the value head; the network still gives the
        priors. Every leaf's value is then an achievable return, so the search
        is policy improvement over the rollout policy: useful when the value
        head was trained on a different episode size."""
        if sims < 1:
            raise ValueError("MCTS needs sims >= 1")
        self.net, self.device = net, device
        self.sims, self.c, self.gamma, self.scale = sims, c_puct, gamma, reward_scale
        self.dirichlet, self.noise_frac = dirichlet, noise_frac
        self.trunc_penalty = trunc_penalty
        self.batch = max(1, batch)
        self.root_value = 0.0  # search value of the last root (a return), for bootstrapped targets
        self.rng = rng or np.random.default_rng(0)
        self.rp = Replayer(env_kw)
        self.rollout = rollout

    def _rollout(self) -> float:
        """Scaled discounted return of playing `self.rollout` from the
        current state of the search env to the end (moves the env)."""
        env, g, disc, done = self.rp.env, 0.0, 1.0, False
        while not done:
            _, r, term, cut, _ = env.step(env.policy_action(self.rollout))
            if cut and not term and self.trunc_penalty:
                r += truncation_penalty(env, self.trunc_penalty)
            g += disc * r / self.scale
            disc *= self.gamma
            done = term or cut
        return g

    def _children(self, node: Node, p: np.ndarray, mask: np.ndarray) -> None:
        for a in np.flatnonzero(mask):
            node.children[int(a)] = Node(prior=float(p[a]))

    def _select(self, node: Node, mm: MinMax) -> tuple[int, Node]:
        sq = math.sqrt(max(1, node.n + node.vl))
        best, best_s = None, -math.inf
        for a, ch in node.children.items():
            q = mm.norm(ch.reward / self.scale + self.gamma * ch.q()) if ch.n else 0.0
            s = q + self.c * ch.prior * sq / (1 + ch.n + ch.vl)
            if s > best_s:
                best, best_s = (a, ch), s
        return best

    def _backup(self, path: list[Node], g: float, mm: MinMax) -> None:
        root = path[0]
        for nd in reversed(path):
            nd.n += 1
            nd.vl -= 1
            nd.w += g
            if nd is not root:
                mm.update(nd.reward / self.scale + self.gamma * nd.q())
            g = nd.reward / self.scale + self.gamma * g

    def search(self, seed: int, prefix: list[int], expect: tuple, noise: bool) -> np.ndarray:
        """Visit counts over actions at the state reached by `prefix`.
        Also sets `root_value` (mean search return at the root)."""
        root = Node(prior=1.0)
        mm = MinMax()
        env = self.rp.env
        self.rp.restore(seed, prefix, expect)
        mask = env.action_masks()
        p, _ = evaluate_net(self.net, env._obs(), mask, self.device)
        self._children(root, p, mask)
        if noise and len(root.children) > 1:
            eta = self.rng.dirichlet([self.dirichlet] * len(root.children))
            for e, ch in zip(eta, root.children.values()):
                ch.prior = (1 - self.noise_frac) * ch.prior + self.noise_frac * e
        done_sims = 0
        while done_sims < self.sims:
            k = min(self.batch, self.sims - done_sims)
            done_sims += k
            leaves: list[tuple[list[Node], Node]] = []    # to evaluate
            obs, masks, waiting = [], [], {}            # waiting: id(leaf) -> index in leaves
            later: list[tuple[list[Node], int]] = []    # paths ending at a leaf already in this batch
            rvals: list[float] = []                     # rollout values of `leaves` (rollout mode)
            for _ in range(k):
                self.rp.restore(seed, prefix)
                node, path = root, [root]
                root.vl += 1
                while node.expanded and not node.terminal and id(node) not in waiting:
                    a, node = self._select(node, mm)
                    r, done, cut = self.rp.step(a)
                    if cut and self.trunc_penalty:
                        r += truncation_penalty(env, self.trunc_penalty)
                    node.reward, node.terminal = r, done
                    node.vl += 1
                    path.append(node)
                if node.terminal:
                    self._backup(path, 0.0, mm)
                elif id(node) in waiting:
                    later.append((path, waiting[id(node)]))
                else:
                    waiting[id(node)] = len(leaves)
                    leaves.append((path, node))
                    m = env.action_masks()
                    obs.append({key: np.array(v, copy=True) for key, v in env._obs().items()})
                    masks.append(m.copy())
                    if self.rollout:
                        rvals.append(self._rollout())
            if leaves:
                res = evaluate_batch(self.net, obs, masks, self.device)
                if self.rollout:
                    res = [(pl, rv) for (pl, _), rv in zip(res, rvals)]
                for (path, leaf), (pl, v), m in zip(leaves, res, masks):
                    self._children(leaf, pl, m)
                    self._backup(path, v, mm)
                for path, i in later:
                    self._backup(path, res[i][1], mm)
        self.root_value = root.q()
        counts = np.zeros(env.dims.n_actions, dtype=np.float32)
        for a, ch in root.children.items():
            counts[a] = ch.n
        return counts


# ----------------------------------------------------------------------------- episodes


def fingerprint(env: SchedEnv) -> tuple:
    """Full-state fingerprint: counters plus a hash of every machine's free
    capacity and, for each waiting slot, its job grid, duration and arrival."""
    s = env.stats()
    r = env.raw()
    h = hashlib.blake2b(digest_size=16)
    v = r["valid"]
    h.update(np.ascontiguousarray(r["free"]).tobytes())
    h.update(v.tobytes())
    for k in ("jobs", "duration", "arrival"):  # empty slots hold stale data: skip them
        h.update(np.ascontiguousarray(r[k][v]).tobytes())
    return (s["now"], s["arrived"], s["placed"], s["rejected"], s["waiting"], s["total_reward"], h.hexdigest())


def act_greedy(net, obs, mask, device) -> int:
    p, _ = evaluate_net(net, obs, mask, device)
    return int(np.argmax(p))
