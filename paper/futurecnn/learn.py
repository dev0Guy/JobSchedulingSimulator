"""Training: 1. copy a teacher, 2. let the teacher correct the network's own play.

The teacher tries EVERY legal action, finishes each one K times with longest job
first (the order slightly shuffled, the same shuffles for every action), and
prefers the lowest average makespan. The network copies these preferences.
"""
from __future__ import annotations

import copy
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from net import FutureCNN, scores
from fastsched import Env, finish, priority, workloads

TAU = 0.5          # ticks: how sharply a lower makespan is preferred


def averages(e: Env, a, K, g):
    """Average makespan of each action a[i] in the single state e, over K finishes."""
    x = e.repeat(len(a))
    x.step(a)
    pri = priority(e.L, e.U)
    return sum(finish(x, pri * (torch.exp(0.3 * torch.randn(1, e.J, generator=g)) if k else 1)) for k in range(K)) / K


@torch.no_grad()
def lesson(L, U, M, T, K, g, net=None, every=1, random=0.0) -> dict:
    """Play one workload and write down what the teacher thinks of every action.
    The teacher plays itself, or `net` plays and every `every`-th state is labelled."""
    e = Env(L[None], U[None], M, T)
    e.skip()
    code = None if net is None else net.encode(e.L, e.U)
    keep, t = [], int(torch.randint(every, (1,), generator=g))
    while not e.placed.all():
        a = e.legal()[0].nonzero()[:, 0]
        y = None
        if len(a) > 1 and t % every == 0:
            y = averages(e, a, K, g)
            keep.append((e.use[0].numpy().astype(np.int8), e.placed[0].numpy().copy(), int(e.now), int(e.end),
                         a.numpy().astype(np.int32), y.numpy()))
        t += 1
        if net is None:
            e.step(a[y.argmin()][None] if y is not None else a[:1])
        else:
            z = scores(net, e, code)
            by_chance = float(torch.rand(1, generator=g)) < random
            e.step(torch.multinomial((z / TAU).softmax(1), 1, generator=g)[:, 0] if by_chance else z.argmax(1))
    use, placed, now, end, a, y = zip(*keep)
    return dict(L=L.numpy(), U=U.numpy(), use=np.stack(use), placed=np.stack(placed), now=np.array(now), end=np.array(end),
                a=np.concatenate(a), y=np.concatenate(y), cut=np.cumsum([0] + [len(k) for k in a]), makespan=int(e.end))


def make_lessons(job):
    """Worker process: lessons for a list of simulator seeds, one file each (finished files are kept)."""
    kw, seeds, folder, weights, K = job
    torch.set_num_threads(1)
    net, M = None, int(kw["machines"].split("n=")[1].split(",")[0])
    if weights:
        net = FutureCNN(kw["n_res"], kw["n_ticks"])
        net.load_state_dict(torch.load(weights))
    for s in seeds:
        path = Path(folder) / f"{s}.npz"
        if path.exists():
            continue
        L, U = workloads(kw, [s])
        d = lesson(L[0], U[0], M, kw["n_ticks"], K, torch.Generator().manual_seed(s), net,
                   every=4 if weights else 1, random=0.1 if weights else 0.0)
        np.savez(path.with_suffix(".tmp.npz"), **d)
        path.with_suffix(".tmp.npz").replace(path)


def load(folder) -> list[dict]:
    return [dict(np.load(p)) for p in sorted(Path(folder).glob("*.npz")) if ".tmp" not in p.name]


def batch(data, M, rng, n=12, c=8, most=40):
    """n workloads with c states each, and up to `most` actions per state (the 8 best always included)."""
    w = [data[i] for i in rng.integers(0, len(data), n)]
    at = [rng.choice(len(d["now"]), c) for d in w]
    row = torch.arange(n).repeat_interleave(c)
    L, U = (torch.tensor(np.stack([d[k] for d in w])) for k in ("L", "U"))
    e = Env(L[row], U[row], M, w[0]["use"].shape[-1])
    take = lambda k: torch.tensor(np.concatenate([d[k][s] for d, s in zip(w, at)]))
    e.use, e.placed, e.now, e.end = take("use").long(), take("placed"), take("now").long(), take("end").long()
    b, a, y = [], [], []
    for r, (d, s) in enumerate((d, s) for d, q in zip(w, at) for s in q):
        lo, hi = d["cut"][s], d["cut"][s + 1]
        i = np.arange(lo, hi)
        if len(i) > most:
            i = np.union1d(rng.choice(i, most - 8, replace=False), lo + np.argsort(d["y"][lo:hi])[:8])
        b.append(np.full(len(i), r)), a.append(d["a"][i]), y.append(d["y"][i])
    return e, torch.tensor(np.concatenate(b)), torch.tensor(np.concatenate(a)).long(), -torch.tensor(np.concatenate(y)), (L, U, row)


def losses(net, e, b, a, y, jobs):
    """-> copying loss (KL to the teacher's preferences), regression loss, share of the target explained."""
    L, U, row = jobs
    need = torch.zeros_like(L, dtype=torch.bool).index_put((row,), ~e.placed, accumulate=True)
    q = net(e, b, a, net.encode(L, U, need)[row])
    count = torch.bincount(b, minlength=e.B)
    col = torch.arange(len(b)) - (count.cumsum(0) - count)[b]
    table = lambda v: torch.full((e.B, int(count.max())), -1e9).index_put((b, col), v)
    lp, lt = table(q / TAU).log_softmax(1)[b, col], table(y / TAU).log_softmax(1)[b, col]
    mean = lambda v: (torch.zeros(e.B).index_add(0, b, v) / count)[b]
    d, t = q - mean(q), y - mean(y)
    return ((lt.exp() * (lt - lp)).sum() / e.B, nn.functional.smooth_l1_loss(d, t, reduction="sum") / e.B,
            1 - float(((d - t) ** 2).sum().detach() / (t**2).sum().clamp(min=1e-9)))


@torch.no_grad()
def play(net, L, U, M, T, size=25):
    """Play alone: always the best score. -> makespans and, per workload, the (tick, action) list."""
    ends, plans = [], []
    for l, u in zip(L.split(size), U.split(size)):
        e = Env(l, u, M, T)
        e.skip()
        code, plan = net.encode(l, u), [[] for _ in l]
        while not e.placed.all():
            i = (~e.placed.all(1)).nonzero()[:, 0]
            a = torch.zeros(e.B, dtype=torch.long)
            a[i] = scores(net, e.pick(i), code[i], 2048).argmax(1)
            for k in i.tolist():
                plan[k].append((int(e.now[k]), int(a[k])))
            e.step(a)
        ends.append(e.end.float())
        plans += plan
    return torch.cat(ends), plans


def study(net, sources, M, minutes, lr, val, out, seed=1, log=print):
    """Train on lessons, taking the sources in turn. Keeps the averaged weights that play best on `val`."""
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=0.01)
    avg, best, n, mark, start = copy.deepcopy(net), float("inf"), 0, 0.0, time.time()
    while True:
        done = min(1.0, (time.time() - start) / 60 / minutes)
        if done >= mark or done == 1:
            mark += 0.1
            m = float(play(avg, *val, M, sources[0][0]["use"].shape[-1])[0].mean())
            if m < best:
                best = m
                torch.save(avg.state_dict(), out)
            log(f"  {done * minutes:5.1f} min  {n} updates  makespan alone {m:.2f}", flush=True)
        if done == 1:
            break
        for g in opt.param_groups:
            g["lr"] = lr * max(0.03, 1 - done)
        copying, regression, _ = losses(net, *batch(sources[n % len(sources)], M, rng))
        opt.zero_grad()
        (copying + regression).backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        n += 1
        with torch.no_grad():
            for p, q in zip(avg.parameters(), net.parameters()):
                p.lerp_(q, 1 - min(0.995, n / (n + 10)))
    net.load_state_dict(torch.load(out))
    return net
