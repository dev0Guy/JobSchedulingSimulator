"""Simulation-guided beam search (Choo et al. 2022) for one workload.

Holds `beta` unfinished schedules. For each, the network proposes `gamma`
actions; every one is finished once with longest job first; the best `beta`
different schedules go on. Without a network, every legal action is tried.
Needs all jobs in advance, as here at tick 0.
"""
import numpy as np
import torch

from net import scores
from fastsched import Env, finish, priority

_g = torch.Generator().manual_seed(0)
_MARKS = torch.randint(1, 2**40, (20000,), generator=_g)


@torch.no_grad()
def search(L, U, M, T, net=None, beta=5, gamma=6) -> float:
    e = Env(L[None], U[None], M, T)
    e.skip()
    pri = priority(e.L, e.U)
    best = float(finish(e, pri))
    code = None if net is None else net.encode(e.L, e.U)
    while e.B:
        if net is None:
            b, a = e.legal().nonzero(as_tuple=True)
            s = pri[0][(a // M).clamp(max=e.J - 1)] * (a < e.J * M)
        else:
            top = scores(net, e, code.expand(e.B, -1, -1)).topk(gamma, 1)
            ok = top.values > -1e8
            b, a, s = ok.nonzero()[:, 0], top.indices[ok], top.values[ok]
        x = e.pick(b)
        x.step(a)
        y = finish(x, pri)
        best = min(best, float(y.min()))
        flat = torch.cat([x.placed.long(), x.use.flatten(1), x.now[:, None]], 1)
        mark = (flat * _MARKS[:flat.shape[1]]).sum(1)
        seen, keep = set(), []
        for i in np.lexsort((-s.numpy(), y.numpy())):          # best makespan, then best score
            if int(mark[i]) not in seen:
                seen.add(int(mark[i]))
                keep.append(int(i))
            if len(keep) == beta:
                break
        e = x.pick(torch.tensor(keep))
        e = e.pick((~e.placed.all(1)).nonzero()[:, 0])
    return best
