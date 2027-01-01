"""FutureCNN: one score for every legal (job, machine) and for wait.

Current  the job and its machine at the action, [2R, T], Conv1d
Skip     all machines sliding left over the next T ticks, the job not started
Future   the same, with the job started on its machine
Others   every other waiting job sliding right (it stops at T - length), summed,
         and gated by Skip and by Future
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from fastsched import tile


def j_stride(x):
    """[n, R, T] -> [n, R, T, T]: row s is the job shifted right by s + 1, stopping at T - length."""
    n, R, T = x.shape
    t = torch.arange(T)
    last = T - 1 - ((x > 0).any(1) * t).amax(-1)
    src = t - torch.minimum(t[None] + 1, last[:, None])[..., None]
    y = x[:, None].expand(n, T, R, T).gather(-1, src.clamp(min=0)[:, :, None].expand(n, T, R, T))
    return (y * (src >= 0)[:, :, None]).transpose(1, 2)


def m_stride(x):
    """[n, R, T] -> [n, R, T, T]: row s is the machine shifted left by s + 1."""
    T = x.shape[-1]
    return F.pad(x, (0, T)).unfold(-1, T, 1)[:, :, 1:]


def picture(R, T, out):
    half = (T + 1) // 2
    return nn.Sequential(nn.Conv2d(R, 8, 3, padding=1), nn.ReLU(), nn.Conv2d(8, 8, 3, padding=1, stride=2), nn.ReLU(),
                         nn.Conv2d(8, 4, 1), nn.Flatten(), nn.Linear(4 * half * half, out), nn.ReLU())


class FutureCNN(nn.Module):
    def __init__(self, R=3, T=20, d=32, out=64):
        super().__init__()
        self.inp = nn.Conv1d(2 * R, d, 1)
        self.convs = nn.ModuleList(nn.Conv1d(d, d, 3, padding=k, dilation=k) for k in (1, 2, 4, 8))
        self.now = nn.Sequential(nn.Conv1d(d, 8, 1), nn.Flatten(), nn.Linear(8 * T, out), nn.ReLU())
        self.job, self.machine = picture(R, T, out), picture(R, T, out)
        self.f, self.g = nn.Linear(out, out), nn.Linear(out, out)
        self.head = nn.Sequential(nn.Linear(6 * out + 3 + R, out), nn.ReLU(), nn.Linear(out, out), nn.ReLU(), nn.Linear(out, 1))

    def encode(self, L, U, need=None):
        """One vector per job, [..., J, out]. Jobs never change, so encode them once. `need`: only these."""
        need = torch.ones_like(L, dtype=torch.bool) if need is None else need
        x = tile(U[need], L[need], self.now[2].in_features // 8)
        v = torch.cat([self.job(j_stride(p) / 100.0) for p in x.split(4096)])
        v = torch.relu(self.f(v))
        return torch.zeros(*L.shape, v.shape[-1]).index_put(need.nonzero(as_tuple=True), v)

    def forward(self, e, b, a, code):
        """Scores of actions a[i] in states b[i]; `code` = encode(e.L, e.U)."""
        M, J = e.M, e.J
        idle = a == J * M
        j, m, go = (a // M).clamp(max=J - 1), a % M, (~idle)[:, None, None]
        job, mach = tile(e.U[b, j], e.L[b, j], e.T) * go, e.use[b, m] * go
        h = self.inp(torch.cat([job, mach], 1) / 100.0)
        for c in self.convs:
            h = h + c(torch.relu(h))
        current = self.now(h)
        wait = (~e.placed).float()
        q = code * wait[..., None]
        others = (q.sum(1)[b] - q[b, j] * go[..., 0]) / 30
        each = self.machine(m_stride(e.use.flatten(0, 1)) / 100.0).view(e.B, M, -1)
        skip = each.sum(1)[b]
        future = skip + (self.machine(m_stride(mach + job) / 100.0) - each[b, m]) * go[..., 0]
        work = (e.L[..., None] * e.U * wait[..., None]).sum(1)[b] / 1e4
        facts = torch.cat([idle[:, None].float(), wait.sum(1)[b][:, None] / 100.0,
                           ((e.end - e.now).float() / e.T)[b][:, None], work], 1)
        return self.head(torch.cat([current, others, others * torch.sigmoid(self.g(skip)),
                                    others * torch.sigmoid(self.g(future)), skip, future, facts], 1)).squeeze(-1)


@torch.no_grad()
def scores(net, e, code, size=4096):
    """[B, J*M+1]; illegal actions are never scored and get -1e9."""
    b, a = e.legal().nonzero(as_tuple=True)
    z = torch.full((e.B, e.J * e.M + 1), -1e9)
    for i in range(0, len(b), size):
        z[b[i:i + size], a[i:i + size]] = net(e, b[i:i + size], a[i:i + size], code)
    return z
