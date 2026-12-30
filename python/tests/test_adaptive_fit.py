"""adaptive_fit against a plain Python version of its formula."""
import numpy as np
import pytest
from sched_env import SchedEnv

NAMES = ("dur", "queue", "size", "peak", "left", "imbalance", "align", "age")
DEFAULT = dict(dur=0, queue=0.5, size=1, peak=1, left=2, imbalance=0, align=0, age=0)


def scores(env, w):
    """{action: score} of every placement that fits (constant demand)."""
    s, M, cap = env.raw(), env.dims.n_machines, env.capacity().astype(float)
    n, out = s["valid"].sum(), {}
    for a in np.flatnonzero(env.action_masks()[:-1]):
        i, m = divmod(int(a), M)
        d, q, free = float(s["duration"][i]), s["jobs"][i][:, 0] / cap[m], s["free"][m][:, 0] / cap[m]
        after = free - q
        out[int(a)] = (w["size"] * np.log(q.sum()) + w["peak"] * q.max() - w["left"] * after.sum()
                       - w["imbalance"] * (after.max() - after.min()) + w["align"] * (free * q).sum()
                       + w["age"] * np.log(1 + (s["now"] - s["arrival"][i]) / d)
                       - (w["dur"] + w["queue"] * np.log(1 + n)) * np.log(d))
    return out


@pytest.mark.parametrize("k", range(4))
def test_picks_the_best_score(k):
    w = DEFAULT if k == 0 else dict(zip(NAMES, np.random.default_rng(k).normal(size=8).round(3).tolist()))
    spec = "adaptive_fit" if k == 0 else "adaptive_fit:" + ",".join(f"{n}={v}" for n, v in w.items())
    env = SchedEnv(machines=f"random:n={1 + k},caps=100,dur=1-15,demand=1-100", jobs=f"poisson:n=60,rate={0.3 * (1 + k)}",
                   n_res=2, n_ticks=20, max_jobs=60, reward="neg_in_system", max_ticks=5000)
    env.reset(seed=k)
    done, placed = False, 0
    while not done:
        a, sc = env.policy_action(spec), scores(env, w)
        if sc:
            assert sc[a] >= max(sc.values()) - 1e-4  # the engine uses f32
            placed += 1
        else:
            assert a == env.action_space.n - 1
        _, _, term, trunc, _ = env.step(a)
        done = term or trunc
    assert placed == 60
