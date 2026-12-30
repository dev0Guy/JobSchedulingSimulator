"""Train a MaskablePPO baseline (sb3-contrib) on the same environment as train.py.

    zig build lib
    PYTHONPATH=python:paper python paper/ppo.py --steps 2000000 --out paper/out/ppo.zip
    PYTHONPATH=python:paper python paper/evaluate.py paper/out/ptr.pt --ppo paper/out/ppo.zip

Same env (--workload), same reward (slowdown or makespan, scaled by 1/--reward-scale), and the
same max_ticks cut-off penalty as train.py. Illegal actions are masked through
env.action_masks(). The policy is the pointer net itself (PtrPolicy: same
PointerNet as train.py, its logits as the action distribution and its value
head as the critic), so ptr vs PPO compares training algorithms, not
architectures. `--policy cnn3` swaps in the three-stage CNN (Cnn3Net) and
`--policy mlp` uses sb3's flat MultiInputPolicy instead.
Rewards are normalized by a running return std (VecNormalize).

Training episodes use seeds from the --seed block (seed·10⁶ + 0, 1, ...),
which never reach the evaluation seeds; a sidecar <out>.json records it so
evaluate.py can check.
"""

from __future__ import annotations

import argparse
import ctypes as C
import hashlib
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from sb3_contrib.common.maskable.distributions import MaskableCategoricalDistribution
from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy

from ptrmcts import REWARDS, TRAIN_SEED_BLOCK, WORKLOADS, with_reward, Cnn3Net, PointerNet, env_config, with_jobs, with_machines, with_rate, with_dur_mean, train_seed_range, truncation_penalty, atomic_write, ppo_meta_path
from sched_env import SchedEnv, _lib


def obs_to_net(obs: dict) -> tuple:
    """Batched SchedEnv observation tensors -> PointerNet inputs (as featurize)."""
    B, J = obs["jobs"].shape[:2]
    jobs = torch.cat([obs["jobs"].reshape(B, J, -1), obs["wait"][..., None], obs["age"][..., None],
                      obs["valid"][..., None]], -1)
    mach = obs["machines"].reshape(B, obs["machines"].shape[1], -1)
    return jobs, mach, obs["valid"] > 0.5


class PtrPolicy(MaskableActorCriticPolicy):
    """MaskablePPO policy whose actor and critic are one network: PointerNet,
    or Cnn3Net if ptr_kw has net="cnn3"."""

    def __init__(self, *args, ptr_kw: dict | None = None, **kw):
        self.ptr_kw = ptr_kw or {}
        super().__init__(*args, **kw)

    def _build(self, lr_schedule) -> None:
        n_res, n_ticks = self.observation_space["jobs"].shape[1:]
        kw = dict(self.ptr_kw)
        net = {"ptr": PointerNet, "cnn3": Cnn3Net}[kw.pop("net", "ptr")]
        self.ptr = net(n_res, n_ticks, **kw)
        self.action_dist = MaskableCategoricalDistribution(int(self.action_space.n))
        self.optimizer = self.optimizer_class(self.ptr.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)

    def _get_constructor_parameters(self):
        return {**super()._get_constructor_parameters(), "ptr_kw": self.ptr_kw}

    def _run(self, obs):
        jobs, mach, valid = obs_to_net(obs)
        mask = torch.ones(jobs.shape[0], int(self.action_space.n), dtype=torch.bool, device=jobs.device)
        return self.ptr(jobs, mach, valid, mask)  # masking is applied by the distribution

    def _dist(self, logits, action_masks):
        # float64: with ~1000 actions, float32 softmax can miss torch's simplex
        # check (|sum - 1| < 1e-6) by rounding alone; NaNs still fail it.
        d = self.action_dist.proba_distribution(action_logits=logits.double())
        if action_masks is not None:
            d.apply_masking(action_masks)
        return d

    def forward(self, obs, deterministic=False, action_masks=None):
        logits, v = self._run(obs)
        d = self._dist(logits, action_masks)
        a = d.get_actions(deterministic=deterministic)
        return a, v[:, None], d.log_prob(a)

    def evaluate_actions(self, obs, actions, action_masks=None):
        logits, v = self._run(obs)
        d = self._dist(logits, action_masks)
        return v[:, None], d.log_prob(actions), d.entropy()

    def get_distribution(self, obs, action_masks=None):
        return self._dist(self._run(obs)[0], action_masks)

    def predict_values(self, obs):
        return self._run(obs)[1][:, None]


def reward_curve(env: SchedEnv, policy: str, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Play one episode with a built-in policy: the tick after every step and
    the reward collected up to it. Skips building observations (faster than env.step)."""
    env.reset(seed=seed)
    lib, h, res, name = env._lib, env._h, _lib.SimStep(), policy.encode()
    ticks, total = [lib.sim_now(h)], [0.0]
    while not (res.terminated or res.truncated):
        if lib.sim_step(h, lib.sim_policy_action(h, name), C.byref(res)) != 0:
            raise RuntimeError(f"baseline {policy!r} could not step")
        ticks.append(lib.sim_now(h))
        total.append(total[-1] + res.reward)
    # placements do not move the clock: keep the last total of every tick
    t, c = np.array(ticks), np.array(total)
    last = np.append(t[1:] != t[:-1], True)
    return t[last], c[last]


class TrainEnv(gym.Wrapper):
    """Seeds each episode from the training block, scales the reward and adds
    the cut-off penalty on truncation (training signal only).

    baseline (a built-in policy, e.g. "sjf"): the reward becomes how much
    better than the baseline we do on the same episode, tick by tick,

        r_t - r_t(baseline)

    With the completion reward that is (jobs in the system under sjf) - (jobs
    in the system now), and an episode sums to sjf's total completion time
    minus ours: positive = better than sjf. What the baseline still had to pay
    after our last step is added to that step. The last step's info has
    `vs_baseline`, that sum divided by the baseline's total (0.05 = 5% better)."""

    def __init__(self, env_kw: dict, seeds: range, offset: int, stride: int, scale: float, trunc_penalty: float,
                 baseline: str | None = None):
        super().__init__(SchedEnv(**env_kw))
        self.seeds, self.k, self.stride = seeds, offset, stride
        self.scale, self.trunc_penalty = scale, trunc_penalty
        self.baseline = baseline
        self.base_env = SchedEnv(**env_kw) if baseline else None

    def reset(self, *, seed=None, options=None):
        s = self.seeds[self.k % len(self.seeds)]
        self.k += self.stride
        out = self.env.reset(seed=s, options=options)
        if self.baseline:
            self.curve = reward_curve(self.base_env, self.baseline, s)
            self.paid = self.gain = 0.0  # baseline reward already subtracted; sum of our differences
        return out

    def step(self, action):
        obs, r, term, trunc, info = self.env.step(int(action))
        if trunc and not term and self.trunc_penalty:
            r += truncation_penalty(self.env, self.trunc_penalty)
        if self.baseline:
            ticks, total = self.curve
            now = self.env._lib.sim_now(self.env._h)
            due = total[-1] if term or trunc else float(np.interp(now, ticks, total))
            r -= due - self.paid
            self.paid = due
            self.gain += r
            if term or trunc:
                info["vs_baseline"] = self.gain / max(abs(total[-1]), 1.0)
        return obs, r / self.scale, term, trunc, info

    def action_masks(self):
        return self.env.action_masks()


def log_vs_baseline(name: str):
    """Callback: prints `vs_<name>_pct`, the mean % better (+) or worse (-) than
    the baseline over the last 100 training episodes (sampled actions, so
    usually a bit below what evaluate.py's greedy policy gets)."""
    from collections import deque

    from stable_baselines3.common.callbacks import BaseCallback

    class Log(BaseCallback):
        def __init__(self):
            super().__init__()
            self.last = deque(maxlen=100)

        def _on_step(self) -> bool:
            self.last.extend(100 * i["vs_baseline"] for i in self.locals["infos"] if "vs_baseline" in i)
            if self.last:
                self.logger.record(f"rollout/vs_{name}_pct", float(np.mean(self.last)))
            return True

    return Log()


def save_model(model, out: Path, meta: dict) -> None:
    """Each file is written whole (temp file + rename). Two files cannot be
    replaced in one step, so the sidecar records the model's checksum and
    read_ppo_meta refuses a pair that does not match."""
    out.parent.mkdir(parents=True, exist_ok=True)

    def write(tmp):
        model.save(tmp)
        meta["sha256"] = hashlib.sha256(Path(tmp).read_bytes()).hexdigest()

    atomic_write(out, write)
    atomic_write(ppo_meta_path(out), lambda p: Path(p).write_text(json.dumps(meta, indent=1)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=int, default=5_000_000, help="total environment steps")
    ap.add_argument("--envs", type=int, default=8, help="parallel environments")
    ap.add_argument("--n-steps", type=int, default=2048, help="rollout length per env per update")
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--gae-lambda", type=float, default=0.98)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--ent-coef", type=float, default=0.001, help="small: up to J·M+1 actions")
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--max-grad-norm", type=float, default=0.5)
    ap.add_argument("--no-norm-reward", action="store_true", help="disable VecNormalize reward scaling")
    ap.add_argument("--policy", choices=["ptr", "cnn3", "mlp"], default="ptr",
                    help="ptr: pointer net; cnn3: three-stage CNN with leftover-space input (fixed sizes: "
                         "--d-model, --layers, --mixer, --conv-layers, --channels, --no-pool do not apply); mlp: sb3's flat MLP")
    ap.add_argument("--d-model", type=int, default=64)
    ap.add_argument("--layers", type=int, default=2, help="mixing blocks (DeepSets or transformer layers)")
    ap.add_argument("--mixer", choices=["deepsets", "transformer"], default="deepsets",
                    help="how jobs/machines see each other; pointer heads are the same either way")
    ap.add_argument("--conv-layers", type=int, default=3, help="extra 1x3 conv layers in the grid encoder")
    ap.add_argument("--channels", type=int, default=64, help="filters per conv layer of the grid encoder")
    ap.add_argument("--no-pool", action="store_true", help="no 1x3 max/avg pools in the grid encoder")
    ap.add_argument("--reward", choices=[*REWARDS, "vs_sjf"], default=None,
                    help="override the workload's reward; completion = minus the sum of (completion - arrival) over jobs; "
                         "vs_sjf = completion compared to sjf on the same episode (positive = better than sjf)")
    ap.add_argument("--net", default="256,256", help="--policy mlp: hidden sizes")
    ap.add_argument("--reward-scale", type=float, default=10.0)
    ap.add_argument("--trunc-penalty", type=float, default=1.0)
    ap.add_argument("--workload", choices=list(WORKLOADS), default="deeprm",
                    help="deeprm: Poisson arrivals, slowdown reward; packing: equal-length jobs all at tick 0, makespan reward; packing_small: same, demand 15-55%%; packing_mixed: packing_small with half the jobs 1-4 ticks; online_fixed: packing_small jobs (5 ticks) arriving by Poisson, completion reward; bimodal: DeepRM jobs (80%% short, one dominant resource) all at tick 0, completion reward; bimodal_online: same jobs arriving by Poisson; bimodal_uniform(_online): duration Normal(7,3) in 1-15, demand per resource ~ mode 30 or 70 + Normal(0,10), 1-100; uniform_demand(_online): same durations, demand uniform 1-100")
    ap.add_argument("--psplib", default=None)
    ap.add_argument("--jobs", type=int, default=None,
                    help="jobs per episode (= job slots); evaluate on more with evaluate.py --jobs (tournament)")
    ap.add_argument("--jobs-min", type=int, default=None,
                    help="random job count per episode, uniform in jobs-min..jobs (batch workloads); slots stay --jobs")
    ap.add_argument("--machines", type=int, default=None, help="number of machines (default: the workload's, 1)")
    ap.add_argument("--rate", type=float, default=None, help="Poisson workloads: arrivals per tick")
    ap.add_argument("--dur-mean", type=float, default=None, help="bimodal_uniform*: mean job duration (normal, sd 3, clamped 1-15; default 7)")
    ap.add_argument("--seed", type=int, default=1, help="training seed block (seed·10⁶ ...)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="paper/out/ppo.zip")
    args = ap.parse_args()

    from sb3_contrib import MaskablePPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    env_kw = with_reward(with_rate(with_machines(with_jobs(env_config(args.psplib, args.workload), args.jobs, args.jobs_min), args.machines), args.rate),
                         "completion" if args.reward == "vs_sjf" else args.reward)
    baseline = "sjf" if args.reward == "vs_sjf" else None
    env_kw = with_dur_mean(env_kw, args.dur_mean)
    seeds = train_seed_range(args.seed, TRAIN_SEED_BLOCK)
    venv = DummyVecEnv([
        (lambda i=i: TrainEnv(env_kw, seeds, i, args.envs, args.reward_scale, args.trunc_penalty, baseline))
        for i in range(args.envs)])
    if not args.no_norm_reward:  # scale rewards by the running std of the discounted return
        venv = VecNormalize(venv, norm_obs=False, norm_reward=True, gamma=args.gamma)
    if args.policy in ("ptr", "cnn3"):
        import ppo  # pickle the class as ppo.PtrPolicy, not __main__.PtrPolicy, so evaluate.py can load it
        policy, pkw = ppo.PtrPolicy, {"ptr_kw": {"net": "cnn3"} if args.policy == "cnn3" else {"d": args.d_model, "layers": args.layers,
                                                "mixer": args.mixer, "conv_layers": args.conv_layers,
                                                "channels": args.channels, "pool": not args.no_pool}}
    else:
        hidden = [int(x) for x in args.net.split(",") if x]
        policy, pkw = "MultiInputPolicy", {"net_arch": {"pi": hidden, "vf": hidden}}
    model = MaskablePPO(
        policy, venv, learning_rate=args.lr, n_steps=args.n_steps, batch_size=args.batch,
        n_epochs=args.epochs, gamma=args.gamma, gae_lambda=args.gae_lambda, clip_range=args.clip,
        ent_coef=args.ent_coef, vf_coef=args.vf_coef, max_grad_norm=args.max_grad_norm,
        policy_kwargs=pkw, seed=args.seed, device=args.device, verbose=1)
    model.learn(total_timesteps=args.steps, callback=log_vs_baseline(baseline) if baseline else None)
    out = Path(args.out)
    if not out.suffix:
        out = out.with_suffix(".zip")
    save_model(model, out, {"env": env_kw, "args": vars(args), "seeds": [seeds.start, seeds.stop]})
    print("saved", out)


if __name__ == "__main__":
    main()
