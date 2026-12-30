# When can a custom model beat `sjf_best_fit`?

Follow-up to [ppo_vs_sjf_analysis.md](ppo_vs_sjf_analysis.md). Percentages are mean completion time compared with
`sjf_best_fit` on the same episodes (negative = better); ± is a 95% margin.

## Answer

**With staggered arrivals, about 70-100% load, and runs of at least 500 jobs.** A small custom rule with eight tuned
weights beats `sjf_best_fit` there by 11-54%, and finishes the whole run 3-10% sooner. The gap widens with longer runs, more
machines, more resources and larger jobs. **At 100 jobs per episode, the length PPO was trained on, the gain disappears.**

The rule is a proof that better decisions exist and need no knowledge of the future. It is not a trained PPO model.

## The custom rule

At each decision, score every job and machine that fit and take the highest score. A readable version with rounded weights:

    score = ln(size) + largest demand - 2 * space left on the machine - 0.5 * ln(1 + jobs waiting) * ln(length)

(size = sum of demands; demands and space as fractions of a machine)

- **Short jobs first, more strongly when the queue is long.** With a short queue, filling the machine matters more.
- **Large jobs earlier than SJF would.** They are hard to place, so they are taken while a good gap exists.
- **Tight fit**, as in `best_fit`.

It is built in as **`adaptive_fit`** (rounded weights by default, every weight is an option). Weights tuned for setup A below:

    adaptive_fit:dur=-0.25,size=1.49,left=2.29,imbalance=-0.67,age=0.15,align=-0.59,peak=1.35,queue=0.8

`sjf_best_fit` uses space only to break ties between equally short jobs. This rule accepts a slightly longer job for a much better fit.

**How it was tested.** For each scenario, weights were tuned on 30 training seeds (10-12 in long runs) and tested on 100 other seeds (30-40
in long runs). Tuning used a fast copy of the simulator; 48 schedules from 4 scenarios were replayed in the real engine: every
action was legal and the results were identical.

## On the same 500 `uniform_gamma` episodes as PPO

Weights tuned on a different arrival process at the same load:

| Policy | Completion | Makespan | vs `sjf_best_fit` |
|---|---|---|---|
| **Custom rule** | **87.1** | 1312 | **-9.9% ± 0.3**, better in at least 99% of episodes |
| `adaptive_fit` (rounded weights) | 90.3 | 1306 | -6.6% ± 0.4 |
| `sjf_best_fit` | 96.7 | 1395 | |
| `sjf` | 98.2 | 1401 | +1.6% |
| PPO (`vs_sjf`) | 99.7 | 1406 | +3.2% |
| PPO (old reward) | 106.8 | 1433 | +10.5% |
| `tetris_srpt` | 111.0 | 1262 | +14.8% |

It also lowers the longest wait, from 1233 to 1021 ticks.

## Which scenarios leave room

![Custom rule by scenario](img/custom_rule_vs_sjf_best_fit.png)

| Factor | Little room | Most room | Why |
|---|---|---|---|
| Load | 50%: -1%; all at tick 0: -1% | 70-80%: -19 to -20% | `sjf_best_fit` can't keep up, a better packer can |
| Run length (80% load) | | 500 jobs: -20%; 2000: -54% | its queue keeps growing |
| Machines (250 jobs each) | 1: -12% | 8: -38% | more possible combinations |
| Resources (60% load) | 1: -1% | 4: -17% | a job must fit in every resource |
| Job demand | 1-30%: -1% | 30-70%: -22% | small jobs fit anywhere |
| Job length | all equal: 0%; 80% short: -6% | uniform 1-15: -20% | length and fit must be traded against each other |
| Arrivals | very bursty: -8% | steady: -20% | a burst behaves like a batch |

An exception to "all at tick 0": with equal lengths and demand 15-55%, the rule wins by 15.5% there. `sjf_best_fit` then acts as
`best_fit` and starts large jobs first. PPO already beats SJF in that setting.

**Comparing machine counts needs equal jobs per machine.** With 500 jobs in total the trend is reversed (1 machine -24%, 8 machines
-7%), only because each of the 8 machines then has a short run.

## Recommended scenarios

| Setup | `sjf_best_fit` | Custom rule | Gain |
|---|---|---|---|
| **A. Works with today's code:** `uniform_gamma`, 2 machines, rate 0.4 (81% load), 500 jobs | 55.2 | 45.9 | **-17% ± 1** |
| A with 1000 / 2000 jobs | 84.7 / 133.9 | 60.1 / 76.8 | -29% / -43% |
| **B. Larger gap:** demand 30-70, Poisson, 2 machines, rate 0.4 (80% load), 1000 jobs | 74.3 | 43.4 | **-42% ± 4** |
| **C. Hardest for the rules:** 8 machines, demand 1-100, 80% load, 2000 jobs | 31.3 | 19.5 | -38% ± 4 |

Start with **A**: no new code, and there is a clear target to reach (45.9).

## Why PPO has not found this

Setup A at different episode lengths, with the same custom rule:

| Jobs per episode | 100 | 200 | 500 | 1000 | 2000 |
|---|---|---|---|---|---|
| Custom rule vs `sjf_best_fit` | **+2.4%** | -3.4% | -16.9% | -29.0% | -42.6% |

1. **Training episodes were too short.** At 100 jobs, better packing does not pay back before the episode ends, so PPO is right
   not to learn it. It is then tested on 500-2000 jobs, where it is needed.
2. **The 0.99 discount hides the same effect**, because the benefit of a good fit comes many steps later.
3. **It was trained at about 100% load only**, where there is less to gain than at 70-80%.

These are explanations from the rules and the reward. Only a retrained PPO can confirm them.

## Next steps

1. Train on setup A with 500 jobs and a discount of 0.999. An earlier 500-job run ran out of GPU memory; if that happens again, lower `--envs`
   or `--batch` before lowering `--jobs`.
2. If PPO stays behind, first teach it to imitate the custom rule, then continue with PPO.
3. Judge it against `sjf_best_fit` and the custom rule, not only `sjf`.

```bash
srun --gres=gpu:1 --mem=40G .venv/bin/python -u paper/ppo.py --workload uniform_gamma --rate 0.4 --reward vs_sjf --gamma 0.999 --jobs 500 --machines 2 --steps 20000000 --lr 5e-5 --envs 4 --batch 32 --device cuda --out paper/out/m2/ppo_ugamma_r04_j500_g999.zip
```

```bash
srun --gres=gpu:1 --mem=40G .venv/bin/python -u paper/evaluate.py --ppo paper/out/m2/ppo_ugamma_r04_j500_g999.zip --episodes 100 --policies sjf,sjf_best_fit,adaptive_fit,tetris_srpt --device cuda --out paper/out/m2/eval_ugamma_r04_j500_g999.json
```

## Limits

- The weights are tuned per scenario. One fixed set (the formula above) still wins in most staggered scenarios (-20% at 80% load), but
  loses by 6% when everything arrives at tick 0. It was rounded after seeing the results, so trust the tuned numbers more.
- Runs of 1000-2000 jobs use 30-60 episodes, so margins are wider.
- Machines are identical, and demand is constant while a job runs.
- Scripts and data are in `paper/out/m2/custom_rule/`, which git ignores.
