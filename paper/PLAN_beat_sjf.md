# Plan: a bigger completion-time gap between PPO and sjf

Where we are (packing_mixed, completion reward, 500-5000 seeds):

| model | 20 jobs | 100 jobs | 200 jobs |
|---|---|---|---|
| sjf | 14.32 | 60.2 | 117.1 |
| PPO, 20 slots (5M steps) | **13.98** (-2.4%) | **58.9** (-2.2%) | **113.4** (-3.2%) |
| PPO, 100 slots | | **58.3** (-3.2%) | 121.5 (+3.8%) |

## Why sjf is hard to beat

On one machine that runs one job at a time, shortest-job-first is exactly
optimal for the sum of completion times (Smith's rule). Ours runs 2-3 jobs at
once, so sjf can only lose through packing decisions it makes blindly:

1. **Ties.** Half the jobs last 5 ticks, so sjf often picks among many
   equal-length jobs without looking at demand.
2. **Wasted capacity.** It starts the shortest job even if it leaves a gap that
   a slightly longer job would have filled.
3. **Wide short jobs.** A short job that needs most of the machine blocks
   several narrow jobs.

In the current workload, durations are 1-5 and demand is independent of
duration, so these cases are rare. That limits how much better any policy
can do.

## Phase 0: measure how much room there is (do first)

Without an optimum we can't tell "PPO is weak" from "sjf is almost optimal".

| # | experiment | output |
|---|---|---|
| 0.1 | Exact optimum on small instances (8-10 jobs) by search over the batch: all jobs are known at tick 0. | gap sjf → optimum, in % |
| 0.2 | MCTS with sjf rollouts (`--rollout sjf`; needs a small change: rollout by any built-in policy, PPO as prior) on 20 and 100 jobs. | a better policy that exists; a practical bound |
| 0.3 | Stronger heuristic baselines: **smallest area first** (duration × total demand), and sjf with tetris tie-break. | needed for an honest paper; if one beats PPO, that changes the story |

### Phase 0 results (packing_mixed, completion)

Exact optimum (`paper/optimum.py`, checked: its sjf equals the engine's sjf on
every seed, and no policy beats the optimum):

| jobs | seeds | optimum | sjf | area_first | sjf_tetris | sjf gap to optimum |
|---|---|---|---|---|---|---|
| 6 | 30 | 5.79 | 5.87 | 5.91 | 5.88 | 1.4% |
| 8 | 10 | 6.98 | 7.16 | 7.24 | 7.14 | 2.7% |
| 10 | 500 | 8.13 | 8.54 | 8.50 | 8.60 | **5.1%** |
| 12 | 200 | 9.20 | 9.75 | 9.71 | 9.81 | **6.0%** |

The gap grows with the number of jobs, so at 20+ jobs sjf is likely more than
6% from optimal. PPO (20 slots) is 2.4% better than sjf at 20 jobs, so there is
room left: about half or more of the gap is still unused.

New baselines in the engine (same seeds as the PPO evaluations):

| jobs | sjf | area_first | sjf_tetris | PPO (20 slots, 5M) |
|---|---|---|---|---|
| 20 | 14.32 | 14.31 | 14.50 | **13.98** |
| 100 | 60.21 | 60.04 | 60.90 | **58.9** |
| 200 | 117.05 | 116.35 | 117.98 | **113.4** |

area_first is slightly better than sjf at 100-200 jobs; sjf_tetris is worse.
PPO beats all of them at every size. Not done: 0.2 (MCTS with sjf rollouts).

Decision: if 0.1/0.2 show sjf within ~3% of optimum, PPO is already close to
the limit on this workload. Then go to Phase 2 (workload). Otherwise go to
Phase 1 (model).

## Phase 1: model and training (same workload)

One change per run, each against the current 5M baseline, evaluated on the
same 5000 seeds (20 jobs) and 500 seeds (100, 200 jobs).

| # | change | why | how |
|---|---|---|---|
| 1.1 | 20M steps, lr 5e-5 | training may not have converged | running now |
| 1.2 | Random job count (`--jobs 100 --jobs-min 20`) | fixes tournament loss above the slot count | running now (with 1.1) |
| 1.3 | **Explicit features**: duration ÷ 20, area, and global remaining jobs / remaining work | the network has to read duration from the grid; sjf gets it for free | ~20 lines in `obs_to_net` + network input size |
| 1.4 | **Start from sjf** (behaviour cloning, then PPO) | PPO starts from random and must rediscover sjf first | reuse train.py's BC code in ppo.py (`--bc-teacher sjf`) |
| 1.5 | γ = 1, no reward normalisation | episodes are short and fixed; discounting favours the near term | `--gamma 1 --no-norm-reward` |
| 1.6 | Mask "wait" when a job fits | waiting never helps when every job is already there | env option or mask in policy |
| 1.7 | Bigger model (`--d-model 128`, 3 mixing layers) | more capacity for the pairwise packing decision | flags only |
| 1.8 | MCTS at decision time with the PPO prior + sjf rollouts | improvement by search, as tetris rollouts beat tetris before | after 0.2 |

Expected order of payoff: 1.4 and 1.3 first (cheap and directly aimed at sjf),
then 1.5/1.6, then 1.7. 1.8 is the strongest but uses the simulator at decision
time: report it separately.

## Phase 2: workloads where packing matters more

These aren't tricks to make sjf look bad. Each one is a realistic setting that
sjf's rule ignores. Report every result next to packing_mixed, not instead of
it.

| # | workload | what changes | why sjf is weaker |
|---|---|---|---|
| 2.1 | **Wider duration range** (`dur=5-15, short=1-4`) | fewer ties, long jobs block longer | wrong order costs more |
| 2.2 | **Demand anti-correlated with duration**: short jobs wide (40-70), long jobs narrow (10-30) | needs a generator option (demand range per class) | sjf runs wide short jobs alone, wasting capacity |
| 2.3 | **2 machines with different capacities** (`n=2,caps=100/60`) | which machine matters, not only which job | sjf has no machine choice rule |
| 2.4 | **Online arrivals** (Poisson, load ~0.9) with the mixed profiles | decisions with incomplete information | learned policies can hold capacity for expected arrivals |
| 2.5 | **Unbalanced resources**: one CPU-heavy and one memory-heavy job class | pairing complementary jobs packs far better | sjf ignores which resources a job uses |

For each: (a) heuristics only first, which costs minutes; keep the workload if
sjf is clearly not the best possible (0.1/0.2 on it); (b) then train PPO with
the best Phase 1 settings.

## Protocol (every experiment)

- Train seed block 1, evaluation seeds 10¹²+ (as now; checked automatically).
- 20 jobs: 5000 seeds; tournament sizes 100/140/200/300: 500 seeds.
- Report mean completion ± 95% CI, the **paired** win/loss/tie count against
  sjf, end tick and usage (the trade-off), and training steps and wall time.
- A change counts as an improvement only if the paired difference against the
  previous best is significant (paired t-test or sign test, p < 0.01).
- Keep the sidecar `.json` next to every `.zip`.

## Suggested order

1. 1.1 + 1.2 (running) → evaluate.
2. 0.3 (heuristics, 1 hour) and 0.1 (optimum on 10 jobs, ~1 day of code).
3. 1.4 + 1.3 together as "PPO+" (one training run), then ablate each.
4. 2.2 and 2.5 heuristics-only, to pick a second workload.
5. Train PPO+ on the chosen workload; evaluate at 20-300 jobs.
6. Optional: 1.8 (search) as a separate "with simulator" result.
