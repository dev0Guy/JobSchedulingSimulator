# Overview: model, PPO and workloads

## The problem
Jobs wait to be placed on a machine. Each job needs some amount of 2
resources (e.g. CPU and memory) for a number of ticks. At every step the
scheduler either **places one waiting job on a machine** or **waits one tick**.

- Action = `job · M + machine`, plus one last action for "wait".
- Illegal actions (job does not fit) are masked; "wait" is always allowed.

## Workloads

| Workload | Jobs | Durations | Demand per resource | Reward (goal) |
|---|---|---|---|---|
| `deeprm` (default) | Poisson arrivals, 20 jobs | 80% short (3), 20% long (10–15) | one dominant resource | slowdown (finish short jobs fast) |
| `packing` | all at tick 0 | all 5 ticks | 10–70% | makespan (finish everything soon) |
| `packing_small` | all at tick 0 | all 5 ticks | 15–55% (~3 jobs per round) | makespan |

- **Slowdown reward:** −Σ 1/duration over waiting and running jobs, per tick.
- **Makespan reward:** −1 per tick until all jobs are done.
- **Completion reward** (`--reward completion` in train.py, ppo.py, and
  evaluate.py for heuristics): −(jobs waiting + running) per tick, so the
  return is −Σ over jobs of (completion tick − arrival tick). Works with any
  workload; evaluate.py reports the mean per job in the `completion` column.
- `packing_small` is where greedy packing (tetris) is furthest from optimal,
  so it is where a learned policy can beat it.
- `--jobs N` changes the number of jobs (= job slots the model sees).

## The model: PointerNet
One network, used by both training methods:

1. **Grid encoder (CNN).** Each job and each machine is a grid
   `resources × time` (demand or free capacity over the next 20 ticks).
   A shared CNN turns each grid into a vector: optional 1×3 convolutions
   along time, then a 1×3 max pool and a 1×3 average pool (padding 1, so
   the length stays 20) stacked next to the features, then a filter over
   the whole time row, then an MLP. 64 channels by default (`--channels`,
   `--no-pool`). Job scalars (wait, age) are added.
2. **Mixing.** Jobs and machines see each other: a transformer layer
   (ptr default) or DeepSets blocks (PPO default: each item gets the mean of
   all items).
3. **Pointer heads.** A score for every (job, machine) pair plus a "wait"
   score → a probability over all actions. A **value head** estimates the
   return.

Because it scores pairs instead of having a fixed output layer, the same
weights work for any number of jobs and machines (trained on 10, run on 100).

## Training method 1: ptr (AlphaZero style)
1. **Warm start:** copy a heuristic (sjf, or tetris on packing).
2. **Self-play:** play episodes with MCTS; train the policy to match the
   search's visit counts and the value head to match the returns.
3. **Gating:** keep a new network only if it beats the best one so far.

## Training method 2: PPO
MaskablePPO (sb3-contrib) with the PointerNet as both actor (policy) and
critic (value). It plays many episodes, and increases the probability of
actions that led to better-than-expected returns. Rewards are normalized.
No search, no teacher.

## Evaluation
`paper/evaluate.py` runs every policy on the same 50+ seeds (never used in
training) and reports slowdown, makespan, reward, etc.

| Policy | How it decides |
|---|---|
| heuristics (fifo, sjf, tetris, best_fit, …) | a fixed rule |
| `ptr`, `ppo` | one network pass |
| `ppo_tour10` | PPO trained on 10 jobs, run on more: groups of 10 compete (tournament) |
| `ptr+mctsN` | N look-ahead simulations per decision, scored by the value head |
| `ptr+mctsN+tetris` | same, but each look-ahead is finished by tetris and scored by the real makespan (`--rollout tetris`) |

## Main results

| Setup | Result |
|---|---|
| deeprm, 20 jobs, PPO vs sjf | slowdown 1.30 vs 1.51 (PPO better) |
| packing, 20 jobs, PPO vs tetris | makespan 48.3 vs 48.8 (optimum 48.1) |
| packing_small, 10 → 100 jobs, PPO tournament vs tetris | 199.6 vs 194.8 (tetris better) |
| packing_small, 10 → 100 jobs, ptr+mcts64+tetris vs tetris | **191.25 vs 195.25** (16 wins, 0 losses) |

Search with tetris rollouts uses a copy of the simulator at decision time.
That is fair in packing workloads (all jobs known at tick 0), but not with
Poisson arrivals, where the search would see future arrivals.
