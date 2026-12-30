# SJF vs PPO: what the logs show

"Better" means a lower mean completion time unless stated otherwise. Percentages are relative to SJF on the same
episodes; ± is a 95% margin. PPO results are 500 episodes per row (5000 for 20 jobs), heuristic sweeps 100.
Extra experiments run for this report are marked **[new]**.

## Main conclusions

1. **SJF is not the best rule in most scenarios.** It is best, or within about 2% of the best, when a large backlog must
   be ordered: everything arrives at once, or work arrives faster than any rule can process it. At 70-95% load it
   loses clearly, by up to 32%.
2. **The cause is machine filling, not the number of tasks.** With staggered arrivals and jobs waiting, SJF fills about
   73% of the machines; `best_fit` fills 83-88%. Between those loads SJF's backlog grows and `best_fit`'s grows far more slowly.
3. **PPO beats SJF where packing matters and job length does not** (equal lengths: 7-11% better), and by 2-3% in one
   mixed-length setting. It loses on `uniform_gamma` (1.5-13% worse).
4. **SJF gets harder to justify with more machines, 2 or more resources, large jobs and similar lengths** (section 6). It is
   strongest with small jobs, a few very long jobs, or bursts.
5. **The likely largest limit in the reward setup is the discount (0.99 per step), not the reward formula.** It
   scores about a quarter of the truly better actions as "not better". This is measured on the reward, not yet by retraining.

## 1. Where SJF does well, and why

| Scenario | SJF | Best other rule | `best_fit` | PPO |
|---|---|---|---|---|
| Uniform jobs, 1000 at tick 0 | 692.3 | `sjf_best_fit` +0.2% | +42% | not run |
| Uniform jobs, 2000 at tick 0 | 1364.3 | `sjf_tetris` +0.4% | +41% | not run |
| Bimodal, 500 jobs, rate 1.3 (overloaded) | 248.6 | `area_first` +7% | +55% | not run |
| `uniform_gamma`, 500 jobs (load about 100%) | 98.2 | `sjf_best_fit` -1.6% | +34% | +8.7% / +1.5% (`vs_sjf`) |
| `uniform_gamma`, 2000 jobs | 305.5 | `sjf_best_fit` -1.8% | +16% | +12.8% |

With a large backlog, every job ahead delays all jobs behind it, so finishing many short jobs first pays off. The cost
falls on a few jobs: in `uniform_gamma` with 500 jobs, short jobs that need little space wait 4 ticks on average, long
jobs that need a lot wait 280, and the longest wait is about 1170 ticks.

`sjf_best_fit` (same order, better machine choice) beats plain SJF by a small but consistent amount when jobs arrive
over time. It is the fairer baseline.

## 2. Where SJF underperforms, and why

| Scenario | SJF | Better rule | Difference | Episodes won |
|---|---|---|---|---|
| Uniform jobs, rate 0.5, 2000 jobs | 196.7 | `best_fit` | **-32.4% ± 1.4** | 100 of 100 |
| Uniform jobs, rate 0.5, 1000 jobs | 112.8 | `best_fit` | -13.8% ± 1.5 | 94 of 100 |
| Bimodal, rate 0.40 | 27.1 | `best_fit` | -17.8% ± 2.6 | 98 of 100 |
| Bimodal, rate 0.45 | 45.4 | `best_fit` | -16.5% ± 2.0 | 96 of 100 |
| Equal-length jobs, 100 at tick 0, 2 machines | 52.8 | PPO | -7.5% ± 0.3 | 99% of 500 |
| Equal-length jobs, rate 2.0, 2 machines | 29.6 | PPO | -11.2% ± 0.4 | 98% of 500 |

- **It wastes space.** It leaves big jobs for later, and they then fit badly together. At 89% load with 2000 jobs, SJF
  fills 74% of the machines while jobs wait and `best_fit` 85%. SJF's backlog keeps growing, so its loss grows with the
  length of the run (it is 3% ahead of `best_fit` at 500 jobs, then loses by 14% at 1000 and 32% at 2000).
- **With equal lengths it has no information.** Every job is "shortest", so SJF is the same as FIFO (identical in all episodes).

In the first four rows, **the better rule improves completion and utilization together**. The two goals conflict only
when the machines are overloaded or everything arrives at once.

## 3. PPO against SJF

### Where PPO wins and loses

| Scenario | PPO vs SJF | Episodes PPO wins | PPO makespan |
|---|---|---|---|
| Equal length, 1 machine, 20 jobs (5000 episodes) | **-10.1% ± 0.1** | 97% | -5.4% |
| Equal length, 1 machine, 80-200 jobs | **-9%** | 100% | -1.5 to -3.4% |
| Equal length, 2 machines, 100 at tick 0 | **-7.5%** | 99% | +7.5% |
| Equal length, 2 machines, rate 2.0 | **-11.2%** | 98% | -3.4% |
| Mixed length, 1 machine, 20-slot model, 80-200 jobs | **-2.1 to -3.1%** | 80-96% | about 0 |
| Mixed length, 1 machine, 100-slot model, 100 jobs | **-3.3%** | 89% | -2.1% |
| Same 100-slot model, 140-300 jobs | +3.8 to +10.4% | 0-10% | -1.6 to -3.3% |
| Mixed length, 2 machines | +0.5% | 41% | +3.9% |
| `uniform_gamma`, 100 / 500 jobs | +3.4% / +8.7% | not logged / 1.6% | +2.0% / +2.3% |
| `uniform_gamma`, 1000 / 2000 jobs | +12.1% / +12.8% | 0% / 0% | +3.3% / +2.7% |
| `uniform_gamma`, 500 jobs, trained with `vs_sjf` | +1.5% ± 0.3 | 32% | +0.4% |

### Examples

![Best win and worst loss](img/ppo_vs_sjf_schedules.png)

These are real decisions, replayed from the equal-length model (100 episodes) **[new]**.

- **Win, seed 1000000000005 (21.75 vs 27.50).** PPO finds three jobs that fit together in each of the first three
  rounds, filling 97-100%. SJF takes jobs in arrival order, gets two per round and fills 65-81%. Nine jobs finish by
  tick 15 instead of six.
- **Loss, seed 1000000000054 (22.25 vs 21.25).** PPO again packs three small jobs per round, but uses up the small jobs.
  From tick 25 to 40 it has only big ones that do not fit together, so one job runs alone per round (35-40% full).
  SJF happened to pair small jobs with big ones. **PPO's weakness here is the end of the queue.**
- **`uniform_gamma`, seed 1000000000343 (101.9 vs 104.6, PPO's best win).** `sjf_best_fit` gets 94.6, so SJF placed jobs
  badly here. In all 8 episodes PPO wins, `sjf_best_fit` beats SJF too.
- **`uniform_gamma`, seed 1000000000122 (121.8 vs 101.1, PPO's worst loss).** `sjf_best_fit` equals SJF: better
  placement had nothing to add, so departures from "shortest first" were probably pure cost.

For the two `uniform_gamma` seeds the logs hold only totals, so those explanations come from comparing rules, not from
PPO's own moves.

**The `uniform_gamma` loss is steady, not caused by a few bad episodes.** The gap is about 1, 9, 20 and 39 ticks at
100, 500, 1000 and 2000 jobs, and at each of the three larger sizes it is almost equal in quiet and busy episodes. PPO
also needs 2-3% more time to finish. That fits a slightly lower fill rate whose cost adds up over the run.

### How similar are the decisions?

Same job on the same machine, in the same state:

| Model or rule | Scenario | Same action as SJF | By chance |
|---|---|---|---|
| **PPO** | equal length, 20 jobs, 100 episodes | **17.8%** | 17.4% |
| **PPO** | equal length, 100 jobs, 4 episodes | **4.1%** | 4.9% |
| `sjf_best_fit` | `uniform_gamma`, 500 jobs | 85% | |
| `tetris_srpt` | `uniform_gamma`, 500 jobs | 43% | |
| `best_fit` | `uniform_gamma`, 500 jobs | 25% | |

- With equal lengths, **PPO agrees with SJF no more than chance**. It is closer to `tetris` (31%) and has learned its
  own packing order. Agreement does not predict the result of an episode (correlation 0.03).
- These numbers understate similarity a little: jobs started in the same tick count as different if their order differs.
- **PPO's agreement on `uniform_gamma` is not known.** The logs do not store actions and that model is on the cluster.
  `paper/compare_actions.py` measures it (command at the end). The rule rows show how to read the answer: near 85% means
  "SJF with other machine choices"; near 40% means a different strategy.

## 4. The reward

Per tick: minus the number of jobs in the system. Its plain sum is exactly minus the total completion time.

**What it does well.** It is the right target for completion time, and it gives feedback every tick.

**What limits PPO:**

1. **The discount.** The `uniform_gamma` training commands did not set `--gamma`, so the default of 0.99 *per step* applies
   (please confirm on the cluster). A 100-job episode has about 380 steps, and placing a job is a step too, so
   effects beyond about 100 steps barely count. **[new]** We changed one SJF decision, continued with SJF, and
   checked whether the discounted reward recognizes the alternatives that truly lower completion time:

   | Discount per step | Better actions scored as not better, 100 jobs (training size) | 500 jobs |
   |---|---|---|
   | 0.99 (used) | **25-28%** | 42-58% |
   | 0.995 | 11-21% | 25-31% |
   | 0.999 | 1-3% | 2-6% |

2. **Utilization is not in the reward.** The model is never told to fill the machines, although at 70-95% load that is what
   lowers completion time most.
3. **The signal is noisy.** Most of the reward depends on how busy the episode is, not on the decisions. `vs_sjf` subtracts
   SJF's result, and that model was 7% better than the old one (99.7 vs 106.8; better in 483 of 500 episodes). Apart from
   discounting, `vs_sjf` does not change which policy is best; it only makes learning easier. This is one training run each,
   and we have not confirmed that only the reward differed.

**There is room above SJF.** **[new]** In 39% of the SJF decisions we tested (100 jobs), at least one of four
alternatives gave a better result. In 57% of those it was a *longer* job, and in 37% it was waiting. This uses
hindsight, so it is an upper limit.

### Changes we expect to help, in order

| Change | Why | Cost |
|---|---|---|
| 1. `--gamma 0.999`, or discount only when time passes | removes most of the errors above | one flag; learning may be noisier |
| 2. Keep `vs_sjf`, but compare with `sjf_best_fit` | stronger baseline, same benefit | small code change |
| 3. Add a penalty for idle capacity **while jobs wait** | teaches filling directly | needs a weight; try a few |
| 4. Train on mixed loads (rates 0.3-0.8) | the best strategy changes with load | one training option |
| 5. Start by imitating `sjf_best_fit`, then PPO | begins at SJF level instead of below it | medium |

**A plain utilization bonus would not work.** The total work in an episode is the same for every policy, so the
undiscounted sum of "capacity used" is constant. Only idle time while jobs wait, or the finishing time, separates policies.

**Priorities.** Make completion time the main goal and use utilization as a second term. At 70-95% load, both improve
together. When overloaded they conflict: on `uniform_gamma` with 500 jobs, `tetris_srpt` finishes 10% sooner than SJF but has 13%
worse completion time. It is the best existing compromise, and a useful second baseline.

## The hypothesis: does SJF do worse in staggered arrival because fewer tasks are waiting?

**The observation is right, but the explanation is not.** (The note says both that SJF is worse in staggered arrival
and that it is worse when everything arrives at once; we tested the first.)

![Staggered vs all at once](img/sjf_staggered_vs_batch.png)

**[new]** Same job type (length 1-15, demand 1-100, 2 machines), changing one thing at a time:

| Test | Average jobs in system | `best_fit` vs SJF |
|---|---|---|
| All at tick 0, 5 jobs | 2.6 | SJF better by 12% |
| All at tick 0, 50 jobs | 16 | SJF better by 47% |
| All at tick 0, 500 jobs | 144 | SJF better by 56% |
| Staggered, rate 0.2 (40% load) | 2 | SJF better by 2.5% |
| Staggered, rate 0.4 (81% load) | 18 | **SJF worse by 9%** |
| Staggered, rate 0.4, `tetris_srpt` instead | 18 | **SJF worse by 19%** |
| Staggered, rate 0.45, 2000 jobs (91% load) | 78 | **SJF worse by 20%** |
| Staggered, rate 0.8 (162% load) | 66 | SJF better by 59% |

- **Fewer tasks do shrink SJF's advantage** (56% down to 12%), because there is less to reorder. That part holds. But it
  never makes SJF lose.
- **The same queue size gives opposite results:** about 16-18 jobs is +47% at once and -9% staggered. SJF loses even with 78.
- **What decides it is load.** At low load any rule works. At 70-95%, filling the machines decides whether the queue
  keeps growing. Above that the queue grows for every rule, and order matters again, as when all jobs arrive at once.

## 5. Other findings

- **`uniform_gamma` hides the interesting region.** Its load is about 100%, where SJF is strong. Rates of 0.35-0.45
  are where a learned policy could beat SJF on both goals.
- **Model size matters.** On 140 mixed jobs, the 20-slot model is 2.7% better than SJF and the 100-slot model 10.4% worse.
- **Training length matters.** On mixed jobs with 2 machines, an early model was 220% worse than SJF (4 episodes never
  finished); after 20M steps it was 0.5% worse.
- **Mean completion hides unfairness.** SJF's longest wait is about 1170 ticks against 300 for FIFO (`uniform_gamma`, 500
  jobs). Report the 95th percentile or maximum wait too.

## 6. Which scenarios are harder for SJF, and for the other rules?

**[new]** We changed one factor at a time from a base scenario (2 machines, 2 resources, length 1-15, demand 1-100, steady
arrivals, 300 jobs per machine; 16 episodes, fewer with 4 and 8 machines). To stress every scenario equally, jobs arrive
at 95% of what the best rule can process there. All jobs at tick 0 and two other loads were run too.

![Difficulty by scenario](img/difficulty_by_scenario.png)

### SJF

| Factor | Harder for SJF | Easier for SJF | Why |
|---|---|---|---|
| **Machines** | 8 machines: 28% behind the best rule | 1 machine: 5% behind | more machines give more ways to combine jobs, and SJF uses none of them |
| **Resources** | 2 to 4: 17-18% behind | 1: about equal | a job must fit in every resource at once, so careless choices waste more |
| **Job size** | up to 70-100% of a machine: 16-19% behind | up to 30%: SJF beats every packing rule | small jobs fit anywhere, so there is little to gain from packing (`sjf_best_fit` ties) |
| **Job length** | similar or equal lengths: 18-23% behind | a few very long jobs among many short: SJF far ahead | SJF only helps when lengths differ a lot |
| **Arrivals** | steady: 18% behind | very bursty: SJF ahead by 14% | a burst is like a batch, where order matters most |
| **Unequal machines** | | no clear effect | |

**Expected worst case for SJF:** many machines, several resources, large jobs of similar length, steady arrivals, load around
75-95%. We tested these factors one at a time, not all together.

### The other rules

| Rule | Struggles most when | How bad (vs SJF) |
|---|---|---|
| `sjf_best_fit` | equal lengths, all at tick 0 | +8%, its worst case; the most reliable rule here |
| `tetris_srpt` | small jobs, or all at tick 0 | +119% (small jobs, overloaded), +125% (a few very long jobs, at tick 0) |
| `best_fit`, `packer` | lengths vary a lot; all at tick 0; bursts | +120% with a few very long jobs, +34 to +75% at tick 0 with ordinary lengths |
| `area_first` | equal lengths, staggered | +117% at 95% load: big jobs keep being put off, and fill drops to 69% |
| `fifo` | lengths vary a lot | +142% at 95% load |
| `tetris` | almost everywhere; worst with a few very long jobs | +389% at 95% load: it starts long jobs first |

- **No rule wins everywhere.** Rules that order by length fail when packing matters, and packing rules fail when lengths differ.
- **Adding resources hurts every rule.** Even the best one fills 97% of the machines with 1 resource, 88% with 2 and 72% with 4.
- **Large jobs do the same:** at 40-70% demand no rule fills more than 69%, because two jobs often cannot share a machine.

### PPO (hypotheses, not tested)

- **Most promising:** many machines, 2 or more resources, large jobs of similar length, 75-95% load. SJF leaves the most
  room there, and PPO's existing wins are on equal-length jobs.
- **Probably hard:** a few very long jobs among many short ones, because SJF is already close to the best rule.
- **More machines may be harder to learn:** there is one action per job and machine. On mixed jobs PPO went from 3.3% better than
  SJF with 1 machine to 0.5% worse with 2.
- **A model only fits the setup it was trained on.** Other numbers of machines or resources need a new model.

## Limits

- Each PPO setting is one training run, so differences between models may partly be chance.
- PPO was never tested at 70-95% load, or on uniform jobs all at tick 0.
- The discount test measures the reward, not training. Only a retrained model can show the gain.
- In the 2000-job sweep there are only 6 episodes per point, so its margins are wide.

## Next runs (on the cluster)

`paper/compare_actions.py` is new, so it has to be pushed and pulled there first.

Decision agreement for `uniform_gamma` (repeat with the `vs_sjf` model):

```bash
srun --gres=gpu:1 .venv/bin/python paper/compare_actions.py --ppo paper/out/m2/ppo_ugamma_j100.zip --jobs 500 --episodes 50 --device cuda --decisions --out paper/out/m2/actions_ugamma_j500.json
```

Retraining with only the discount changed:

```bash
srun --gres=gpu:1 .venv/bin/python paper/ppo.py --workload uniform_gamma --reward vs_sjf --gamma 0.999 --jobs 100 --machines 2 --steps 10000000 --lr 5e-5 --envs 16 --batch 32 --device cuda --out paper/out/m2/ppo_ugamma_vs_sjf_g999_j100.zip
```
