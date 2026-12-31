# SJF vs PPO: answers to the analysis questions

Percentages compare mean completion time on the same episodes (lower is better), unless stated otherwise. "Load" is the
work arriving as a share of what the machines can process. Full tables and methods:
[ppo_vs_sjf_analysis.md](ppo_vs_sjf_analysis.md) and [custom_vs_sjf_best_fit.md](custom_vs_sjf_best_fit.md).

## Summary

- **SJF is not the best rule in most scenarios.** It wins when a large backlog must be put in order, and loses when
  filling the machines matters more, at about 70-95% load.
- **PPO beats SJF on equal-length jobs (7-11%)** and slightly on some mixed-length jobs (2-3%). It loses on
  `uniform_gamma` (1.5-13%).
- **PPO is probably held back by its training setup:** a discount that hides late benefits, and episodes too short for
  better packing to pay off.
- **SJF does relatively worse in staggered arrival because of load,** not because fewer tasks are waiting.

## 1. In which scenarios does SJF perform better, and why?

| Scenario | SJF against the other rules |
|---|---|
| All jobs at tick 0 (varied lengths) | best, or within 1% of the best; `best_fit` is 41-42% worse |
| Overloaded (bimodal jobs, rate 1.3) | best of the rules we ran; `best_fit` is 55% worse |
| `uniform_gamma`, 500 jobs (about 100% load) | 34% better than `best_fit`, 1.6% behind `sjf_best_fit` |

**Why:** with a large backlog, each job that runs first delays everyone behind it. Finishing many short jobs early
lowers the average.

**The price:** in `uniform_gamma`, long jobs that need a lot of space wait about 280 ticks on average, against 4 for short
jobs that need little.

## 2. In which scenarios does SJF underperform, and why?

| Scenario | Better policy | Its lead over SJF |
|---|---|---|
| Uniform jobs, 89% load, 2000 jobs | `best_fit` | **32%** (wins 100 of 100 episodes) |
| Same, 1000 jobs | `best_fit` | 14% |
| Bimodal jobs, rate 0.40 | `best_fit` | 18% |
| Equal-length jobs | PPO | 7-11% |

- **It wastes space.** While jobs wait, SJF fills about 73% of the machines and `best_fit` 83-88%. At 70-95% load SJF
  cannot keep up, so its queue keeps growing, and it loses more the longer the run.
- **With equal lengths it has nothing to go on.** Every job is "shortest", so it takes them in arrival order.

## 3. PPO against SJF

| Scenario | PPO vs SJF | Episodes PPO wins |
|---|---|---|
| Equal length | **7-11% better** | 97-100% |
| Mixed length, 1 machine, up to 100 jobs | **2-3% better** | 69-89% |
| Mixed length, 2 machines, 100 jobs | 0.5% worse | 41% |
| Mixed length, 100-job model on 140-300 jobs | 4-10% worse | 0-10% |
| `uniform_gamma`, 100-2000 jobs | 3-13% worse | 1.6% at 500 jobs, 0% at 1000 and 2000 |
| `uniform_gamma`, `vs_sjf` reward, 500 jobs | 1.5% worse | 32% |

### Where PPO wins

- **Equal-length jobs, seed 1000000000005: 21.75 vs 27.50.** In each of the first three rounds PPO found three jobs that fit
  together and filled 97-100% of the machine. SJF ran two per round and filled 65-81%.
- **`uniform_gamma`, seed 1000000000343: 101.9 vs 104.6.** `sjf_best_fit` scored 94.6, so SJF was placing jobs badly here. It
  also beat SJF in all 8 episodes that PPO won.

### Where PPO loses

- **Equal-length jobs, seed 1000000000054: 22.25 vs 21.25.** PPO used up the small jobs early. The big ones left over did not
  fit together and ran alone, filling only 35-40%.
- **`uniform_gamma`, seed 1000000000122: 121.8 vs 101.1.** Better placement had nothing to add here, so moving away from
  "shortest first" probably only cost time.

![PPO's best win and worst loss on equal-length jobs](img/ppo_vs_sjf_schedules.png)

The logs do not store PPO's actions. The equal-length examples were replayed with the trained model; the two `uniform_gamma`
explanations come from comparing the rules, not from PPO's own moves.

### How similar is PPO to SJF?

| Policy | Scenario | Same action as SJF | By chance |
|---|---|---|---|
| **PPO** | equal length, 20 jobs, 100 episodes | **17.8%** | 17.4% |
| **PPO** | equal length, 100 jobs, 4 episodes | **4.1%** | 4.9% |
| `sjf_best_fit` | `uniform_gamma`, 500 jobs | 85% | |
| `tetris_srpt` | `uniform_gamma`, 500 jobs | 43% | |
| `best_fit` | `uniform_gamma`, 500 jobs | 25% | |

**PPO's number for `uniform_gamma` is still missing**, because that model is on the cluster. `paper/compare_actions.py` measures it.

### Conclusions

- With equal lengths, PPO learned its own packing strategy and does not copy SJF.
- On `uniform_gamma` it gives up some of SJF's ordering without packing better: with the old reward, its runs take 2-3%
  longer than SJF's.

## 4. How does the reward help or limit PPO?

The reward each tick is minus the number of jobs in the system.

**What helps:** its sum is exactly minus the total completion time, and PPO gets feedback every tick.

**What limits PPO:**

1. **The discount.** The training commands we have do not set `--gamma`, so PPO used 0.99 per step (to be confirmed on the
   cluster). In our test that rated **25-28% of the truly better actions as not better**; with 0.999 it was 1-3%.
2. **Short training episodes.** Better packing pays off late. Our packing-aware rule `adaptive_fit` is 7% *worse* than
   `sjf_best_fit` at 100 jobs, but 7% better at 500 and 19% better at 2000. PPO trained on 100 jobs, so it had little reason to
   learn this.
3. **Utilization is not rewarded.** The model is never told directly to fill the machines.
4. **A noisy signal.** The reward depends heavily on how busy an episode is. `vs_sjf` removes much of that, and that model was 7%
   better than the old one (one training run each).

**Which cases this explains:** PPO wins on equal-length jobs, where good packing pays off within a short episode. It loses on
long `uniform_gamma` runs, where the benefit comes much later.

### Changes we expect to help, in order

1. Use `--gamma 0.999` and train on 500 jobs.
2. Train at 70-80% load, where there is most to gain.
3. Keep `vs_sjf`, but compare with `sjf_best_fit` or `adaptive_fit` instead of `sjf`.
4. Add a small penalty for idle machine space **while jobs wait**. A plain utilization bonus would not work, because the total
   work is the same for every policy.

These are hypotheses until a model is retrained.

### Completion time or utilization?

Put completion time first and use utilization as a second term. At 70-95% load, better filling improves both. When overloaded
they conflict: on `uniform_gamma` with 500 jobs, `tetris_srpt` finishes 10% sooner than SJF, but its completion time is 13% worse.

## 5. Other insights

- **There is room above SJF.** On `uniform_gamma` with 500 jobs, `adaptive_fit` scores 90.3, against 98.2 for SJF and 99.7 for the best
  PPO, without knowing the future.
- **`uniform_gamma` at rate 0.5 is a hard place to win.** Its load is about 100%. A rate of 0.4 (about 80%) leaves more room.
- **`sjf_best_fit` is a fairer baseline.** It beats plain SJF by about 2% on `uniform_gamma`.
- **Averages hide unfairness.** SJF's longest wait is about 1170 ticks, against 300 for FIFO.
- **PPO does not always carry over to more jobs.** On 140 mixed jobs, the 20-job model beat SJF by 2.7%, while the 100-job model
  was 10.4% worse.

## 6. Which scenarios are harder for SJF and the other methods?

One factor changed at a time, with load close to what the best rule can handle:

| Factor | Harder for SJF | Easier for SJF | Why |
|---|---|---|---|
| Machines | 8: 28% behind the best rule | 1: 5% behind | more ways to combine jobs, which SJF ignores |
| Resources | 2-4: 17-18% behind | 1: about equal | a job must fit in every resource at once |
| Job size | up to 70-100% of a machine: 16-19% behind | up to 30%: ahead of the packing rules | small jobs fit anywhere |
| Job length | similar or equal: 18-23% behind | many short, a few very long: far ahead | SJF needs lengths to differ |
| Arrivals | steady: 18% behind | very bursty: 14% ahead | a burst acts like a batch |

![Difficulty by scenario](img/difficulty_by_scenario.png)

**Where the other methods struggle:**

| Method | Struggles most |
|---|---|
| `best_fit`, `packer` | lengths vary a lot, or everything arrives at once |
| `tetris_srpt` | small jobs, or everything at tick 0 |
| `fifo` | lengths vary a lot |
| `tetris` | almost everywhere, because it starts long jobs first |
| `sjf_best_fit` | the same weakness as SJF at 70-95% load, only slightly milder |
| `adaptive_fit` | short runs, or everything at tick 0 |
| PPO (hypothesis) | many machines (more actions to learn), and setups it was not trained on |

**Likely worst case for SJF:** many machines, several resources, large jobs of similar length, steady arrivals and 75-95% load. These
have not been tested all together.

## Hypothesis: is SJF worse in staggered arrival because fewer tasks are waiting?

**SJF does do relatively worse with staggered arrivals, but the number of waiting tasks is not the main cause.** The note in
brackets says the opposite (worse when all tasks arrive at once); the data do not support that for jobs of varied length.

| Test | Average jobs in system | SJF against `best_fit` |
|---|---|---|
| All at once, 5 jobs | 2.6 | 12% ahead |
| All at once, 50 jobs | 16 | 47% ahead |
| Staggered, 40% load | 2 | 2.5% ahead |
| Staggered, 81% load | 18 | **9% behind** |
| Staggered, 91% load, 2000 jobs | 78 | **20% behind** |
| Staggered, 162% load | 66 | 59% ahead |

![Staggered arrivals against all at once](img/sjf_staggered_vs_batch.png)

- **What holds:** with fewer tasks SJF's lead shrinks, because there is less to reorder.
- **What does not:** fewer tasks alone never made SJF lose. With 16-18 jobs in the system it is far ahead in one case and
  behind in the other, and it also loses with 78.
- **The real cause is load.** At low load any rule works. At about 70-95%, SJF's wasted space makes its queue grow. Above that,
  every rule falls behind and order matters most again, as when all jobs arrive at once.

## Limits

- Each PPO result comes from one training run, so small differences between models could be chance.
- PPO on `uniform_gamma` has not been tested at 70-95% load.
- The discount test measures the reward, not a retrained model.
- The staggered test with 2000 jobs has only 6 episodes, so its margins are wide (20% ± 9).

**Most useful next step:** train PPO at rate 0.4 with 500 jobs and `--gamma 0.999`. That tests the main explanations in question 4.
The command is in [custom_vs_sjf_best_fit.md](custom_vs_sjf_best_fit.md).
