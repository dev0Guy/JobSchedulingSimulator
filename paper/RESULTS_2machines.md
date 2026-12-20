# Two machines: PPO against the heuristics

Three experiments, each with 2 identical machines and 100 jobs per episode. PPO
was trained with the completion reward, then compared with the heuristics on the
same 500 evaluation seeds. The seeds were never used in training, and every
policy saw exactly the same jobs (checked by `evaluate.py`).

Graph: `paper/out/m2/m2_bars.png`, drawn by `paper/out/m2/bars_m2.py` from the
three `eval_*.json` files in `paper/out/m2/`.

## Setup

| | Experiment 1 | Experiment 2 | Experiment 3 |
|---|---|---|---|
| Workload | `packing_small` | `packing_mixed` | `online_fixed` |
| Job length | all 5 ticks | half 5 ticks, half 1-4 ticks | all 5 ticks |
| Arrivals | all at tick 0 | all at tick 0 | random (Poisson), 2 jobs/tick |
| Demand per resource | 15-55 of 100 | 15-55 of 100 | 15-55 of 100 |

What is the same in all three:

- **Machines:** 2 machines, each with 2 resources of capacity 100.
- **Reward:** the completion reward, minus the jobs waiting or running on each
  tick. Over an episode this adds up to minus the sum of all jobs' completion
  times.
- **PPO training:** 5M steps, 16 environments, `--gamma 0.999`,
  learning rate 1e-4. Experiments 1 and 2 used 20-100 jobs per episode
  (`--jobs-min 20`); experiment 3 always used 100 jobs.

## Metrics

All are computed per episode, then averaged over the 500 seeds, with a 95%
confidence interval.

- **Completion time:** for each job, the tick it finishes minus the tick it
  arrived (wait + duration), averaged over the episode's jobs. Lower is better.
  It is what PPO is trained to lower.
- **Wait time:** the tick a job starts minus the tick it arrived. With all jobs
  5 ticks long it is exactly the completion time minus 5.
- **End tick (makespan):** the tick the last job finishes. Lower is better.
- **Machine usage:** total work of all jobs divided by all the capacity until
  the end tick:

  ```
  usage = Σ_jobs Σ_resources Σ_ticks demand / (machines × resources × 100 × end tick)
  ```

  It is one number per episode, not per job. The work is fixed by the seed and
  is the same for every policy, so usage only reflects the end tick: finishing
  sooner means higher usage. It can never exceed 100%.

## Results

Mean over 500 seeds; the best value in each row is in bold.

### Experiment 1: equal lengths, all at tick 0

| Policy | Completion | Wait | End tick | Usage |
|---|---|---|---|---|
| ppo | **48.9** | **43.9** | 113.7 | 77.1% |
| area_first | 49.6 | 44.6 | 113.6 | 77.2% |
| random | 52.1 | 47.1 | 107.1 | 81.8% |
| sjf = fifo | 52.8 | 47.8 | 105.8 | 82.9% |
| tetris | 55.4 | 50.4 | 98.6 | **88.9%** |
| packer | 55.4 | 50.4 | **98.5** | **88.9%** |
| best_fit | 57.5 | 52.5 | 101.8 | 86.1% |

### Experiment 2: mixed lengths, all at tick 0

| Policy | Completion | Wait | End tick | Usage |
|---|---|---|---|---|
| ppo | 99.4 | 95.6 | 175.2 | 61.6% |
| area_first | **31.0** | **27.2** | 84.1 | 78.2% |
| sjf | 31.1 | 27.3 | 79.6 | 82.6% |
| random | 37.6 | 33.9 | 80.8 | 81.4% |
| fifo | 38.4 | 34.6 | 79.3 | 82.8% |
| packer | 41.0 | 37.2 | 74.8 | 87.9% |
| best_fit | 41.9 | 38.2 | 76.0 | 86.5% |
| tetris | 47.1 | 43.3 | **74.5** | **88.2%** |

### Experiment 2, retrained: PPO with 20M training steps

Same workload and seeds as above, so every heuristic has the same numbers;
only the PPO model is new (`eval_m2_mixed_j100_20m.json`).

| Policy | Completion | Wait | End tick | Usage |
|---|---|---|---|---|
| ppo (20M) | 31.2 | 27.5 | 82.7 | 79.5% |
| area_first | **31.0** | **27.2** | 84.1 | 78.2% |
| sjf | 31.1 | 27.3 | 79.6 | 82.6% |

### Experiment 3: equal lengths, random arrivals

| Policy | Completion | Wait | End tick | Usage |
|---|---|---|---|---|
| ppo | **26.3** | **21.3** | 103.3 | 84.9% |
| area_first | 28.2 | 23.2 | 113.9 | 76.9% |
| random | 28.9 | 23.9 | 108.5 | 80.8% |
| sjf = fifo | 29.6 | 24.6 | 106.9 | 81.9% |
| packer | 32.0 | 27.0 | **101.5** | **86.4%** |
| tetris | 32.2 | 27.2 | 101.6 | 86.2% |
| best_fit | 33.3 | 28.3 | 103.3 | 84.8% |

## What the results mean

**Experiment 1: PPO is best on completion time, by trading off the end tick.**
It beats `area_first` (48.9 against 49.6) and `sjf` (52.8). It finishes as late
as `area_first`, about 15 ticks after `tetris`. Like `area_first`, it serves
small jobs first so that more jobs run at once and finish early, and leaves the
big ones for the end.

**Experiment 2: PPO failed.** Its mean completion is about three times that of
`sjf`. Most episodes are only somewhat worse (median 37.4 against 31.0 for
`sjf`; PPO is better in 5% of them), but 8 episodes have a mean above 1,000
ticks, and 4 reached the 2,000-tick cut-off. Usage of 61.6% shows that it often
leaves machines idle while jobs fit, so it learned to choose "wait" when it
should place a job. The most likely cause is too little training for a harder
problem. Job order matters here as well as packing, two machines double the
choices (201 actions), and only 5M steps were used. The earlier one-machine
mixed model, which came close to `sjf`, was trained for 10-20M steps with
learning rate 5e-5 and `--gamma 1.0`. Retraining with those settings is the
next step. Replaying the bad episodes with the model would confirm the cause.

**Experiment 2 with 20M steps: the failure is gone.** Mean completion dropped
from 99.4 to 31.2, the worst episode is 38.6 (it was above 1,500), and no
episode is cut off. So the 5M model was undertrained. PPO now matches `sjf`
and `area_first` but does not beat them: on the same seeds it is 0.14 ± 0.07
ticks worse than `sjf` and 0.21 ± 0.06 worse than `area_first` (paired, 95%),
and better than `sjf` in 41% of episodes. It has learned the best heuristic's
behavior, not something better.

**Experiment 3: PPO's best result.** It has the lowest completion time, 7% below
`area_first` and 11% below `sjf`, without finishing late (end tick 103.3,
close to `tetris` at 101.6). It is the only policy that is good at both, so here
it found something better than every heuristic. The machines can complete
about 1.1 jobs per tick and jobs arrive at 2 per tick, so a queue builds early
and the machines stay busy. The work alone needs about 88 ticks, and the last
job arrives around tick 49.

## Notes on the heuristics

- **With equal lengths, `sjf` is the same as `fifo`.** `sjf` ranks only by
  duration, so all jobs tie and the oldest fitting job wins. Neither looks at
  job size, so it is a weak baseline in experiments 1 and 3. `area_first`
  (smallest demand × duration first) is the one to beat there.
- **`random` beats `sjf` slightly with equal lengths** (about 1-2%). It draws a
  random (job, machine) pair among all that fit. A small job usually fits on
  both machines, so it is drawn more often, which makes `random` lean a little
  towards small jobs, like `area_first`. This comes from reading the policy's
  code; it was not measured.
- **Packing heuristics finish soonest but have high completion times.**
  `tetris` and `packer` have the earliest end tick and the highest usage in all
  three experiments, but among the worst completion times. Packing tightly and
  serving small jobs first pull in different directions.
- **In experiment 3, end tick and usage partly come from the arrivals.** The
  last job arrives around tick 49 and the first ticks are partly empty, so 100%
  usage cannot be reached. Completion and wait are the fair comparison there.

## How to reproduce

On the `two-machine-workload` branch (`--machines` and `online_fixed`):

```bash
python paper/ppo.py --workload packing_small --machines 2 --reward completion --jobs 100 --jobs-min 20 --gamma 0.999 --steps 5000000 --envs 16 --device cuda --out paper/out/ppo_m2.zip
python paper/evaluate.py --ppo paper/out/ppo_m2.zip --jobs 100 --policies fifo,sjf,best_fit,tetris,packer,area_first,random --episodes 500 --out paper/out/eval_m2_j100.json
```

For experiment 2, use `--workload packing_mixed`; for experiment 3,
`--workload online_fixed --rate 2.0` without `--jobs-min`. Change the `--out`
names for each.
