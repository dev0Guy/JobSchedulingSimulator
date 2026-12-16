# Heuristic policies

How each built-in policy (`--policy <name>`) decides, and what it does with
several machines and several resources. Code: [src/adapters/policies/](../src/adapters/policies/).

## Rules shared by all policies

- **One decision at a time.** A policy is asked for an action: *place job s on
  machine m now*, or *wait*. After a placement it is asked again in the same
  tick, with the updated free capacity. Waiting advances time.
- **What "fits" means.** A job fits on a machine if its demand is at most the
  free capacity on **every** resource, for **every** tick of its duration. One
  full resource is enough to block a job, however free the others are.
- **One machine per job.** A job is never split, moved or preempted.
- **Only arrived jobs.** Policies see the waiting pool, not future arrivals.
- **No reservations.** Every policy except `fifo_strict` places something
  whenever any job fits. A large job can therefore be passed over repeatedly.

## Overview

| Policy | Chooses the job by | Chooses the machine by | Resources combined by |
|---|---|---|---|
| `fifo` | oldest that fits | first that fits | fit check only |
| `fifo_strict` | oldest, or wait | first that fits | fit check only |
| `sjf` | shortest duration that fits | first that fits | fit check only |
| `area_first` | smallest total demand × time that fits | first that fits | sum, raw units |
| `best_fit` | least capacity left (pair) | same score | sum of fractions of capacity |
| `tetris` | highest alignment (pair) | same score | sum, normalized by capacity |
| `tetris_srpt` | alignment − duration penalty (pair) | same score | sum, normalized by capacity |
| `packer` | highest free · demand (pair) | same score | sum, raw units |
| `sjf_tetris` | shortest, ties by alignment | alignment | as `tetris` |
| `sjf_best_fit` | shortest, ties by capacity left | capacity left | as `best_fit` |
| `random` | random fitting pair | same draw | fit check only |

"First" means the lowest machine index. "Pair" means that every fitting
(job, machine) combination is scored and the best one wins, so job and machine
are chosen together. Except for `random`, remaining ties go to the older job,
then the lower job slot; between equally good machines, the first one.

**Multiple machines.** First-fit policies fill machine 0 before using machine
1, and so on; they never compare machines. Scoring policies do compare them,
which matters when capacities or current loads differ.

**Multiple resources.** All scores *add* over resources with equal weight.
None looks specifically at the bottleneck resource. Normalized scores treat
10 % of CPU like 10 % of memory; raw-unit scores (`area_first`, `packer`) give
more weight to a resource that is measured in larger numbers.

## Each policy

Notation: `d[r][t]` is the job's demand, `free[r][t]` the machine's free
capacity (tick 0 = now), `cap[r]` its total capacity, `dur` the duration.

### `fifo`
Goes through the jobs from oldest to youngest and places the first one that
fits anywhere. If the oldest does not fit, younger jobs may overtake it
(backfilling).

### `fifo_strict`
Looks only at the oldest job. If it fits on no machine, the policy waits, even
if other jobs would fit. Nothing is overtaken, at the cost of idle capacity.

### `sjf`
Shortest job first: the smallest `dur` among the jobs that fit. Demand plays no
role beyond the fit check. Short jobs finish early, which is good for mean
completion time.

### `area_first`
Like `sjf`, but a job's size is its whole footprint, `Σ_r Σ_t d[r][t]`
(duration × demand when demand is constant). Prefers jobs that are short *and*
small.

### `best_fit`
Minimizes the capacity left right after placing the job:

    left = Σ_r (free[r][0] − d[r][0]) / cap[r]

It looks only at the current tick and ignores duration. Tends to pick large
jobs and the fullest (or smallest) machine.

### `tetris`
Maximizes the alignment of demand and free capacity over the job's duration:

    a = Σ_r Σ_{t<dur} d[r][t] · free[r][t] / cap[r]²

A job scores high where it needs much of what the machine has much of. Larger
and longer jobs score higher, so it packs well but delays small jobs. This is
the packing part of Tetris (Grandl et al., SIGCOMM'14).

### `tetris_srpt`
Alignment minus a penalty for long jobs:

    score = a − weight · ε · dur,    ε = mean(a) / mean(dur) over the fitting pairs

`ε` is recomputed at every decision to put both terms on one scale. `weight` (default 1.5)
moves it from pure packing (0) towards `sjf` (about 2). The paper's term uses
remaining *work*; this one uses duration only, so when all jobs are equally long
it decides exactly like `tetris`, up to rounding.

### `packer`
DeepRM's packing baseline:

    score = Σ_r free[r][0] · peak[r]

`peak[r]` is the job's highest demand on resource r. Unlike `tetris` it looks at
the current tick only, ignores duration and does not normalize. It therefore
prefers machines with *more* free capacity, the opposite of `best_fit`.

### `sjf_tetris` and `sjf_best_fit`
Duration decides first, as in `sjf`. Among equally short fitting jobs, the
(job, machine) pair with the best `tetris` or `best_fit` score wins. The score
also chooses the machine when only one job is the shortest.

### `random`
Draws uniformly from all fitting (job, machine) pairs, so a job that fits on
more machines is more likely to be picked. Waits only when nothing fits.

## Worked example: 2 machines, 2 resources

Both machines are empty. Capacities (CPU / memory): **M0** 100 / 100,
**M1** 60 / 80. Four jobs wait, all arrived at tick 0, listed in slot order:

| Job | Duration | Demand (CPU / memory) |
|---|---|---|
| A | 4 | 50 / 20 |
| B | 2 | 20 / 30 |
| C | 2 | 45 / 60 |
| D | 6 | 30 / 70 |

Every job fits on both machines. Scores (bold = chosen):

| Pair | `area_first` ↓ | `best_fit` ↓ | `tetris` ↑ | `tetris_srpt` ↑ | `packer` ↑ |
|---|---|---|---|---|---|
| A, M0 | 280 | 1.30 | 2.80 | −3.39 | 7000 |
| A, M1 | 280 | 0.92 | 4.33 | −1.86 | 4600 |
| B, M0 | **100** | 1.50 | 1.00 | −2.10 | 5000 |
| B, M1 | 100 | 1.29 | 1.42 | −1.68 | 3600 |
| C, M0 | 210 | 0.95 | 2.10 | −1.00 | **10500** |
| C, M1 | 210 | **0.50** | 3.00 | **−0.10** | 7500 |
| D, M0 | 600 | 1.00 | 6.00 | −3.29 | 10000 |
| D, M1 | 600 | 0.63 | **8.25** | −1.04 | 7400 |

(↓ lowest wins, ↑ highest wins)

| Policy | First placement | Why |
|---|---|---|
| `fifo`, `fifo_strict` | A → M0 | oldest (first slot on a tie), first machine |
| `sjf` | B → M0 | B and C are shortest; tie goes to the earlier slot |
| `area_first` | B → M0 | smallest footprint: 2 × (20 + 30) = 100 |
| `best_fit` | C → M1 | leaves 15/60 + 20/80 = 0.50 |
| `tetris` | D → M1 | 6 × (30/60 + 70/80) = 8.25 |
| `tetris_srpt` | C → M1 | D aligns better but is penalized for its length |
| `packer` | C → M0 | 100 × 45 + 100 × 60 = 10500 |
| `sjf_tetris` | C → M1 | shortest are B and C; best alignment is 3.00 |
| `sjf_best_fit` | C → M1 | shortest are B and C; least left is 0.50 |

`random` picks each of the 8 pairs with probability 1/8. The table of first
placements is checked by the test "scenario: first placement of every
heuristic" in [tests/scenario_test.zig](../tests/scenario_test.zig).
