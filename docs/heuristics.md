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
- **No reservations.** Every policy except `fifo_strict` and `knapsack_search`
  places something whenever any job fits. A large job can therefore be passed over repeatedly.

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
| `adaptive_fit` | size, fit and length combined (pair) | same score | sum and largest, fractions of capacity |
| `lpt` | longest duration that fits, ties by alignment | alignment | as `tetris` |
| `l2` | demand nearest to the free capacity (pair) | same score | sum of squares, normalized |
| `knapsack` | best *set* of jobs for one machine | machine 0 first, then 1, ... | weighted by waiting work |
| `knapsack_search` | the shortest of several whole `knapsack` plans | same plan | as `knapsack` |
| `random` | random fitting pair | same draw | fit check only |

"First" means the lowest machine index. "Pair" means that every fitting
(job, machine) combination is scored and the best one wins, so job and machine
are chosen together. Except for `random`, remaining ties go to the older job,
then the lower job slot; between equally good machines, the first one.

**Multiple machines.** First-fit policies fill machine 0 before using machine
1, and so on; they never compare machines. Scoring policies do compare them,
which matters when capacities or current loads differ.

**Multiple resources.** All scores *add* over resources with equal weight.
Only `knapsack` (and its search) looks at the bottleneck resource. Normalized scores treat
10 % of CPU like 10 % of memory; raw-unit scores (`area_first`, `packer`) give
more weight to a resource that is measured in larger numbers.

## The loop around every policy

All policies run inside the same loop. Only `choose` differs.

    repeat until every job has finished:
        candidates = all (job, machine) pairs that fit now
        if there are none:
            wait                       # time advances, running jobs free capacity
        else:
            (s, m) = choose(candidates)
            start job s on machine m   # takes its demand on m for dur ticks
                                       # same tick: ask again with the new free capacity

There is one shared queue. A job is not assigned to a machine when it arrives,
only when it starts. Several jobs can start in one tick, on the same machine
or on different ones. (`fifo_strict` is the exception: it may wait although
candidates exist.)

## Each policy

Notation: `d[r][t]` is the job's demand, `free[r][t]` the machine's free
capacity (tick 0 = now), `cap[r]` its total capacity, `dur` the duration.

### `fifo`
**Idea:** serve jobs in the order they arrived, but do not let one large job
block the rest.

    for each job s, oldest first:
        for each machine m = 0, 1, ...:
            if s fits on m now: choose (s, m)

**Several machines:** first fit. Machine 1 is tried only if the job does not
fit on machine 0.
**Effect:** if the oldest job does not fit, younger jobs overtake it
(backfilling). Neither length nor size matters, so short jobs can wait behind
long ones.

### `fifo_strict`
**Idea:** strict arrival order.

    s = oldest waiting job
    for each machine m = 0, 1, ...:
        if s fits on m now: choose (s, m)
    otherwise: wait

**Several machines:** first fit. If the oldest job fits nowhere, *all* machines
get no new job, even if other jobs would fit.
**Effect:** nothing is overtaken, at the cost of idle capacity.

### `sjf`
**Idea:** shortest job first. Finishing short jobs early keeps few jobs waiting.

    s = job with the smallest dur among those that fit on some machine
    m = first machine that s fits on
    choose (s, m)

**Several machines:** first fit, chosen after the job.
**Effect:** good mean completion time. Demand plays no role beyond the fit
check, so packing is loose and long jobs collect at the end, which lengthens
the makespan.

### `area_first`
**Idea:** like `sjf`, but a job's size is its whole footprint.

    area(s) = Σ_r Σ_t d[r][t]          # duration × demand when demand is constant
    s = job with the smallest area among those that fit on some machine
    m = first machine that s fits on
    choose (s, m)

**Several machines:** first fit, chosen after the job.
**Effect:** prefers jobs that are short *and* small. A short job with a large
demand can be passed over many times.

### `best_fit`
**Idea:** leave as little unused capacity as possible right now.

    for each candidate (s, m):
        left(s, m) = Σ_r (free[r][0] − d[r][0]) / cap[r]
    choose the pair with the smallest left

**Several machines:** job and machine are chosen together. The fullest (or
smallest) machine that still has room tends to win, which keeps the others open
for large jobs.
**Effect:** tight packing and a short makespan. It looks only at the current
tick and ignores duration, so short jobs get no priority.

### `tetris`
**Idea:** match the shape of the job to the shape of the free space.

    for each candidate (s, m):
        a(s, m) = Σ_r Σ_{t<dur} d[r][t] · free[r][t] / cap[r]²
    choose the pair with the largest a

**Several machines:** job and machine are chosen together. For a given job, the
machine with more free capacity on the resources the job needs wins, over the
job's whole duration and not just now.
**Effect:** a job scores high where it needs much of what the machine has much
of. The sum grows with duration, so large and long jobs go first and short jobs
wait: poor completion time. This is the packing part of Tetris (Grandl et al.,
SIGCOMM'14); the paper scores the start of the job only.

### `tetris_srpt`
**Idea:** `tetris`, minus a penalty for long jobs.

    a(s, m) as in tetris, for each candidate
    ε = mean(a) / mean(dur) over the candidates
    score(s, m) = a(s, m) − weight · ε · dur(s)
    choose the pair with the largest score

**Several machines:** the penalty is the same on every machine, so for a given
job the machine is chosen exactly as in `tetris`.
**Effect:** a compromise between packing and completion time. `ε` is recomputed
at every decision to put both terms on one scale. `weight` (default 1.5) moves
it from pure packing (0) towards `sjf` (about 2). The paper's term uses
remaining *work*; this one uses duration only, so when all jobs are equally long
it decides exactly like `tetris`, up to rounding.

### `packer`
**Idea:** DeepRM's packing baseline: put demanding jobs where there is space.

    peak[r] = the job's highest demand on resource r
    for each candidate (s, m):
        score(s, m) = Σ_r free[r][0] · peak[r]
    choose the pair with the largest score

**Several machines:** job and machine are chosen together, and the machine with
*more* free capacity wins, the opposite of `best_fit`. This tends to spread jobs
over the machines.
**Effect:** unlike `tetris` it looks at the current tick only, ignores duration
and does not normalize by capacity.

### `sjf_tetris` and `sjf_best_fit`
**Idea:** `sjf`, but use a packing score wherever `sjf` has a free choice.

    d_min = smallest dur among the candidates
    keep the candidates with dur = d_min
    choose the kept pair with the best tetris score (sjf_tetris)
                       or the best best_fit score   (sjf_best_fit)

**Several machines:** the score also chooses the machine, even when only one job
is the shortest. `sjf_tetris` prefers the machine with more suitable space,
`sjf_best_fit` the fullest one that still has room.
**Effect:** completion time like `sjf`, usually a little better, because less
space is wasted.

### `adaptive_fit`
**Idea:** short jobs first, but let a slightly longer job go first if it fills
the machine much better. The longer the queue, the more length counts.

    demand and free space as fractions of the machine's capacity
    n = number of waiting jobs
    for each candidate (s, m):
        score(s, m) = ln(Σ_r demand[r]) + max_r demand[r]
                      − 2 · Σ_r (space left on r after placing)
                      − 0.5 · ln(1 + n) · ln(dur)
    choose the pair with the largest score

**Several machines:** job and machine are chosen together; for a given job on
identical machines, the fullest one that still has room wins, as in `best_fit`.
**Effect:** large jobs start while a good gap exists, so less space is wasted
than with `sjf_best_fit`. It gains most when jobs arrive over time at 70-100 %
load and runs are long. It is about 6 % worse than `sjf_best_fit` when every
job arrives at tick 0. The weights are options (`dur`, `queue`, `size`, `peak`,
`left`, `imbalance`, `align`, `age`), e.g. `adaptive_fit:queue=1,left=3`; see
[custom_vs_sjf_best_fit.md](custom_vs_sjf_best_fit.md) for how they were tuned.

### `lpt`
Longest Processing Time first (Graham, 1969): the longest job that fits. Equal
durations, and the machine, are decided by `tetris` alignment. Long jobs started
late stick out at the end, so starting them first shortens the makespan.

### `l2`
Norm-based Greedy for vector bin packing ([Panigrahy et al., 2011](https://www.microsoft.com/en-us/research/wp-content/uploads/2011/01/VBPackingESA11.pdf)):
the pair whose demand is nearest to what the machine has free,

    min Σ_r ((free[r][0] − d[r][0]) / cap[r])²

Current tick only; duration plays no role. This is the unweighted version.

### `knapsack`
All rules above choose one job at a time and can leave a gap that no remaining
job fills. `knapsack` chooses the whole *set* of jobs for a machine at once:
among all sets that fit together now, the one with the highest total value,

    value(j) = Σ_r w[r] · d[j][r] / cap[r] · (1 + length · dur / longest waiting job)
    w[r]     = (waiting work on resource r / its mean over resources) ^ balance

- `length` (default 0.3) prefers long jobs, so that none is left for the end.
- `balance` (default 8) prefers the resource with the most work still waiting.

The set is found by dynamic programming over the free capacity of the two most
loaded resources. With one or two resources and capacities up to 128 it is the
best set; larger capacities are rounded to 128 steps, and with three or more
resources the others are only checked for fit, so the set is good but not proven
best. Demand that changes over time is treated as constant at its peak.

The idea is not new: Minimum Bin Slack fills one bin at a time as full as
possible (Gupta & Ho, 1999, [doi](https://doi.org/10.1080/095372899232894)), and
the Lookahead Optimizing Scheduler picks the set of queued jobs that uses most
processors by dynamic programming ([Shmueli & Feitelson, 2005](https://doi.org/10.1016/j.jpdc.2005.05.003)).
The two weights are added here.

The policy keeps the chosen set until the tick ends. Asking a fresh copy after
every placement (`policy_action` from Python) chooses again each time and can
give a slightly different schedule than `run_policy`.

### `knapsack_search`
Builds the `knapsack` schedule for all waiting jobs, then `restarts` (default 20)
more with randomly varied settings and job values, and follows the shortest. It
stops early when a schedule reaches the lower bound (total work / capacity, or
the longest job). On a batch it is never longer than `knapsack`, and the same
seed gives the same schedule. It costs about `restarts` times as much. With
arrivals it plans again for the jobs present whenever one arrives.

### `random`
**Idea:** a baseline without any rule.

    choose one candidate (s, m), each with the same probability

**Several machines:** a job that fits on more machines is more likely to be
picked. Waits only when nothing fits.

## How they compare

Means over 500 episodes of `uniform_gamma` (500 jobs, bursty arrivals at 0.5
jobs per tick, duration 1-15, demand 1-100 per resource, 2 identical machines
with capacity 100). Lower is better.

| Policy | Mean completion time | Makespan |
|---|---|---|
| `adaptive_fit` | **90.3** | 1306 |
| `sjf_best_fit` | 96.7 | 1395 |
| `sjf_tetris` | 97.8 | 1398 |
| `sjf` | 98.2 | 1401 |
| `tetris_srpt` | 111.0 | 1262 |
| `area_first` | 116.8 | 1455 |
| `best_fit` | 131.6 | **1233** |
| `fifo` | 133.5 | 1313 |
| `packer` | 134.3 | 1234 |
| `random` | 143.6 | 1368 |
| `tetris` | 234.0 | 1306 |

Policies that put short jobs first have the best completion time; policies that
fill the machines have the best makespan. No policy is best on both.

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
| `adaptive_fit` | C → M1 | −0.40; next best is D → M1 with −1.50 |
| `lpt` | D → M1 | D is longest; alignment 8.25 beats 6.00 |
| `l2` | C → M1 | (15/60)² + (20/80)² = 0.125 is the smallest distance |

`random` picks each of the 8 pairs with probability 1/8. The table of first
placements is checked by the test "scenario: first placement of every
heuristic" in [tests/scenario_test.zig](../tests/scenario_test.zig).

### The whole schedule

The loop then continues until all four jobs have run. Jobs are listed in the
order they were placed; `@2` means started at tick 2, all others start at 0.

| Policy | M0 | M1 | Finish A, B, C, D | Mean completion | Makespan |
|---|---|---|---|---|---|
| `fifo`, `fifo_strict` | A, B, D@2 | C | 4, 2, 2, 8 | 4.0 | 8 |
| `sjf`, `area_first` | B, C, D@2 | A | 4, 2, 2, 8 | 4.0 | 8 |
| `best_fit`, `tetris_srpt`, `adaptive_fit` | D, A | C, B@2 | 4, 4, 2, 6 | 4.0 | **6** |
| `tetris` | A, C, B@2 | D | 4, 4, 2, 6 | 4.0 | **6** |
| `packer` | C, A, B@2 | D | 4, 4, 2, 6 | 4.0 | **6** |
| `sjf_tetris` | B, A | C, D@2 | 4, 2, 2, 8 | 4.0 | 8 |
| `sjf_best_fit` | B, A, D@2 | C | 4, 2, 2, 8 | 4.0 | 8 |

For example, `best_fit` starts C on M1 (left 0.50), which leaves 15 / 20 there:
too little for any other job. On M0 it then starts D (left 1.00) and A (left
0.30). B needs 20 / 30 but M0 has only 20 / 10 free, so B waits until C
finishes at tick 2 and then runs on M1.

Placing the short job B first or last makes the difference here. The policies
that start B at once must delay the long job D, which then ends at tick 8. The
packing policies start D at once and let B wait 2 ticks. The mean completion time
happens to be equal in this small example; the comparison above shows the usual
trade-off. These schedules are checked by the test "scenario: whole schedule of
every heuristic" in the same file.
