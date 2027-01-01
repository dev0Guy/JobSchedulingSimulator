# FutureCNN: many jobs at tick 0, final makespan only

The network gives one score to every legal (job, machine) and to wait. It sees
the job and its machine now (Current), all machines sliding left with the job
not started (Skip) or started (Future), and the other waiting jobs sliding right.

```bash
zig build lib
export PYTHONPATH=python:paper/futurecnn
python paper/futurecnn/run.py train --seed 1     # hours; continues after an interruption
python paper/futurecnn/run.py test  --seed 1
pytest python/tests/test_futurecnn.py
```

It needs torch, numpy and a C compiler (`cc`, or `zig cc`; set `CC` to choose).

## Training

1. **Teacher.** In every state, try *every* legal action, finish each 8 times with
   longest job first (order slightly shuffled), and prefer the lowest average makespan.
2. **Copy.** The network learns these preferences (cross-entropy, plus a small
   regression on the averages).
3. **Correct.** The network plays alone, and the teacher labels every fourth state it reaches.
4. **Study** old and new lessons together.

One finish per action is not enough: on 200 heavy jobs, chance in one finish was 3 to
50 times larger than the real difference between actions, and the network learned nothing.

| File | Holds |
|---|---|
| `fastsched.py`, `finish.c` | a fast batched copy of the scheduler; workloads come from the simulator |
| `net.py` | JStride, MStride and the network (113,793 weights for 3 resources) |
| `learn.py` | the teacher, the lessons and the training loop |
| `search.py` | beam search with the network, or without one |
| `run.py` | trains, tests and prints the tables |

## Results

2 machines, 3 resources, 200 jobs (`deeprm:n=2,main=50-100,other=10-20`), test seeds
10^12 + i. **One training seed.** Intervals are paired, 95%, over the test workloads only.

| Alone, 500 workloads | Makespan | FutureCNN minus it |
|---|---|---|
| **FutureCNN** | **224.74** | |
| FutureCNN after step 2 (copying only) | 225.68 | -0.94 +- 0.29 |
| knapsack | 226.35 | -1.61 +- 0.42 |
| tetris | 228.11 | -3.37 +- 0.35 |
| lpt | 228.48 | -3.74 +- 0.38 |
| sjf | 242.08 | -17.34 +- 0.52 |

| With search | Makespan | Search with FutureCNN minus it | Seconds per workload |
|---|---|---|---|
| **Search with FutureCNN**, 200 workloads | **220.69** | | 12 |
| Search without a network, 200 workloads | 221.15 | -0.46 +- 0.18 | 4 |
| knapsack_search, first 100 (FutureCNN: 218.39) | 219.90 | -1.51 +- 0.38 | 0.3 |

The search comparisons are **not at equal time**. Deciding alone, FutureCNN is worse than
knapsack_search (222.61 against 219.90 on the first 100).

These numbers come from the research version of this code, trained with the settings in
`run.py` except for 1,498 and 1,306 training workloads in the two rounds, and workloads drawn
from a copy of the generator. This cleaned-up version gave the same search results on 12 of 12
workloads checked; it has not been trained at full length. GRPO after step 4 was tried and made
the network worse, so it is not included. A version with max pooling and more layers after
combining was also worse (226.80 against 225.68 after step 2, in equal time).
