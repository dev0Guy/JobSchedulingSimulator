# Eight similar papers, implemented on this simulator

Each file holds one paper's method and starts with a summary: the idea, what is
taken from the paper, and what was changed or left out. These are compact
re-implementations for one shared problem, **not the authors' code**, and they
do not reproduce the papers' own numbers.

```bash
zig build lib
pip install torch numpy gymnasium
export PYTHONPATH=python:paper/similar
python paper/similar/run.py --method slim2024 --iters 400 --tests 500
python paper/similar/run.py --method all
python paper/similar/run.py --method slim2024 --jobs 200 --res 3 --heavy
pytest python/tests/test_similar.py
```

Shared problem: all jobs at tick 0, every job visible, action = job x machine or
wait, goal = short makespan. Waiting is not allowed while nothing runs.

| File | Paper | Idea | Training |
|---|---|---|---|
| `chen2017.py` | [Chen 2017](https://doi.org/10.48550/arXiv.1711.07440) | one picture of machines and jobs, one small CNN | policy gradient |
| `deephcm2025.py` | [Yao 2025](https://doi.org/10.1186/s40537-025-01325-0) | the picture plus extra information, 64 conv maps | policy gradient, mixed baseline |
| `gergely2024.py` | [Gergely 2024](https://doi.org/10.5220/0012434700003636) | one agent per machine, acting in turn | PPO per agent |
| `scarl2019.py` | [Cheong 2019](https://doi.org/10.1109/access.2019.2948150) | attention between jobs and machines; job first, then machine | policy gradient |
| `mrsch2022.py` | [Li 2022](https://doi.org/10.48550/arXiv.2403.16298) | lists of numbers; predicts future use of each resource | future prediction |
| `cvdrl2025.py` | [Sheng 2025](https://doi.org/10.48550/arXiv.2503.00537) | scores machines after the action; shortlist of 5 | double Q-learning |
| `slim2024.py` | [Corsini 2024](https://doi.org/10.48550/arXiv.2401.11849) | copies the best of its own 32 sampled schedules | self-labeling |
| `sgbs2022.py` | [Choo 2022](https://doi.org/10.48550/arXiv.2207.06190) | searches with a trained policy: try, finish, keep the best | none |

`common.py` plays many episodes side by side and holds the shared policy
gradient. `run.py` trains, tests and prints the table.

## Short check

2 DeepRM machines, 2 resources, 20 jobs, 500 test episodes, **one training seed**.
"Minus tetris" is paired, with a 95% interval over test episodes only.

| Method | Makespan | Minus tetris |
|---|---|---|
| lower bound (work / capacity, longest job) | 14.29 | |
| `sgbs2022` with `slim2024` | 14.81 | -0.40 +- 0.10 |
| *knapsack_search* | 14.82 | -0.39 +- 0.10 |
| `slim2024` | 15.12 | -0.09 +- 0.08 |
| *lpt* | 15.15 | -0.06 +- 0.06 |
| `scarl2019` | 15.17 | -0.04 +- 0.09 |
| *tetris* | 15.21 | |
| *knapsack* | 15.26 | +0.05 +- 0.14 |
| `chen2017`, 1600 updates | 15.38 | +0.17 +- 0.09 |
| `cvdrl2025` | 15.50 | +0.29 +- 0.14 |
| `deephcm2025`, 1600 updates | 15.60 | +0.39 +- 0.10 |
| `gergely2024` | 17.45 | +2.24 +- 0.17 |
| `mrsch2022` | 17.89 | +2.68 +- 0.19 |
| *random* | 18.06 | +2.85 +- 0.19 |
| *sjf* | 19.27 | +4.06 +- 0.15 |

400 updates unless stated. With 400, `chen2017` (17.99) and `deephcm2025` (18.03)
were no better than random, so `gergely2024` and `mrsch2022` may also need more
training. An update is not the same amount of work in every method. Do not read
this as a ranking of the papers.
