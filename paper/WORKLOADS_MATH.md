# The bimodal workloads, written as math

This is what the code does: `src/adapters/generators/deeprm.zig`, `src/adapters/arrivals/poisson.zig` and `paper/ptrmcts.py`.

## Parameters

| Symbol | Meaning | Value |
|---|---|---|
| $N$ | jobs per episode | `--jobs` (100 in the experiments) |
| $M$ | machines | `--machines` (2) |
| $R$ | resources per machine | 2 |
| $C$ | capacity of each resource on each machine | 100 |
| $p$ | probability that a job is short | 0.8 |
| $\lambda$ | arrival rate, in jobs per tick | `--rate` (0.8 by default; `bimodal_online` only) |

Every machine $m$ has capacity $C$ on every resource $r$, at every tick.

## 1. Arrival time $a_j$ of job $j = 0,\dots,N-1$

**`bimodal` (batch):** every job arrives at tick 0.
```math
a_j = 0 \quad \text{for all } j
```

**`bimodal_online` (Poisson):** inter-arrival gaps are exponential with mean $1/\lambda$, and the arrival tick is the clock rounded down.
```math
T_0 = 0,\qquad T_{j+1} = T_j + E_j,\qquad E_j \sim \text{Exp}(\lambda)\ \text{i.i.d.}
```
```math
a_j = \lfloor T_j \rfloor
```

- The number of arrivals in tick $t \ge 1$ is exactly $\text{Poisson}(\lambda)$. Tick 0 gets $1 + \text{Poisson}(\lambda)$, because job 0 is placed there.
- Several jobs can arrive in the same tick.
- The first job always arrives at tick 0.

## 2. Duration $d_j$, in ticks (bimodal)

```math
d_j =
\begin{cases}
U\lbrace 1,2,3\rbrace  & \text{with probability } p = 0.8 \quad\text{(short job)}\\[2pt]
U\lbrace 10,\dots,15\rbrace  & \text{with probability } 1-p = 0.2 \quad\text{(long job)}
\end{cases}
```

$U\lbrace \cdot\rbrace $ is a uniform draw over the listed integers. The expected duration is
```math
\mathbb{E}[d] = 0.8\cdot 2 + 0.2\cdot 12.5 = 4.1 \text{ ticks}
```

## 3. Demand $u_{j,r}$, one dominant resource

Each job first picks its dominant resource:
```math
k_j \sim U\lbrace 0,\dots,R-1\rbrace 
```

Then, for each resource $r$:
```math
u_{j,r} =
\begin{cases}
\operatorname{round}\big(C\cdot(0.25 + 0.25\,X_{j,r})\big) \in [25, 50] & r = k_j \quad\text{(dominant)}\\[2pt]
\operatorname{round}\big(C\cdot(0.05 + 0.05\,X_{j,r})\big) \in [5, 10] & r \ne k_j
\end{cases}
\qquad X_{j,r}\sim U[0,1)
```

The demand stays the same for every tick the job runs. On machine $m$, a job started at tick $s_j$ uses $u_{j,r}$ of resource $r$ at each tick $t \in [s_j, s_j + d_j)$.

The expected demand per resource is
```math
\mathbb{E}[u_r] = \tfrac12\cdot 37.5 + \tfrac12\cdot 7.5 = 22.5
```

- $d_j$, $k_j$ and $u_{j,\cdot}$ are drawn independently. Size and length are **not** correlated.
- The same seed gives the same jobs for every policy.

## 4. Constraint a policy must satisfy

At every tick $t$, on every machine $m$, for every resource $r$:
```math
\sum_{j \text{ running on } m \text{ at } t} u_{j,r} \;\le\; C
```

A job cannot start before it arrives ($s_j \ge a_j$). Once started, it is never stopped.

## 5. Objective: the completion reward (`neg_in_system`)

The completion time of job $j$ is
```math
\text{CT}_j = (s_j + d_j) - a_j = \underbrace{(s_j - a_j)}_{\text{wait}} + d_j
```

The reward at each tick is minus the number of jobs that have arrived but not finished:
```math
r_t = -\,\big|\lbrace \, j : a_j \le t < s_j + d_j \,\rbrace \big|
```

So the episode return is
```math
\sum_t r_t = -\sum_j \text{CT}_j
```

Maximizing the return is the same as minimizing the mean completion time $\frac1N\sum_j \text{CT}_j$.

## 6. Load, `bimodal_online` only

The offered load $\rho$ is the expected work arriving per tick, divided by the capacity per tick, for each resource:
```math
\rho = \frac{\lambda\,\mathbb{E}[d]\,\mathbb{E}[u_r]}{M\,C}
     = \frac{\lambda\cdot 4.1\cdot 22.5}{M\cdot 100}
     \approx 0.46\,\lambda \quad (M=2)
```

| $\lambda$ (`--rate`) | $\rho$ with $M=2$ | What it means |
|---|---|---|
| 0.8 | 0.37 | light: almost no waiting, so every policy ties |
| 2.0 | 0.92 | heavy: the order of jobs matters |
| 2.5 | 1.15 | overloaded: the queue keeps growing |

## 7. Usage, as reported in the graphs

```math
\text{usage} = \frac{\sum_j d_j \sum_r u_{j,r}}{M\cdot R\cdot C\cdot T_{\text{end}}},
\qquad T_{\text{end}} = \max_j (s_j + d_j)
```

The numerator, total work, is the same for every policy on a given seed. So the policy with the smaller makespan $T_{\text{end}}$ has the higher usage.
