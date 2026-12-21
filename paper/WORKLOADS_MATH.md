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
U\lbrace1,2,3\rbrace & \text{with probability } p = 0.8 \quad\text{(short job)}\\[2pt]
U\lbrace10,\dots,15\rbrace & \text{with probability } 1-p = 0.2 \quad\text{(long job)}
\end{cases}
```

U{·} is a uniform draw over the listed integers. The expected duration is
```math
\mathbb{E}[d] = 0.8\cdot 2 + 0.2\cdot 12.5 = 4.1 \text{ ticks}
```

## 3. Demand $u_{j,r}$, one dominant resource

Each job first picks its dominant resource:
```math
k_j \sim U\lbrace0,\dots,R-1\rbrace
```

Then, for each resource $r$:
```math
u_{j,r} =
\begin{cases}
\mathrm{round}\big(C\cdot(0.25 + 0.25\,X_{j,r})\big) \in [25, 50] & r = k_j \quad\text{(dominant)}\\[2pt]
\mathrm{round}\big(C\cdot(0.05 + 0.05\,X_{j,r})\big) \in [5, 10] & r \ne k_j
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

### 3b. Variant: normal duration, bimodal demand (`bimodal_uniform`, `bimodal_uniform_online`)

The arrivals are the same as above. The duration is a rounded normal, clamped to 1..15 ticks:
```math
Y_j \sim \mathcal{N}(0, 1), \qquad
d_j = \min\big(15,\ \max\big(1,\ \mathrm{round}(\mu_d + 3\,Y_j)\big)\big)
```

- $\mu_d$ is the mean duration. It is 7 by default; change it with `--dur-mean`.
- The standard deviation is 3 ticks, so about 68% of jobs last $\mu_d \pm 3$ ticks.
- With $\mu_d = 7$ the clamp is 2 standard deviations below and 2.7 above, so $\mathbb{E}[d] \approx 7$.

There is no dominant resource. Every job draws each resource's demand independently, from a mixture of two normals centered at 30 and 70:
```math
M_{j,r} \sim U\lbrace 30, 70\rbrace, \qquad Z_{j,r} \sim \mathcal{N}(0, 1)
```
```math
u_{j,r} = \min\big(100,\ \max\big(1,\ \mathrm{round}(M_{j,r} + 10\,Z_{j,r})\big)\big)
```

- $Y_j$, $M_{j,r}$ and $Z_{j,r}$ are drawn independently for every job $j$ and resource $r$.
- The demand stays the same for every tick the job runs.
- Its mean is $\mathbb{E}[u_r] = \tfrac12\cdot 30 + \tfrac12\cdot 70 = 50$. The clamp at 1 and 100 almost never applies: it is 3 standard deviations away.
- So two "high" jobs (about 70 each) cannot share one resource on a machine, but a high job and a low job can.

Load with $M = 2$ machines:
```math
\rho = \frac{\lambda\,\mu_d\cdot 50}{2\cdot 100} = \frac{\lambda\,\mu_d}{4} \;=\; 1.75\,\lambda \quad (\mu_d = 7)
```

This is the nominal load: it assumes the machines can be filled to 100%. Two jobs that both need about 70% of a resource cannot share a machine, so the real load is higher. With uniform 1–15 durations, the queue stopped draining at about half the nominal limit.

| $\lambda$ (`--rate`) | nominal $\rho$ ($\mu_d = 7$) |
|---|---|
| 0.3 | 0.53 |
| 0.4 | 0.70 |
| 0.5 | 0.88 |

### 3c. Variant: uniform demand (`uniform_demand`, `uniform_demand_online`)

The durations are the same as in 3b. Each resource's demand is drawn uniformly:
```math
u_{j,r} \sim U\lbrace 1,\dots,100\rbrace \quad \text{i.i.d. over } j \text{ and } r, \qquad \mathbb{E}[u_r] = 50.5
```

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
r_t = -\,\big|\lbrace\, j : a_j \le t < s_j + d_j \,\rbrace\big|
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
