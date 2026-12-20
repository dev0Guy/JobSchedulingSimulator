# How papers generate scheduling workloads: a reading guide

This guide covers three questions: when jobs arrive, how long they run, and how much of the machines they use. At the end there is a menu of options for our simulator.

Items marked (verify) are from secondary summaries or memory. Check the original paper before you cite them.

---

## 1. The papers

### DeepRM (Mao et al., HotNets 2016): the closest to our setup
- **What it is:** reinforcement learning for multi-resource packing on one cluster, with an image (grid) state. Our simulator follows this design.
- **Arrivals:** a Bernoulli/Poisson process with a rate parameter. The load is changed by changing the rate.
- **Job lengths:** bi-modal. Most jobs are short and a few are long. In the paper, 80% of jobs last 1–3 ticks and 20% last 10–15 ticks (verify).
- **Demand:** each job has one dominant resource, requested at a high level, and a small request on the other resource.
- **Objective:** slowdown, and completion time.
- **Why it matters for us:** the mix of short and long jobs is the reason SJF-like ordering matters. The dominant resource is the reason packing matters. Our `deeprm` workload is a copy of this.
- Paper: [DeepRM (HotNets'16)](https://people.csail.mit.edu/hongzi/content/publications/DeepRM-NENS16.pdf), [slides](https://www.cl.cam.ac.uk/~ey204/teaching/ACS/R244_2018_2019/papers/mao_HOTNETS_2016.pdf), [code fork](https://github.com/baichuns/deeprm)

### Tetris (Grandl et al., SIGCOMM 2014): multi-resource packing
- **What it is:** a heuristic that scores each placement by the dot product of the job's demand and the machine's free capacity (packing). It mixes that score with a preference for jobs with less remaining work, which is SRPT-like.
- **Workload:** production traces from Facebook and Bing. Demands vary a lot across resources, so jobs are complementary: some use mostly CPU, others mostly memory.
- **Lesson:** packing helps most when demands are complementary. When every job looks alike, packing has nothing to exploit. This is why `tetris` lost in our equal-job experiments.
- Paper: [Multi-resource Packing for Cluster Schedulers](https://microsoft.com/en-us/research/?p=166828)

### Decima (Mao et al., SIGCOMM 2019): RL with continuous arrivals
- **What it is:** a GNN scheduler for Spark jobs (DAGs). Its objective is average job completion time (JCT).
- **Workload:** TPC-H queries of different sizes, which gives heavy variation in job size. Jobs arrive continuously as a Poisson process.
- **Training trick:** the episode length is randomized and grows during training (a curriculum). This handles the problem that open-ended arrivals make returns unbounded.
- **Results:** 21% better JCT than tuned heuristics, and 32% better than Graphene in the multi-resource setting.
- **Lesson:** RL beats heuristics most clearly when jobs are heterogeneous and arrive continuously, not in a fixed batch.
- Paper: [arXiv 1810.01963](https://arxiv.org/pdf/1810.01963), [slides](https://web.mit.edu/decima/content/sigcomm-19-slides.pdf)

### Lublin & Feitelson (JPDC 2003): the classic synthetic HPC model
- **Runtime:** a hyper-Gamma distribution, which mixes two Gammas. The mixing probability depends on job size, so **bigger jobs tend to run longer**. That is a correlation between size and runtime.
- **Arrivals:** a daily cycle, busy during the day and quiet at night (verify the exact form).
- **Load:** controlled separately from the cycle.
- Paper and code: [Parallel Workloads Archive models](https://www.cs.huji.ac.il/labs/parallel/workload/models.html), [paper TR](https://www.cse.huji.ac.il/~feit/papers/Rigid01TR.pdf), [PyPI port `parallelworkloads`](https://socket.dev/pypi/package/parallelworkloads/overview/0.1.3)

### Real cloud traces (Google 2011/2019, Alibaba, Azure)
- **Heavy tails everywhere:** in Google's trace, the top 1% of jobs use over 99% of resources. 80% of Google jobs finish in under 12 minutes, while a few run for the whole trace.
- **Arrivals:**
  - Roughly Poisson over short windows.
  - Google shows little daily cycle. Azure and some others show a strong one.
  - Alibaba and Google arrival rates are fairly stable over the day.
- **Fitted models:** a 2026 paper fits bounded Pareto distributions to inter-arrival times, lifetimes and resource requests in both the Alibaba GPU trace and the Google 2019 trace.
- **Caveat:** results from one trace often do not carry over to another cluster.
- Sources:
  - [Survey of measurement-based allocation (arXiv 2408.09497)](https://arxiv.org/pdf/2408.09497)
  - [CMU PDL trace study](https://www.pdl.cmu.edu/ftp/CloudComputing/CMU-PDL-17-104.pdf)
  - [ATC'18 cloud study](https://www.pdl.cmu.edu/ftp/CloudComputing/cloudstudy_atc18.pdf)
  - [Kubernetes placement plugin (bounded Pareto fits)](https://arxiv.org/pdf/2608.06987)
  - [Workflow Trace Archive](https://arxiv.org/pdf/1906.07471)
  - [BiDAl trace analyzer](https://arxiv.org/pdf/1410.1309)

---

## 2. What the papers agree on

| Property | What the literature uses | What we use now |
|---|---|---|
| Arrival process | Poisson, sometimes with a daily cycle or bursts | batch at tick 0, or Poisson (`online_fixed`, `deeprm`) |
| Load | Set by the arrival rate, often reported as offered load ρ = rate × mean work ÷ capacity, swept from 0.3 to above 1 | a fixed rate |
| Duration | Heavy-tailed or bi-modal: many short jobs, a few long ones | all 5 ticks, or half the jobs 1–4 ticks |
| Demand | Varies by resource, with a dominant resource and complementary jobs | uniform 15–55 on both resources |
| Size vs. duration | Positively correlated in HPC (Lublin) | independent |
| Metric | average JCT, slowdown, utilization, makespan | completion, wait, makespan, usage |

---

## 3. Why this matters for "can PPO beat sjf?"

- **When jobs differ only in length, sjf is close to optimal for average completion time.** On one machine with all jobs present, SPT is optimal. A learned policy then has little room to win. That matches our mixed result: PPO about equal to sjf.
- **Learning beats heuristics when no single rule fits.** Two such cases:
  - Packing and length pull in different directions: a short but huge job versus a long but small one.
  - The load changes over time: bursts, or busy and quiet periods. A learned policy can then hold resources back or pack ahead.
- **Load matters a lot.** At low load every policy is about equal, because there is no queue. At high load, close to 1, ordering decisions dominate. Papers sweep the load and show curves, not single points.

---

## 4. A menu for our workload (pick one or two)

1. **Bi-modal durations, as in DeepRM:** 80% of jobs 1–3 ticks, 20% 10–15 ticks. Cheap to add, and standard.
2. **Dominant-resource demands:** each job is high on one resource (50–90) and low on the other (5–20). This makes packing (`tetris`) relevant.
3. **Size–duration correlation:**
   - Anti-correlated: big jobs are short. This creates a conflict between sjf and packing, which is the best way to make learning matter.
   - Positively correlated: the HPC-realistic version (Lublin).
4. **Load sweep:** compute ρ and run ρ ∈ {0.5, 0.7, 0.9, 1.1}. Report curves of completion time against load.
5. **Bursty or cyclic arrivals:** alternate rates between λ_high and λ_low, which is an MMPP or a sine-modulated Poisson. This tests whether the policy plans ahead.
6. **Heavy-tailed durations:** bounded Pareto, as in the Google and Alibaba fits. This is the most realistic option, but it is noisy and needs many episodes.

**Recommended starting point:**
- Combine (1) and (2): this gives DeepRM-like jobs.
- Add (4): run it under a load sweep.
- Then try (3, anti-correlated) as the stress test where the sjf rule and the packing rule disagree.
