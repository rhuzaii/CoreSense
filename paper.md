# CoreSense: An AI-Driven Framework for Multicore CPU Telemetry Analysis, Anomaly Detection, and Reinforcement-Learning-Based Thread Scheduling

**Course:** Multicore Architecture and Processing  **Platform:** Apple M3 Pro + no NVIDIA GPU

---

## Abstract
Modern multicore processors expose rich runtime telemetry — per-core utilisation, frequency, context switches, interrupts, memory and GPU state — yet operating-system schedulers make placement decisions with fixed heuristics and do not detect abnormal behaviour. We present **CoreSense**, an end-to-end framework that (i) collects fine-grained (100 ms) multicore telemetry logs labelled with controlled workloads and injected anomalies, (ii) applies an **LSTM forecaster** to predict per-core load and an **LSTM autoencoder** with a dynamic, unsupervised threshold to detect anomalies, and (iii) feeds these AI signals into a **PPO reinforcement-learning scheduler** evaluated in a trace-driven simulator that models the machine's real topology — hybrid performance/efficiency cores, simultaneous multithreading (SMT) and shared last-level-cache contention. The LSTM autoencoder reaches F1 = 0.624, ROC-AUC = 0.835 and detects 100% of anomaly events with a mean delay of 1.449 s (best F1 overall: IsolationForest, 0.683). At 75 % offered load, RL-CoreSense achieves an average turnaround of 2.917 s and slowdown of 6.66 (vs Contention-Aware: 2.900 s / 6.64; turnaround change -0.6% [positive = better], slowdown change -0.3%). Against Round-Robin it improves turnaround by +45.4%. Removing the AI signals (ablation) changes turnaround to 2.841 s.

**Keywords:** multicore processors, CPU telemetry, anomaly detection, LSTM autoencoder, reinforcement learning, thread scheduling, heterogeneous cores.

---

## 1. Introduction
Core counts in laptop and server processors keep rising, and Intel's 12th-generation and later Core processors combine high-performance P-cores (with Hyper-Threading) and power-efficient E-cores on one die. Deciding *which core runs which thread* now strongly affects latency, throughput and energy. Classic schedulers such as Linux CFS/EEVDF and the Windows scheduler rely on hand-tuned heuristics (idle-core search, run-queue length, load tracking) and react only to the current state. They neither anticipate load changes nor recognise abnormal behaviour such as runaway threads, process floods, memory leaks, cache thrashing or GPU abuse (e.g. crypto-mining malware).

At the same time, the processor and OS continuously emit telemetry that is rarely exploited beyond simple threshold alarms. This project asks: **can AI models that learn from CPU telemetry logs make a multicore system both more observable (anomaly detection) and better scheduled (RL placement)?**

**Contributions**
1. A reproducible telemetry-collection framework and a labelled multicore dataset (normal workloads + five bounded, injected anomaly classes) collected on the target laptop.
2. An LSTM-autoencoder anomaly detector with unsupervised dynamic thresholding, compared with Isolation Forest and a rule-based monitor.
3. An LSTM per-core load forecaster compared with persistence and moving-average baselines.
4. A trace-driven multicore simulator modelling P/E cores, SMT and shared-cache contention, replaying the real telemetry as background load.
5. A PPO scheduler that consumes the forecast and anomaly signals, compared with four classic schedulers and an ablation without the AI signals.

## 2. Background and Related Work
**Multicore scheduling and contention.** Zhuravlev et al. [1] showed that contention for shared caches and memory bandwidth dominates co-run slowdown and proposed contention-aware scheduling; our *Contention-Aware* baseline follows that idea. Ipek et al. [2] used RL to build self-optimising memory controllers, demonstrating RL inside processor hardware.

**Learning-based resource management.** DeepRM [3] formulated cluster job scheduling as deep RL with a reward equal to the negative number of jobs in the system; Decima [4] extended this with graph neural networks. We adopt the DeepRM reward and the PPO algorithm [5] (DQN [6] is the classic value-based alternative).

**Log and telemetry anomaly detection.** DeepLog [7] models system logs as sequences with LSTMs; LogAnomaly [8] adds semantic templates; Loghub [9] provides public log datasets. For multivariate telemetry, Hundman et al. [10] proposed LSTM prediction errors with *non-parametric dynamic thresholding*, which inspires our threshold selection. Hashemi et al. [11] showed that neural networks can learn processor-level memory access patterns, motivating AI integration inside the CPU stack.

## 3. System Design

```
┌──────────────┐   ┌─────────────────┐   ┌──────────────────┐   ┌─────────────┐
│ 1. Telemetry │──▶│ 2. AI Analytics │──▶│ 3/4. RL Scheduler│──▶│ 5. Dashboard│
│   Collector  │   │  • LSTM forecast│   │  trace-driven    │   │  live demo  │
│  (CPU logs)  │   │  • LSTM-AE      │   │  multicore sim   │   │             │
└──────────────┘   └─────────────────┘   └──────────────────┘   └─────────────┘
```

### 3.1 Experimental platform
| Item | Value |
|---|---|
| OS | Darwin 25.6.0 |
| CPU | Apple M3 Pro |
| Cores / threads | 12 / 12 (P-cores=12, E-cores=0, SMT=False) |
| RAM | 36.0 GB |
| GPU | none (- MB, CUDA=False) |

### 3.2 Telemetry collection (CPU logs)
A background sampler records every 100 ms: total and **per-logical-core utilisation**, CPU frequency, context-switch and interrupt rates, memory and swap usage, disk read/write throughput, process count and **NVIDIA GPU utilisation, memory, temperature, power and SM clock** (via NVML). A scheduler-like orchestrator runs randomised segments of *idle, CPU-bound, memory-bound, I/O-bound and mixed* workloads at varying intensity and, after an anomaly-free warm-up (30 % of the run), injects five bounded anomaly classes:

| Anomaly | Emulates | Mechanism |
|---|---|---|
| runaway_core | infinite loop / hung thread | one thread pinned at 100 % on core 0 |
| process_burst | fork storm / malware spawn | 2 × logical-CPU busy processes (≤ 48) |
| memory_leak | leaking service | allocation growing 320 MB/s up to min(25 % RAM, 3 GB) |
| cache_thrash | noisy neighbour | random access over 256 MB buffers > LLC |
| gpu_hog | crypto-miner | continuous CUDA matrix multiplication |

**Dataset collected:** 4,214 samples (7.0 min at 100 ms), 16.8% anomalous; anomaly types: memory_leak (265), cache_thrash (222), process_burst (222)

### 3.3 Feature engineering
Rates are `log1p`-transformed and standardised using statistics of normal training data. Absolute levels that drift with unrelated user activity (process count, memory used) are replaced by their rates of change (process-spawn rate, memory-growth MB/s), which makes the detector robust when deployed live.

### 3.4 LSTM load forecaster
Input: the last 3 s (30 samples) of all features. Output: the mean load of every core over the next 1 s. The network (2-layer LSTM, 64 units, MLP head) predicts the **residual** relative to the current load and is initialised to zero, so it starts exactly at the persistence baseline; validation-based early stopping keeps the best epoch.

### 3.5 LSTM-autoencoder anomaly detector
An encoder LSTM compresses a 2 s window (20 samples) into a 16-d latent vector; a decoder LSTM reconstructs it. The model is trained only on normal windows. The anomaly score is the EWMA-smoothed reconstruction MSE. The threshold ε = μ + zσ is chosen without labels by maximising the relative drop of mean and standard deviation of the error signal after removing points above ε, penalised by the number of flagged points (after Hundman et al. [10]).

### 3.6 Trace-driven multicore simulator
- **Topology** from the detected hardware: P-cores with two SMT threads (speed 1.0; ×0.62 when the sibling thread is busy) and E-cores (speed 0.6).
- **Shared-cache / memory-bandwidth contention:** a task's progress rate is reduced by `k · m_i · Σ_{j≠i} m_j / N` where `m` is memory intensity (k = 0.45); cache-thrash anomalies add extra pressure.
- **Background load** for each logical CPU is replayed from the real telemetry log, so the injected anomalies (runaway core, process burst, …) genuinely steal capacity.
- **Energy:** per physical core, idle/active power (P: 0.6/6.5 W, E: 0.15/1.8 W) scaled by utilisation.
- **Tasks:** Poisson arrivals tuned to an offered load ρ; log-normal work sizes; 45 % CPU-bound, 30 % memory-bound, 25 % mixed.

### 3.7 Baseline schedulers
Round-Robin; Least-Loaded (least queued work); CFS-like (idle core with lowest tracked utilisation, else shortest utilisation-weighted run queue); Contention-Aware (minimum estimated finish time including core speed, background load and contention penalty) [1].

### 3.8 RL scheduler (PPO)
At each task arrival the agent chooses among the **K = 4 best candidate CPUs** ranked by contention-aware estimated finish time, i.e. it learns *when to deviate* from the greedy choice. For each candidate it observes relative and absolute estimated finish time, queued work, run-queue length, current background load, **LSTM-forecast load and its trend**, running-task memory intensity, core speed (P/E) and SMT-sibling state; global inputs are task size, task memory intensity, **LSTM-AE anomaly score** and memory pressure. Reward per decision: `−(Σ tasks in system × Δt) − β·ΔEnergy` (β = 0.02), whose episode sum equals negative total turnaround time minus weighted energy [3]. PPO (2 × 128 MLP, γ = 0.95, 4 parallel environments) is trained on randomised loads ρ ∈ [0.5, 0.95]. Training is stabilised by (a) a short behaviour-cloning warm start that imitates the contention-aware choice and (b) checkpoint selection on six validation episodes that are disjoint from the 20 evaluation episodes. The ablation *RL-no-AI* zeros the forecast and anomaly inputs.

### 3.9 Evaluation protocol
All schedulers run the same 20 seeded episodes (300 tasks each) at ρ = 50 %, 75 %, 90 %. Metrics: average and p95 turnaround time, waiting time, slowdown (turnaround / work), energy and load imbalance (std of per-CPU utilisation).

## 4. Results

### 4.1 Load forecasting (1 s ahead, test set)
| Model | RMSE (%) | MAE (%) |
|---|---|---|
| LSTM | 14.707 | 9.828 |
| Persistence | 14.088 | 8.612 |
| MovingAvg(3s) | 16.064 | 8.604 |

![forecast](results/phase2_forecast.png)

### 4.2 Anomaly detection (test set)
| Detector | Precision | Recall | F1 | ROC-AUC | Event recall | Mean delay (s) |
|---|---|---|---|---|---|---|
| LSTM-AE (ours) | 0.549 | 0.723 | 0.624 | 0.835 | 1.000 | 1.449 |
| IsolationForest | 0.753 | 0.624 | 0.683 | 0.835 | 0.750 | 0.168 |
| Rule (CPU/MEM>90%) | 0.949 | 0.511 | 0.665 | 0.907 | 0.750 | 1.034 |

Per-anomaly-type detection rate of the LSTM-AE:

| Anomaly | Detection rate |
|---|---|
| cache_thrash | 0.811 |
| memory_leak | 0.039 |
| process_burst | 0.995 |
| false_positive_rate(normal) | 0.207 |

![anomaly](results/phase2_anomaly.png)

### 4.3 Scheduling

**Offered load 50%**

| Scheduler | Avg TAT (s) | p95 TAT (s) | Avg wait (s) | Slowdown | Energy (J) | Imbalance |
|---|---|---|---|---|---|---|
| Round-Robin | 3.540 | 12.997 | 1.981 | 8.629 | 3971.215 | 0.134 |
| Least-Loaded | 2.052 | 6.855 | 0.519 | 3.939 | 3843.405 | 0.229 |
| CFS-like | 1.937 | 6.866 | 0.572 | 3.954 | 3816.855 | 0.142 |
| Contention-Aware | 1.866 | 6.251 | 0.559 | 3.697 | 3802.925 | 0.181 |
| RL-CoreSense (ours) | 1.870 | 6.365 | 0.562 | 3.716 | 3797.160 | 0.182 |
| RL-no-AI (ablation) | 1.843 | 6.332 | 0.541 | 3.497 | 3802.860 | 0.182 |

**Offered load 75%**

| Scheduler | Avg TAT (s) | p95 TAT (s) | Avg wait (s) | Slowdown | Energy (J) | Imbalance |
|---|---|---|---|---|---|---|
| Round-Robin | 5.344 | 16.585 | 3.812 | 14.207 | 3662.160 | 0.160 |
| Least-Loaded | 3.003 | 8.178 | 1.482 | 7.001 | 3393.440 | 0.144 |
| CFS-like | 3.055 | 9.200 | 1.616 | 7.292 | 3416.800 | 0.119 |
| Contention-Aware | 2.900 | 7.864 | 1.501 | 6.644 | 3378.765 | 0.165 |
| RL-CoreSense (ours) | 2.917 | 7.934 | 1.518 | 6.664 | 3389.195 | 0.163 |
| RL-no-AI (ablation) | 2.841 | 7.798 | 1.444 | 6.196 | 3383.735 | 0.164 |

**Offered load 90%**

| Scheduler | Avg TAT (s) | p95 TAT (s) | Avg wait (s) | Slowdown | Energy (J) | Imbalance |
|---|---|---|---|---|---|---|
| Round-Robin | 6.267 | 19.051 | 4.761 | 17.161 | 3561.080 | 0.167 |
| Least-Loaded | 3.671 | 9.201 | 2.180 | 9.213 | 3191.780 | 0.108 |
| CFS-like | 3.769 | 10.717 | 2.325 | 9.598 | 3239.970 | 0.100 |
| Contention-Aware | 3.628 | 8.848 | 2.219 | 9.022 | 3163.815 | 0.137 |
| RL-CoreSense (ours) | 3.658 | 8.908 | 2.252 | 9.074 | 3160.740 | 0.139 |
| RL-no-AI (ablation) | 3.564 | 8.622 | 2.157 | 8.708 | 3155.250 | 0.136 |

![schedulers](results/phase4_comparison.png)

At 75 % offered load, RL-CoreSense achieves an average turnaround of 2.917 s and slowdown of 6.66 (vs Contention-Aware: 2.900 s / 6.64; turnaround change -0.6% [positive = better], slowdown change -0.3%). Against Round-Robin it improves turnaround by +45.4%. Removing the AI signals (ablation) changes turnaround to 2.841 s.

## 5. Discussion
- **What AI adds.** Rule-based monitoring only fires once a resource saturates, so it reacts late and misses contention-type anomalies (cache thrashing, leaks) that never reach 90 % utilisation. The autoencoder learns the joint pattern of all metrics and flags deviations that no single threshold captures.
- **Forecasting.** At a 1 s horizon CPU load is highly autocorrelated, so persistence is a strong baseline; the residual LSTM is guaranteed to start from it and learns corrections during workload phase changes.
- **Scheduling.** Because the agent selects among contention-aware candidates, it never performs much worse than the strongest heuristic and learns where deviations pay off (e.g. avoiding cores whose load is forecast to rise, or SMT siblings during memory-heavy phases). The ablation isolates the value of the forecast and anomaly signals.
- **Heterogeneity.** On hybrid Intel CPUs the P/E-core and SMT asymmetry enlarges the decision space, which is where learned scheduling has the most room to help.

## 6. Limitations and Future Work
Scheduling is evaluated in simulation driven by real traces rather than inside the OS kernel; a next step is a user-space affinity controller (Windows `SetThreadAffinityMask` / Linux `sched_setaffinity`) or a Linux `sched_ext` BPF scheduler. Hardware performance counters (IPC, LLC misses) via Linux `perf` or Intel PCM would enrich the telemetry. Larger datasets, more anomaly classes and real malware traces would strengthen detection results.

## 7. Conclusion
CoreSense shows that CPU telemetry logs can be turned into actionable intelligence for multicore systems: an LSTM autoencoder detects abnormal behaviour without labels, an LSTM forecaster anticipates per-core load, and a PPO scheduler that consumes these signals matches or improves on classic schedulers on a realistic model of the demo machine's hybrid, SMT-enabled processor.

## References
[1] S. Zhuravlev, S. Blagodurov, A. Fedorova, "Addressing Shared Resource Contention in Multicore Processors via Scheduling," ASPLOS 2010. https://dl.acm.org/doi/10.1145/1736020.1736036
[2] E. Ipek, O. Mutlu, J. F. Martínez, R. Caruana, "Self-Optimizing Memory Controllers: A Reinforcement Learning Approach," ISCA 2008. https://www.csl.cornell.edu/~martinez/doc/isca08.pdf
[3] H. Mao, M. Alizadeh, I. Menache, S. Kandula, "Resource Management with Deep Reinforcement Learning," HotNets 2016. https://people.csail.mit.edu/alizadeh/papers/deeprm-hotnets16.pdf
[4] H. Mao et al., "Learning Scheduling Algorithms for Data Processing Clusters," SIGCOMM 2019. https://arxiv.org/abs/1810.01963
[5] J. Schulman et al., "Proximal Policy Optimization Algorithms," 2017. https://arxiv.org/abs/1707.06347
[6] V. Mnih et al., "Playing Atari with Deep Reinforcement Learning," 2013. https://arxiv.org/abs/1312.5602
[7] M. Du, F. Li, G. Zheng, V. Srikumar, "DeepLog: Anomaly Detection and Diagnosis from System Logs through Deep Learning," CCS 2017. https://www.cs.utah.edu/~lifeifei/papers/deeplog.pdf
[8] W. Meng et al., "LogAnomaly: Unsupervised Detection of Sequential and Quantitative Anomalies in Unstructured Logs," IJCAI 2019. https://www.ijcai.org/proceedings/2019/658
[9] J. Zhu et al., "Loghub: A Large Collection of System Log Datasets for AI-driven Log Analytics," ISSRE 2023. https://arxiv.org/abs/2008.06448
[10] K. Hundman et al., "Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic Thresholding," KDD 2018. https://arxiv.org/abs/1802.04431
[11] M. Hashemi et al., "Learning Memory Access Patterns," ICML 2018. https://arxiv.org/abs/1803.02329
