# CoreSense — Full Project Context & Handoff

> **Read this first on the Windows laptop.** It covers what the project is, how it is built, how to run it, what results to expect, the known issues, and how to demo and defend it. You can also paste this file into an AI assistant (Claude Code, etc.) on the Windows machine to continue the work.

---

## 1. Project summary

| Item | Value |
|---|---|
| **Title** | CoreSense: An AI-Driven Framework for Multicore CPU Telemetry Analysis, Anomaly Detection, and Reinforcement-Learning-Based Thread Scheduling |
| **Short title** | AI-Driven Multicore CPU Management using Telemetry Logs and Reinforcement Learning |
| **Course** | Multicore Architecture and Processing |
| **Theme** | AI integration with the CPU and CPU logs |
| **Demo machine** | Windows 10/11 laptop · Intel Core i7 · NVIDIA GTX GPU |
| **Built / tested on** | macOS (Apple M3 Pro), as a pilot. **Not yet run on Windows.** |
| **Language / stack** | Python 3.11–3.12 · psutil · PyTorch (CUDA) · scikit-learn · Gymnasium · Stable-Baselines3 (PPO) · Streamlit · Plotly · NVML (`nvidia-ml-py`) |

### Problem
Multicore CPUs (and Intel hybrid P-core/E-core chips) are scheduled by fixed OS heuristics that:
1. don't learn from workload behaviour or anticipate load changes,
2. ignore shared-cache / memory-bandwidth contention between cores,
3. don't detect abnormal behaviour (runaway threads, process floods, memory leaks, cache thrashing, GPU crypto-mining).

Meanwhile the CPU constantly produces telemetry that is only used for simple threshold alarms.

### Idea
Use AI to **read CPU telemetry logs → learn normal behaviour → detect anomalies → forecast per-core load → make better scheduling decisions**, evaluated on a model of the demo laptop's real processor topology.

---

## 2. Architecture

```
┌──────────────┐   ┌─────────────────┐   ┌──────────────────┐   ┌─────────────┐
│ 1. Telemetry │──▶│ 2. AI Analytics │──▶│ 3/4. RL Scheduler│──▶│ 5/6. Report │
│   Collector  │   │  • LSTM forecast│   │  trace-driven    │   │  + Live     │
│  (CPU logs)  │   │  • LSTM-AE      │   │  multicore sim   │   │  Dashboard  │
└──────────────┘   └─────────────────┘   └──────────────────┘   └─────────────┘
 data/telemetry.csv   models/*.pt          results/phase4_*      paper.md
                      data/anomaly_scores.csv                     dashboard.py
```

---

## 3. Folder layout

```
CoreSense/
├── PROJECT_CONTEXT.md          ← this file
├── START_DEMO.bat              ★ one-click: setup → (train) → dashboard
├── start_demo.sh               same for macOS/Linux
├── README.md                   short quick-start
├── requirements.txt            pip deps (torch installed separately with CUDA)
├── setup_windows.bat           Phase 0: venv + torch-CUDA + deps + hw profile
├── run_all.bat                 Phases 1→5 in one go (~45–60 min)
├── run_phase1_collect.bat      25-min labelled telemetry collection
├── run_phase2_train_models.bat LSTM forecaster + LSTM-AE + baselines
├── run_phase3_baselines.bat    classic schedulers in simulator
├── run_phase4_train_rl.bat     PPO scheduler + ablation + comparison
├── run_phase5_report.bat       fills paper_template.md → paper.md
├── run_dashboard.bat           Streamlit demo on http://127.0.0.1:8501
├── dashboard.py                4-tab dashboard (live / dataset / anomaly / scheduler)
├── paper_template.md           paper text with {{placeholders}}
├── coresense/
│   ├── hwinfo.py               detects CPU model, P/E cores, SMT, RAM, NVIDIA GPU
│   ├── collector.py            TelemetrySampler (one sample) + Collector (CSV logger thread)
│   ├── workloads.py            normal workloads + 5 bounded anomaly injectors (multiprocessing)
│   ├── models.py               Scaler, derived features, LSTM forecaster, LSTM autoencoder, dynamic threshold
│   ├── simulator.py            Topology, Trace, MulticoreSim, 4 baseline schedulers
│   ├── rl_env.py               Gymnasium env (top-K candidate action), RLPolicy wrapper
│   └── evaluate.py             shared evaluation protocol (20 seeds × 3 loads)
├── scripts/
│   ├── collect_dataset.py      Phase 1 orchestrator (schedule of workloads + anomalies)
│   ├── train_models.py         Phase 2
│   ├── run_baselines.py        Phase 3
│   ├── train_rl.py             Phase 4
│   ├── make_report.py          Phase 5
│   └── inject_anomaly.py       used by dashboard "Inject anomaly" button
├── pilot_results_mac/          results from the Mac pilot (fallback)
├── data/   models/   results/  generated on the laptop (not in zip)
```

---

## 4. Windows setup & run (step by step)

### ▶ Easiest: one-click launcher
1. Install Python 3.11/3.12 (tick "Add to PATH") and update the NVIDIA driver.
2. Unzip to `C:\CoreSense` and double-click **`START_DEMO.bat`**.
   - **First run:** installs packages (5–10 min) → asks **[1] Quick (~8 min)** or **[2] Full (~50 min)** pipeline → opens the dashboard at http://127.0.0.1:8501.
   - **Every later run:** goes straight to the dashboard (press **R** within 6 s to retrain).
3. Keep the black launcher window open during the demo; press Ctrl+C in it to stop.

Do the **Full** pipeline the day before the demo. On demo day just double-click `START_DEMO.bat`.

The manual steps below do the same thing phase by phase.

### 4.1 One-time setup
1. Install **Python 3.11 or 3.12** from python.org and tick **"Add python.exe to PATH"**. (Avoid 3.13; some wheels may lag.)
2. Update the **NVIDIA driver** (GeForce Experience or nvidia.com). `nvidia-smi` in cmd should work.
3. Unzip `CoreSense.zip` to a short path without spaces, e.g. `C:\CoreSense`.
4. Double-click **`setup_windows.bat`**. Expected end of output:
   ```
   { "cpu_name": "Intel(R) Core(TM) i7-....", "p_cores": .., "e_cores": .., "gpu": {"available": true, "name": "NVIDIA GeForce GTX ...", "torch_cuda": true } }
   CUDA available: True
   ```

### 4.2 Generate results (do this the day before the demo)
- Plug in the charger, set the Windows power mode to **Best performance**, and close Chrome, games and other heavy apps.
- Double-click **`run_all.bat`** (~45–60 min). Or run the phases one by one:

| Phase | Command (inside venv) | Time | Output |
|---|---|---|---|
| 1 | `python scripts\collect_dataset.py --minutes 25` | 25 min | `data\telemetry.csv`, `data\hw_profile.json`, `data\schedule.json` |
| 2 | `python scripts\train_models.py --epochs 25` | 2–5 min (GPU) | `models\*.pt`, `models\scaler.json`, `results\phase2_*`, `data\anomaly_scores.csv` |
| 3 | `python scripts\run_baselines.py` | ~1 min | `results\phase3_baselines.json` |
| 4 | `python scripts\train_rl.py --timesteps 200000` | 2–5 min | `models\ppo_full.zip`, `models\ppo_noai.zip`, `results\phase4_*` |
| 5 | `python scripts\make_report.py` | seconds | `paper.md` |

Activate the venv manually with: `cd C:\CoreSense` then `.venv\Scripts\activate`

Quick smoke test (about 5 min total) before the full run:
```
python scripts\collect_dataset.py --minutes 4 --segment 15
python scripts\train_models.py --epochs 5
python scripts\train_rl.py --timesteps 20000
```

### 4.3 Demo
Double-click **`run_dashboard.bat`** and open **http://127.0.0.1:8501**. It is bound to localhost only.

---

## 5. Phase-by-phase technical detail

### Phase 0 — Hardware profile (`coresense/hwinfo.py`)
- CPU name via PowerShell `Get-CimInstance Win32_Processor`.
- **P/E core detection** for Intel 12th gen+: P-cores have 2 threads, E-cores have 1 thread, so
  `P = logical − physical`, `E = 2·physical − logical`. For example, i7-12700H: 14C/20T → P=6, E=8. Older i7 (e.g. 4C/8T) → P=4, E=0.
- GPU through NVML (`pynvml`): name, memory, driver; `torch.cuda.is_available()`.
- Saved to `data/hw_profile.json`; every later phase reads it.

### Phase 1 — Telemetry logs (`collector.py`, `workloads.py`, `scripts/collect_dataset.py`)
- **Sampling every 100 ms** (10 Hz). Columns: `cpu_total`, `core_0..core_N` (per logical CPU %), `freq_mhz`, `ctx_switches_ps`, `interrupts_ps`, `mem_percent`, `mem_used_gb`, `swap_percent`, `disk_read_mbps`, `disk_write_mbps`, `n_procs`, `gpu_util`, `gpu_mem_mb`, `gpu_temp_c`, `gpu_power_w`, `gpu_clock_mhz` + labels `workload`, `intensity`, `anomaly`, `is_anomaly`.
- **Schedule:** 30 s segments of random `idle / cpu / memory / io / mixed` workloads at 20–80 % intensity (duty-cycled worker processes). The first 30 % of the run is anomaly-free. After that, each segment has a 40 % chance of an injected anomaly lasting 10–18 s.
- **Anomalies (all bounded and auto-stopped):**

| Name | Emulates | How |
|---|---|---|
| `runaway_core` | infinite loop / hung thread | 1 process at 100 %, pinned to core 0 |
| `process_burst` | fork storm / malware | min(2×logical CPUs, 48) busy processes |
| `memory_leak` | leaking service | +80 MB every 0.25 s up to min(25 % RAM, 3 GB) |
| `cache_thrash` | noisy neighbour | random access over 256 MB arrays (> L3 cache) |
| `gpu_hog` | crypto-miner | CUDA 2048×2048 matmul loop + 1 CPU thread |

- Windows-safe multiprocessing: top-level worker functions and a `__main__` guard (spawn start method).

### Phase 2 — AI analytics (`models.py`, `scripts/train_models.py`)
- **Features:** all metrics except drift-prone absolute levels (`n_procs`, `mem_used_gb`, `gpu_mem_mb`), plus derived `mem_growth_mbps` and `proc_spawn_ps`. Transformed with `log1p` and z-score using normal training data only. Constant columns are dropped automatically.
- **Split:** first 60 % of time = train, last 40 % = test (time-ordered, no leakage).
- **2a LSTM forecaster:** input = last 30 samples (3 s) → output = mean load of each core over the next 10 samples (1 s). 2-layer LSTM (64) + MLP head. It predicts the residual vs current load, and the head is zero-initialised so it starts exactly at persistence. Uses validation early stopping (last 20 % of the train period). Baselines: persistence, 3 s moving average. Metrics: RMSE, MAE (in %).
- **2b LSTM autoencoder:** window = 20 samples (2 s); encoder LSTM(64) → latent 16 → decoder LSTM(64). Trained only on normal windows. Score = EWMA(α=0.3) of reconstruction MSE. **Dynamic threshold** (after Hundman et al. KDD'18): ε = μ + zσ, with z ∈ [2,10] chosen to maximise the relative drop in mean and std of the errors when points above ε are removed, penalised by the number flagged.
- **Baselines:** Isolation Forest (on window last/mean/std features, threshold = 99th percentile of validation scores); rule monitor (CPU > 90 % or MEM > 90 %).
- **Metrics:** Precision, Recall, F1, ROC-AUC, event-level recall, mean detection delay (s), per-anomaly-type detection rate, false-positive rate.
- Exports `data/anomaly_scores.csv` (score ÷ threshold, plus forecasts per core) for the RL scheduler.

### Phase 3 — Trace-driven multicore simulator (`simulator.py`)
- **Topology from the hardware profile:** P-core = 2 SMT threads (speed 1.0; ×0.62 when the sibling thread is busy), E-core = 1 thread (speed 0.6). Windows enumerates P-threads first, then E-cores.
- **Contention:** progress rate × (1 − 0.45 · m_i · Σ_{j≠i} m_j / N), where m = memory intensity; `cache_thrash` periods add extra pressure.
- **Background load** per logical CPU is replayed from the real `telemetry.csv`, so the anomalies genuinely steal capacity.
- **Energy:** per physical core, idle→active W (P: 0.6→6.5, E: 0.15→1.8), scaled by utilisation.
- **Tasks:** Poisson arrivals tuned to offered load ρ; log-normal work sizes (mean 0.8 s); 45 % CPU-bound, 30 % memory-bound, 25 % mixed. 100 ms ticks.
- **Baselines:** Round-Robin · Least-Loaded (least queued work) · CFS-like (idle CPU with lowest utilisation, else shortest utilisation-weighted queue) · Contention-Aware (min estimated finish time incl. speed, background load, contention; Zhuravlev ASPLOS'10).
- **Evaluation protocol:** 20 fixed seeds (100–119) × loads 50 / 75 / 90 %, 300 tasks per episode. Metrics: average and p95 turnaround, wait, slowdown, energy (J), load imbalance, % of tasks placed on a hot CPU.

### Phase 4 — RL scheduler (`rl_env.py`, `scripts/train_rl.py`)
- **Action:** choose among the **top-4 candidate CPUs** ranked by contention-aware estimated finish time, i.e. the agent learns when to deviate from greedy. Choosing among all CPUs from scratch failed badly in testing (~30× worse).
- **Observation per candidate (10):** relative est. finish, absolute est. finish, queued work, queue length, background load, **LSTM forecast**, forecast − current, running-task memory intensity, core speed, SMT-sibling busy. **Global (4):** task size, task memory intensity, **LSTM-AE anomaly score**, memory pressure.
- **Reward:** −0.1 · (Σ tasks-in-system × Δt + 0.02 · ΔEnergy), whose episode sum equals −(total turnaround + β·energy), as in DeepRM.
- **PPO:** MLP 128×128, lr 3e-4, γ 0.95, entropy 0.005, clip 0.2, 4 parallel envs, loads sampled from [0.5, 0.95], runs on CPU (small MLPs are faster on CPU than on GPU).
- **Stabilisation:** (1) a 1-epoch behaviour-cloning warm start imitating the contention-aware choice; (2) evaluation every 20k steps on **validation seeds 500–505** (disjoint from test seeds), keeping the best checkpoint.
- **Variants:** `RL-CoreSense (ours)` = with forecast + anomaly inputs; `RL-no-AI (ablation)` = those inputs zeroed.

### Phase 5 — Report (`scripts/make_report.py`, `paper_template.md`)
Fills hardware table, dataset stats, forecast/anomaly/per-type/scheduler tables and headline sentences into `paper.md` (IEEE-style sections: Abstract, Introduction, Related Work, Design, Results, Discussion, Limitations, Conclusion, 11 references). Figures: `results/phase2_forecast.png`, `results/phase2_anomaly.png`, `results/phase4_comparison.png`.

### Phase 6 — Dashboard (`dashboard.py`)
Tabs:
1. **Live Monitor:** per-core bar chart (P/E coloured) + red dots for the LSTM forecast of the next second, KPIs (CPU, MEM, ctx-switch/s, GPU util/temp), live LSTM-AE anomaly score with a threshold line, a ✅/🚨 status banner, and an **"Inject anomaly (15 s)"** button.
2. **Telemetry Dataset:** CPU/MEM timeline with anomalies marked, a per-core heatmap, and per-anomaly averages.
3. **Anomaly Detection:** metrics tables + figures.
4. **Scheduler:** results per load + figure, plus a **"Simulate"** button (pick policy / load / seed).

---

## 6. Mac pilot results (for reference only; laptop numbers will differ)
Dataset: 4,214 samples (7 min), 16.8 % anomalous, 12 cores.

**Forecast (1 s ahead):** LSTM RMSE 14.7 % · Persistence 14.1 % · Moving avg 16.1 %, so roughly a tie with persistence.

**Anomaly detection:**

| Detector | P | R | F1 | AUC | Event recall | Delay |
|---|---|---|---|---|---|---|
| LSTM-AE (ours) | 0.55–0.69 | 0.69–0.73 | 0.62–0.71 | 0.84–0.89 | 0.75–1.00 | 0.2–1.5 s |
| Isolation Forest | 0.75 | 0.62 | 0.68 | 0.84 | 0.75 | 0.17 s |
| Rule CPU/MEM>90 % | 0.95 | 0.51 | 0.67 | 0.91 | 0.75 | 1.03 s |

Per type: process_burst ≈ 100 %, cache_thrash 70–88 %, memory_leak ≈ 0–8 % (old slow leak; the faster leak is detected live with a score of 1.27×).

**Scheduling (avg turnaround, s; lower = better):**

| Load | Round-Robin | Least-Loaded | CFS-like | Contention-Aware | RL-CoreSense | RL-no-AI |
|---|---|---|---|---|---|---|
| 50 % | 3.54 | 2.05 | 1.94 | 1.87 | 1.87 | **1.84** |
| 75 % | 5.34 | 3.00 | 3.06 | 2.90 | 2.92 | **2.84** |
| 90 % | 6.27 | 3.67 | 3.77 | 3.63 | 3.66 | **3.56** |

---

## 7. Known issues & honest caveats (be ready for these in the viva)
1. **Not yet run on Windows.** All code is cross-platform and auto-detects hardware, but expect possible small fixes on first run.
2. **Pilot dataset is small** (7 min). The 25-min laptop run should improve the models.
3. **The forecaster ≈ persistence** at a 1 s horizon. CPU load is highly autocorrelated, so this is expected. The residual design guarantees it isn't worse on validation data.
4. **The AI signals didn't help the RL scheduler in the pilot:** the no-AI ablation was slightly better. Report whatever the laptop gives, honestly; the ablation is there to measure exactly this.
5. **PPO is run-to-run variable;** validation checkpoint selection mitigates this. You can re-run Phase 4 and report the mean of several runs if time allows.
6. **Scheduling is simulated** (trace-driven), not inside the Windows kernel. Future work: a user-space affinity controller (`SetThreadAffinityMask`) or Linux `sched_ext`.
7. On Windows, `psutil.cpu_freq().current` often reports a fixed base clock, so frequency is a weak feature. CPU temperature isn't available without admin tools, so only the GPU temperature is used.
8. Avoid opening other heavy apps during Phase 1; they become "normal" background in the dataset.

---

## 8. Troubleshooting (Windows)

| Symptom | Fix |
|---|---|
| `'python' is not recognized` | Reinstall Python with "Add to PATH", or edit the .bat files to use `py` instead of `python` |
| `CUDA available: False` | Update the NVIDIA driver; check `nvidia-smi`; reinstall torch: `pip install torch --index-url https://download.pytorch.org/whl/cu121` (try `cu118` for older drivers). The project still works on CPU, just slower in Phase 2 |
| GPU columns all 0 / `gpu.available: false` | `pip install nvidia-ml-py`; the driver must be installed. `gpu_hog` falls back to `process_burst` without a GPU |
| PowerShell blocked / CPU name "Unknown" | Harmless; only affects the displayed name |
| Antivirus flags `process_burst` / `memory_leak` | Allow the folder; these are bounded test loads |
| `streamlit` page blank | Use http://127.0.0.1:8501, and wait about 10 s on first load |
| Live monitor always shows 🚨 | Drift: retrain Phase 2 on the laptop (models must be trained on the same machine), and close extra apps |
| Phase 4 RL worse than baselines | Re-run `run_phase4_train_rl.bat` (variance) or increase `--timesteps 400000` |
| Laptop very slow during Phase 1 | Expected (it is stress-testing). Use `--minutes 15` if needed |

---

## 9. Demo script (5–7 minutes)
1. **Problem (30 s):** OS schedulers are fixed heuristics; CPU logs are unused; anomalies go unnoticed.
2. **Hardware (20 s):** dashboard header shows the i7 (P/E cores, threads) and the GTX GPU.
3. **Live Monitor (2 min):** start monitoring and show per-core load, the forecast dots and a ✅ Normal status → choose `process_burst` → **Inject** → the score crosses the threshold and the banner turns 🚨 → it recovers after 15 s. Repeat with `gpu_hog` to show GPU utilisation and temperature rising.
4. **Dataset tab (30 s):** 25 minutes of labelled logs and the per-core heatmap.
5. **Anomaly tab (1 min):** LSTM-AE vs Isolation Forest vs the rule monitor; the rule monitor is late and misses contention-type anomalies.
6. **Scheduler tab (1.5 min):** the comparison table and figure; click Simulate with Round-Robin, then with RL, at 90 % load.
7. **Conclusion and future work (30 s).**

---

## 10. Likely viva questions & answers
- **Why an LSTM autoencoder?** Telemetry is multivariate and temporal. The autoencoder learns normal joint patterns without needing anomaly labels, and reconstruction error measures how abnormal a window is.
- **How is the threshold chosen without labels?** With the Hundman et al. non-parametric dynamic threshold (Section 5, Phase 2).
- **Why not schedule over all cores directly with RL?** The action space was too large and learning was unstable (~30× worse in tests). The top-K candidate design is a structured action space that keeps the RL agent close to a strong heuristic, and it learns where deviating pays off.
- **What is SMT and why model it?** Hyper-Threading: two logical threads share one physical core's execution units, so each runs slower (~0.62×) when both are busy.
- **P-core vs E-core?** Intel hybrid architecture (Alder Lake+): P-cores are fast with HT; E-cores are smaller, slower and more power-efficient.
- **What is contention?** Co-running memory-intensive tasks compete for the shared L3 cache and memory bandwidth, which slows each other down (Zhuravlev ASPLOS'10).
- **Why is the reward the number of tasks in the system?** Its sum over time equals total turnaround time (Little's law / DeepRM).
- **Why simulate instead of changing the real scheduler?** For safety, repeatability, and fair comparison on identical seeded workloads. The simulator is driven by real logs and the real topology.
- **Is the evaluation fair?** All policies run the same 20 seeded episodes; RL checkpoint selection uses separate validation seeds.

---

## 11. Research papers (free links)
1. Zhuravlev et al., *Addressing Shared Resource Contention in Multicore Processors via Scheduling*, ASPLOS 2010 — https://dl.acm.org/doi/10.1145/1736020.1736036
2. Ipek et al., *Self-Optimizing Memory Controllers: An RL Approach*, ISCA 2008 — https://www.csl.cornell.edu/~martinez/doc/isca08.pdf
3. Mao et al., *Resource Management with Deep RL (DeepRM)*, HotNets 2016 — https://people.csail.mit.edu/alizadeh/papers/deeprm-hotnets16.pdf
4. Mao et al., *Learning Scheduling Algorithms for Data Processing Clusters (Decima)*, SIGCOMM 2019 — https://arxiv.org/abs/1810.01963
5. Schulman et al., *Proximal Policy Optimization*, 2017 — https://arxiv.org/abs/1707.06347
6. Mnih et al., *Playing Atari with Deep RL (DQN)*, 2013 — https://arxiv.org/abs/1312.5602
7. Du et al., *DeepLog*, CCS 2017 — https://www.cs.utah.edu/~lifeifei/papers/deeplog.pdf
8. Meng et al., *LogAnomaly*, IJCAI 2019 — https://www.ijcai.org/proceedings/2019/658
9. Zhu et al., *Loghub*, ISSRE 2023 — https://arxiv.org/abs/2008.06448 · datasets https://github.com/logpai/loghub
10. Hundman et al., *Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic Thresholding*, KDD 2018 — https://arxiv.org/abs/1802.04431
11. Hashemi et al., *Learning Memory Access Patterns*, ICML 2018 — https://arxiv.org/abs/1803.02329

---

## 12. Remaining to-do on the laptop
- [ ] Double-click `START_DEMO.bat` → choose [1] Quick to test → confirm the dashboard opens
- [ ] Re-run `START_DEMO.bat`, press R → [2] Full (day before demo)
- [ ] Check `paper.md` numbers; add name / roll no. / guide; export to PDF (VS Code "Markdown PDF" extension, or paste into Word/Google Docs)
- [ ] Rehearse the demo (Section 9); keep the laptop plugged in
- [ ] Optional: PPT slides, multiple RL seeds, a longer dataset

## 13. Prompt to continue with an AI assistant on Windows
> "I'm continuing a project called CoreSense (context in PROJECT_CONTEXT.md in this folder). It's a Python project for my Multicore Architecture course: CPU telemetry logs → LSTM autoencoder anomaly detection + LSTM load forecaster → PPO scheduler in a trace-driven multicore simulator, with a Streamlit dashboard. It was built and tested on macOS and now runs on my Windows laptop (Intel i7 + NVIDIA GTX). Read PROJECT_CONTEXT.md and README.md, then help me with: <your task / paste error here>."
