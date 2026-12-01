# CoreSense
**An AI-Driven Framework for Multicore CPU Telemetry Analysis, Anomaly Detection, and Reinforcement-Learning-Based Thread Scheduling**

Target demo machine: Windows 10/11 laptop, Intel Core i7 (any gen; 12th gen+ hybrid P/E cores auto-detected), NVIDIA GTX GPU (CUDA used for LSTM training + GPU telemetry via NVML).

## Pipeline
| Phase | Script | Output |
|---|---|---|
| 0 Setup | `setup_windows.bat` | venv, PyTorch-CUDA, `data/hw_profile.json` |
| 1 Telemetry logs | `run_phase1_collect.bat` (~25 min) | `data/telemetry.csv` — 100 ms per-core CPU, memory, ctx-switch, disk, GPU metrics, labelled workloads + injected anomalies |
| 2 AI analytics | `run_phase2_train_models.bat` | LSTM load forecaster, LSTM-Autoencoder anomaly detector vs Isolation Forest / rule baseline → `results/phase2_*` |
| 3 Simulator + baselines | `run_phase3_baselines.bat` | Trace-driven multicore simulator (P/E cores, SMT, shared-cache contention) with Round-Robin, Least-Loaded, CFS-like, Contention-Aware → `results/phase3_baselines.json` |
| 4 RL scheduler | `run_phase4_train_rl.bat` | PPO scheduler using forecast + anomaly signals, plus ablation → `results/phase4_*` |
| 5 Report | `run_phase5_report.bat` | `paper.md` with tables filled from this machine's results |
| 6 Demo | `run_dashboard.bat` | Streamlit dashboard at http://127.0.0.1:8501 (live monitor, anomaly injection, results, simulator) |

`run_all.bat` runs phases 1–5 back to back (~45–60 min). `pilot_results_mac/` holds results from the Mac pilot run as a fallback.

## ▶ One-click demo (Windows)
Double-click **`START_DEMO.bat`**. First run: installs everything, asks Quick (~8 min) or Full (~50 min) pipeline, then opens the dashboard in your browser. Later runs: opens the dashboard straight away (press **R** within 6 s to retrain). Mac/Linux: `./start_demo.sh`.

## Windows quick start (manual)
1. Install Python 3.11 or 3.12 (python.org, tick **Add to PATH**) and an up-to-date NVIDIA driver.
2. Copy the `CoreSense` folder to the laptop (without `.venv`).
3. Double-click `setup_windows.bat` — check it prints `CUDA available: True`.
4. Plug in the charger, close heavy apps, double-click `run_all.bat`.
5. Double-click `run_dashboard.bat` for the demo.

## Project layout
```
coresense/
  hwinfo.py      hardware profile (CPU model, P/E cores, SMT, NVIDIA GPU)
  collector.py   100 ms telemetry sampler + CSV logger
  workloads.py   CPU/memory/IO/mixed workloads + bounded anomaly injectors
  models.py      LSTM forecaster, LSTM autoencoder, dynamic threshold
  simulator.py   trace-driven multicore simulator + baseline schedulers
  rl_env.py      Gymnasium env + RL policy wrapper
  evaluate.py    shared evaluation protocol (20 fixed seeds × 3 loads)
scripts/         one script per phase
dashboard.py     Streamlit demo
```

## Safety of anomaly injection
All anomalies are bounded: process burst ≤ 48 processes, memory leak ≤ min(25 % RAM, 3 GB), each lasts ≤ ~20 s and is stopped automatically. Nothing runs with admin rights.
