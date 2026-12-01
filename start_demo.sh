#!/usr/bin/env bash
# CoreSense one-click launcher (macOS / Linux). Usage: ./start_demo.sh [quick|full]
set -e
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  python3 -m venv .venv
  .venv/bin/pip install -q --upgrade pip
  .venv/bin/pip install -q torch -r requirements.txt
fi
PY=.venv/bin/python
run_pipeline() {
  if [ "$1" = full ]; then M=25 S=30 E=25 T=200000; else M=5 S=15 E=10 T=60000; fi
  $PY scripts/collect_dataset.py --minutes $M --segment $S
  $PY scripts/train_models.py --epochs $E
  $PY scripts/run_baselines.py
  $PY scripts/train_rl.py --timesteps $T
  $PY scripts/make_report.py
}
if [ -n "$1" ]; then run_pipeline "$1"
elif [ ! -f models/ppo_full.zip ] || [ ! -f results/phase4_results.json ]; then run_pipeline quick; fi
echo "Dashboard: http://127.0.0.1:8501  (Ctrl+C to stop)"
( sleep 6; command -v open >/dev/null && open http://127.0.0.1:8501 || xdg-open http://127.0.0.1:8501 ) >/dev/null 2>&1 &
exec .venv/bin/streamlit run dashboard.py --server.address 127.0.0.1 --server.port 8501 \
  --server.headless true --browser.gatherUsageStats false
