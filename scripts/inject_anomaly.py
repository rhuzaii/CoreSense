"""Inject one bounded anomaly for N seconds (used by the dashboard demo button).

    python scripts/inject_anomaly.py --kind process_burst --seconds 15
"""
import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from coresense.hwinfo import load_profile  # noqa: E402
from coresense.workloads import ANOMALIES, start_anomaly, stop_all  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=ANOMALIES, required=True)
    ap.add_argument("--seconds", type=float, default=15)
    a = ap.parse_args()
    prof = load_profile(os.path.join(ROOT, "data", "hw_profile.json"))
    g = start_anomaly(a.kind, prof["logical_cores"], prof["ram_gb"], prof["gpu"].get("available", False))
    print(f"Injected {a.kind} for {a.seconds}s", flush=True)
    try:
        time.sleep(a.seconds)
    finally:
        stop_all(g)
