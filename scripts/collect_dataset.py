"""Phase 1 — build the labelled multicore telemetry dataset.

Runs a randomized schedule of normal workloads (idle / cpu / memory / io /
mixed) and injects bounded anomalies, while the Collector logs telemetry
every 100 ms. The first 30 % of the run is anomaly-free (clean training
data for the anomaly detector).

Usage:
    python scripts/collect_dataset.py                 # full run (~25 min)
    python scripts/collect_dataset.py --minutes 3     # quick demo run
"""
import argparse
import json
import os
import random
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from coresense.collector import Collector  # noqa: E402
from coresense.hwinfo import save_profile  # noqa: E402
from coresense.workloads import ANOMALIES, start_anomaly, start_workload, stop_all  # noqa: E402

KINDS = ["idle", "cpu", "memory", "io", "mixed"]


def build_schedule(minutes: float, seg_s: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    n_seg = max(4, int(minutes * 60 // seg_s))
    clean = int(n_seg * 0.3)
    sched, anomaly_cycle = [], ANOMALIES * 50
    rng.shuffle(anomaly_cycle)
    for i in range(n_seg):
        kind = rng.choice(KINDS)
        seg = {"kind": kind, "intensity": 0.0 if kind == "idle" else round(rng.uniform(0.2, 0.8), 2),
               "anomaly": None}
        if i >= clean and rng.random() < 0.4:
            dur = rng.randint(max(4, seg_s // 3), max(5, int(seg_s * 0.6)))
            seg["anomaly"] = {"kind": anomaly_cycle.pop(),
                              "start": rng.randint(2, max(3, seg_s - dur - 1)), "dur": dur}
        sched.append(seg)
    return sched


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=25)
    ap.add_argument("--segment", type=int, default=30, help="segment length (s)")
    ap.add_argument("--interval", type=float, default=0.1, help="sampling interval (s)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "telemetry.csv"))
    args = ap.parse_args()

    prof = save_profile(os.path.join(ROOT, "data", "hw_profile.json"))
    print(f"CPU : {prof['cpu_name']}  ({prof['physical_cores']}C/{prof['logical_cores']}T, "
          f"P={prof['p_cores']} E={prof['e_cores']})")
    print(f"GPU : {prof['gpu'].get('name', 'none')}   RAM: {prof['ram_gb']} GB")

    sched = build_schedule(args.minutes, args.segment, args.seed)
    with open(os.path.join(ROOT, "data", "schedule.json"), "w") as f:
        json.dump(sched, f, indent=1)

    labels = {"workload": "idle", "intensity": 0.0, "anomaly": "none"}
    col = Collector(args.out, args.interval, labels)
    col.start()
    n_log, has_gpu = prof["logical_cores"], prof["gpu"].get("available", False)
    t_start = time.time()
    try:
        for i, seg in enumerate(sched):
            labels.update(workload=seg["kind"], intensity=seg["intensity"], anomaly="none")
            groups = start_workload(seg["kind"], seg["intensity"], n_log)
            an = seg["anomaly"]
            msg = f"[{i + 1:>3}/{len(sched)}] {seg['kind']:<6} int={seg['intensity']:.2f}"
            print(msg + (f"  + ANOMALY {an['kind']} @{an['start']}s for {an['dur']}s" if an else ""),
                  flush=True)
            seg_t0 = time.time()
            if an:
                time.sleep(an["start"])
                ag = start_anomaly(an["kind"], n_log, prof["ram_gb"], has_gpu)
                labels["anomaly"] = an["kind"]
                time.sleep(an["dur"])
                stop_all(ag)
                labels["anomaly"] = "none"
            time.sleep(max(0.0, args.segment - (time.time() - seg_t0)))
            stop_all(groups)
    except KeyboardInterrupt:
        print("\nInterrupted — saving what was collected.")
    finally:
        col.stop()
    print(f"\nSaved {col.rows} samples ({(time.time() - t_start) / 60:.1f} min) -> {args.out}")


if __name__ == "__main__":
    main()
