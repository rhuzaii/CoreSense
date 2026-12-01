"""Phase 5 — build paper.md from the machine's own results (tables auto-filled).

Reads data/hw_profile.json and results/phase2_metrics.json,
results/phase4_results.json and renders paper_template.md -> paper.md.
"""
import json
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(*p):
    path = os.path.join(ROOT, *p)
    return json.load(open(path)) if os.path.exists(path) else None


def md_table(rows: list[dict], cols: list[str], headers: list[str]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    for r in rows:
        out.append("| " + " | ".join("" if r.get(c) is None else
                                     (f"{r[c]:.3f}" if isinstance(r[c], float) else str(r[c]))
                                     for c in cols) + " |")
    return "\n".join(out)


def main():
    prof = load("data", "hw_profile.json")
    m2 = load("results", "phase2_metrics.json")
    m4 = load("results", "phase4_results.json") or load("results", "phase3_baselines.json")
    df = pd.read_csv(os.path.join(ROOT, "data", "telemetry.csv"), usecols=["t", "anomaly", "is_anomaly"])
    g = prof["gpu"]
    hw = (f"| Item | Value |\n|---|---|\n| OS | {prof['os']} |\n| CPU | {prof['cpu_name']} |\n"
          f"| Cores / threads | {prof['physical_cores']} / {prof['logical_cores']} "
          f"(P-cores={prof['p_cores']}, E-cores={prof['e_cores']}, SMT={prof['hyperthreading']}) |\n"
          f"| RAM | {prof['ram_gb']} GB |\n| GPU | {g.get('name', 'none')} "
          f"({g.get('memory_mb', '-')} MB, CUDA={g.get('torch_cuda')}) |")
    ds = (f"{len(df):,} samples ({df.t.max() / 60:.1f} min at 100 ms), "
          f"{df.is_anomaly.mean():.1%} anomalous; anomaly types: "
          + ", ".join(f"{k} ({v})" for k, v in df.anomaly.value_counts().items() if k != "none"))

    fc = [{"model": k, **v} for k, v in m2["forecast"].items()]
    fc_t = md_table(fc, ["model", "rmse_pct", "mae_pct"], ["Model", "RMSE (%)", "MAE (%)"])
    an_t = md_table(m2["anomaly"], ["model", "precision", "recall", "f1", "roc_auc", "event_recall", "mean_delay_s"],
                    ["Detector", "Precision", "Recall", "F1", "ROC-AUC", "Event recall", "Mean delay (s)"])
    pt = m2["per_type"]
    pt_t = "| Anomaly | Detection rate |\n|---|---|\n" + "\n".join(f"| {k} | {v:.3f} |" for k, v in pt.items())

    sched = []
    for load_k, pols in m4.items():
        sched.append(f"\n**Offered load {float(load_k):.0%}**\n")
        rows = [{"policy": n, **v} for n, v in pols.items()]
        sched.append(md_table(rows, ["policy", "avg_turnaround_s", "p95_turnaround_s", "avg_wait_s",
                                     "avg_slowdown", "energy_j", "load_imbalance"],
                              ["Scheduler", "Avg TAT (s)", "p95 TAT (s)", "Avg wait (s)",
                               "Slowdown", "Energy (J)", "Imbalance"]))
    # headline numbers vs best classic scheduler at 75 % load
    k75 = "0.75" if "0.75" in m4 else list(m4)[0]
    pols = m4[k75]
    classic = {n: v for n, v in pols.items() if not n.startswith("RL")}
    best_c = min(classic, key=lambda n: classic[n]["avg_turnaround_s"])
    ours = pols.get("RL-CoreSense (ours)")
    ablate = pols.get("RL-no-AI (ablation)")
    rr = pols.get("Round-Robin")

    def pct(a, b):
        return f"{100 * (b - a) / b:+.1f}%"
    if ours:
        head = (f"At 75 % offered load, RL-CoreSense achieves an average turnaround of "
                f"{ours['avg_turnaround_s']:.3f} s and slowdown of {ours['avg_slowdown']:.2f} "
                f"(vs {best_c}: {classic[best_c]['avg_turnaround_s']:.3f} s / {classic[best_c]['avg_slowdown']:.2f}; "
                f"turnaround change {pct(ours['avg_turnaround_s'], classic[best_c]['avg_turnaround_s'])} "
                f"[positive = better], slowdown change {pct(ours['avg_slowdown'], classic[best_c]['avg_slowdown'])}). "
                f"Against Round-Robin it improves turnaround by {pct(ours['avg_turnaround_s'], rr['avg_turnaround_s'])}. "
                f"Removing the AI signals (ablation) changes turnaround to {ablate['avg_turnaround_s']:.3f} s.")
    else:
        head = "RL results not available yet — run Phase 4."
    best_det = max(m2["anomaly"], key=lambda r: r["f1"])
    ours_det = m2["anomaly"][0]
    det_head = (f"The LSTM autoencoder reaches F1 = {ours_det['f1']:.3f}, ROC-AUC = {ours_det['roc_auc']:.3f} "
                f"and detects {ours_det['event_recall']:.0%} of anomaly events with a mean delay of "
                f"{ours_det['mean_delay_s']} s (best F1 overall: {best_det['model']}, {best_det['f1']:.3f}).")

    tpl = open(os.path.join(ROOT, "paper_template.md")).read()
    out = (tpl.replace("{{HW_TABLE}}", hw).replace("{{DATASET}}", ds).replace("{{FC_TABLE}}", fc_t)
           .replace("{{AN_TABLE}}", an_t).replace("{{PT_TABLE}}", pt_t)
           .replace("{{SCHED_TABLES}}", "\n".join(sched)).replace("{{HEADLINE}}", head)
           .replace("{{DET_HEADLINE}}", det_head).replace("{{CPU}}", prof["cpu_name"])
           .replace("{{GPU}}", g.get("name", "no NVIDIA GPU")))
    with open(os.path.join(ROOT, "paper.md"), "w") as f:
        f.write(out)
    print("Wrote paper.md")


if __name__ == "__main__":
    main()
