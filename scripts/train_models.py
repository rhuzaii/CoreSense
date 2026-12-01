"""Phase 2 — train + evaluate the AI analytics models.

  2a  LSTM per-core load forecaster  vs  persistence / moving-average baselines
  2b  LSTM autoencoder anomaly detector (dynamic threshold)
      vs  Isolation Forest  vs  rule-based threshold monitor

Outputs: models/*.pt, models/scaler.json, results/phase2_*.{json,png},
         data/anomaly_scores.csv (used by the Phase 4 RL scheduler).
"""
import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.ensemble import IsolationForest  # noqa: E402
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from coresense import models as M  # noqa: E402

W_FC, H_FC = 30, 10   # forecaster: 3 s history -> mean load over next 1 s
W_AE = 20             # autoencoder window: 2 s


def event_metrics(y_true, y_pred, t):
    """Event-level recall and mean detection delay (s) per contiguous anomaly."""
    events, i = [], 0
    while i < len(y_true):
        if y_true[i]:
            j = i
            while j < len(y_true) and y_true[j]:
                j += 1
            hit = np.where(y_pred[i:j])[0]
            events.append((bool(len(hit)), t[i + hit[0]] - t[i] if len(hit) else None))
            i = j
        else:
            i += 1
    det = [d for ok, d in events if ok]
    return {"events": len(events), "event_recall": len(det) / max(1, len(events)),
            "mean_delay_s": float(np.mean(det)) if det else None}


def scores(name, y, pred, score, t):
    out = {"model": name,
           "precision": precision_score(y, pred, zero_division=0),
           "recall": recall_score(y, pred, zero_division=0),
           "f1": f1_score(y, pred, zero_division=0),
           "roc_auc": roc_auc_score(y, score) if len(set(y)) > 1 else None}
    out.update(event_metrics(y, pred, t))
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "telemetry.csv"))
    ap.add_argument("--epochs", type=int, default=25)
    args = ap.parse_args()
    torch.manual_seed(0)
    np.random.seed(0)
    os.makedirs(os.path.join(ROOT, "models"), exist_ok=True)
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    print("Device:", M.device())

    df = M.add_derived(pd.read_csv(args.data))
    feats, cores = M.feature_columns(df), M.core_columns(df)
    n = len(df)
    split = int(n * 0.6)
    train_df = df.iloc[:split]
    scaler = M.Scaler(feats).fit(train_df[train_df.is_anomaly == 0])
    scaler.save(os.path.join(ROOT, "models", "scaler.json"))
    X = scaler.transform(df)
    y = df.is_anomaly.to_numpy()
    t = df.t.to_numpy()
    print(f"Samples={n}  features={len(feats)}  cores={len(cores)}  anomaly_rate={y.mean():.3f}")

    # ---------------- 2a: forecaster ----------------
    print("\n[2a] LSTM load forecaster")
    load = df[cores].to_numpy(np.float32) / 100.0
    Xw, last = M.windows(X[:-H_FC], W_FC)
    Y = np.stack([load[i + 1:i + 1 + H_FC].mean(0) for i in last])
    D = Y - load[last]            # residual target: change from current load
    tr = last < split
    fc = M.LSTMForecaster(len(feats), len(cores))
    tri = np.where(tr)[0]
    cut = int(len(tri) * 0.8)            # last 20 % of training period = validation
    fit, val = tri[:cut], tri[cut:]
    M.train(fc, Xw[fit], D[fit], epochs=args.epochs, lr=5e-4, wd=1e-4, name="forecaster",
            val=(Xw[val], D[val]))
    pred = np.clip(load[last[~tr]] + M.predict(fc, Xw[~tr]), 0, 1)
    Yte = Y[~tr]
    persist = load[last[~tr]]
    movavg = np.stack([load[i - W_FC + 1:i + 1].mean(0) for i in last[~tr]])

    def err(p):
        return {"rmse_pct": round(float(np.sqrt(((p - Yte) ** 2).mean())) * 100, 3),
                "mae_pct": round(float(np.abs(p - Yte).mean()) * 100, 3)}
    fc_res = {"LSTM": err(pred), "Persistence": err(persist), "MovingAvg(3s)": err(movavg)}
    for k, v in fc_res.items():
        print(f"  {k:<14} RMSE={v['rmse_pct']:.2f}%  MAE={v['mae_pct']:.2f}%")
    torch.save({"state": fc.state_dict(), "n_in": len(feats), "n_out": len(cores),
                "W": W_FC, "H": H_FC, "residual": True}, os.path.join(ROOT, "models", "forecaster.pt"))

    fig, ax = plt.subplots(figsize=(11, 3.5))
    k = min(1500, len(Yte))
    ax.plot(Yte[:k].mean(1) * 100, label="actual (mean of cores)", lw=1)
    ax.plot(pred[:k].mean(1) * 100, label="LSTM forecast", lw=1)
    ax.plot(persist[:k].mean(1) * 100, label="persistence", lw=0.8, alpha=0.6)
    ax.set(xlabel="test sample (100 ms)", ylabel="CPU load %", title="1-second-ahead CPU load forecast")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "results", "phase2_forecast.png"), dpi=150)

    # ---------------- 2b: anomaly detection ----------------
    print("\n[2b] LSTM autoencoder anomaly detector")
    Xa, last_a = M.windows(X, W_AE)
    win_anom = np.array([y[i - W_AE + 1:i + 1].any() for i in last_a])
    tr_a = (last_a < split) & ~win_anom
    va = np.where(tr_a)[0]
    rng = np.random.default_rng(0)
    rng.shuffle(va)
    n_val = len(va) // 5
    val_idx, fit_idx = va[:n_val], va[n_val:]
    ae = M.LSTMAutoencoder(len(feats))
    M.train(ae, Xa[fit_idx], Xa[fit_idx], epochs=args.epochs, name="autoencoder")
    err_all = M.ewma(M.recon_error(ae, Xa))
    te = last_a >= split
    eps = M.dynamic_threshold(err_all[te], err_all[val_idx])
    torch.save({"state": ae.state_dict(), "n_in": len(feats), "W": W_AE, "threshold": eps},
               os.path.join(ROOT, "models", "autoencoder.pt"))

    y_te, t_te = y[last_a[te]], t[last_a[te]]
    results = [scores("LSTM-AE (ours)", y_te, err_all[te] >= eps, err_all[te], t_te)]

    # Isolation Forest on per-window summary features
    def summ(xw):
        return np.concatenate([xw[:, -1], xw.mean(1), xw.std(1)], axis=1)
    iso = IsolationForest(n_estimators=200, contamination="auto", random_state=0)
    iso.fit(summ(Xa[fit_idx]))
    iso_s = -iso.score_samples(summ(Xa[te]))
    iso_thr = np.quantile(-iso.score_samples(summ(Xa[val_idx])), 0.99)
    results.append(scores("IsolationForest", y_te, iso_s >= iso_thr, iso_s, t_te))

    # Rule-based monitor (what Task Manager-style alerting does)
    raw = df.iloc[last_a[te]]
    rule_s = np.maximum(raw.cpu_total.to_numpy(), raw.mem_percent.to_numpy())
    results.append(scores("Rule (CPU/MEM>90%)", y_te, rule_s > 90, rule_s, t_te))

    print(f"\n  {'model':<20}{'P':>7}{'R':>7}{'F1':>7}{'AUC':>7}{'EvRec':>7}{'Delay':>7}")
    for r in results:
        print(f"  {r['model']:<20}{r['precision']:>7.3f}{r['recall']:>7.3f}{r['f1']:>7.3f}"
              f"{(r['roc_auc'] or 0):>7.3f}{r['event_recall']:>7.2f}"
              f"{(r['mean_delay_s'] if r['mean_delay_s'] is not None else float('nan')):>7.2f}")

    # per-anomaly-type detection rate
    pred_te = err_all[te] >= eps
    lab_te = df.anomaly.to_numpy()[last_a[te]]
    per_type = {a: round(float(pred_te[lab_te == a].mean()), 3)
                for a in sorted(set(lab_te)) if a != "none"}
    per_type["false_positive_rate(normal)"] = round(float(pred_te[lab_te == "none"].mean()), 4)
    print("  per-type detection:", per_type)

    with open(os.path.join(ROOT, "results", "phase2_metrics.json"), "w") as f:
        json.dump({"forecast": fc_res, "anomaly": results, "per_type": per_type,
                   "threshold": eps, "n_samples": n, "features": feats}, f, indent=2)

    fig, ax = plt.subplots(figsize=(11, 3.5))
    ax.plot(t[last_a], err_all, lw=0.8, label="LSTM-AE error (EWMA)")
    ax.axhline(eps, color="r", ls="--", label="dynamic threshold")
    ax.axvline(t[split], color="k", ls=":", label="train | test")
    in_a = y[last_a].astype(bool)
    ax.fill_between(t[last_a], 0, err_all.max(), where=in_a, color="orange", alpha=0.25,
                    label="injected anomaly")
    ax.set(xlabel="time (s)", ylabel="reconstruction error", title="Anomaly score timeline")
    ax.set_yscale("log")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "results", "phase2_anomaly.png"), dpi=150)

    # export per-sample anomaly score + forecast for the Phase 4 scheduler
    full_fc = np.full((n, len(cores)), np.nan, np.float32)
    full_fc[last[~tr]] = pred
    full_fc[last[tr]] = np.clip(load[last[tr]] + M.predict(fc, Xw[tr]), 0, 1)
    out = pd.DataFrame({"t": t, "anomaly_score": np.nan, "is_anomaly": y})
    out.loc[last_a, "anomaly_score"] = err_all / eps   # >1 means "flagged"
    for j, c in enumerate(cores):
        out[f"fc_{c}"] = full_fc[:, j]
    out.bfill().ffill().to_csv(os.path.join(ROOT, "data", "anomaly_scores.csv"), index=False)
    print("\nSaved models/, results/phase2_*.png|json, data/anomaly_scores.csv")


if __name__ == "__main__":
    main()
