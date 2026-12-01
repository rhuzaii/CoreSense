"""CoreSense dashboard —  streamlit run dashboard.py"""
import json
import os
import subprocess
import sys
import time
from collections import deque

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from coresense import models as M  # noqa: E402
from coresense.collector import TelemetrySampler  # noqa: E402
from coresense.hwinfo import load_profile  # noqa: E402
from coresense.simulator import BASELINES, Topology, make_sim  # noqa: E402
from coresense.workloads import ANOMALIES  # noqa: E402

st.set_page_config(page_title="CoreSense", layout="wide")
P = lambda *a: os.path.join(ROOT, *a)  # noqa: E731


def read_json(path):
    return json.load(open(path)) if os.path.exists(path) else None


@st.cache_resource
def load_models():
    if not os.path.exists(P("models", "autoencoder.pt")):
        return None
    sc = M.Scaler.load(P("models", "scaler.json"))
    a = torch.load(P("models", "autoencoder.pt"), map_location="cpu")
    ae = M.LSTMAutoencoder(a["n_in"])
    ae.load_state_dict(a["state"])
    f = torch.load(P("models", "forecaster.pt"), map_location="cpu")
    fc = M.LSTMForecaster(f["n_in"], f["n_out"])
    fc.load_state_dict(f["state"])
    return sc, ae.eval(), a["threshold"], a["W"], fc.eval(), f["W"]


@st.cache_resource
def sampler():
    return TelemetrySampler()


prof = load_profile(P("data", "hw_profile.json"))
topo = Topology.from_profile(prof, prof["logical_cores"])
st.title("CoreSense — AI-Driven Multicore CPU Telemetry & Scheduling")
st.caption(f"**{prof['cpu_name']}** · {prof['physical_cores']} cores / {prof['logical_cores']} threads "
           f"(P={prof['p_cores']}, E={prof['e_cores']}) · {prof['ram_gb']} GB RAM · "
           f"GPU: {prof['gpu'].get('name', 'none')} · CUDA: {prof['gpu'].get('torch_cuda')}")

tab_live, tab_data, tab_anom, tab_sched = st.tabs(
    ["🔴 Live Monitor", "📊 Telemetry Dataset", "🚨 Anomaly Detection", "⚙️ Scheduler"])

# ------------------------------------------------------------------ live
with tab_live:
    mdl = load_models()
    c1, c2, c3 = st.columns([1, 1, 2])
    live = c1.toggle("Start live monitoring", value=False)
    kind = c2.selectbox("Anomaly to inject", ANOMALIES)
    if c3.button("💥 Inject anomaly (15 s)"):
        subprocess.Popen([sys.executable, P("scripts", "inject_anomaly.py"), "--kind", kind,
                          "--seconds", "15"], cwd=ROOT)
        st.toast(f"Injected {kind}")
    if mdl is None:
        st.warning("Models not trained yet — run Phase 2 (scripts/train_models.py). Showing raw telemetry only.")
    status, kpis = st.empty(), st.empty()
    cores_ph, score_ph = st.empty(), st.empty()
    if live:
        s = sampler()
        buf = deque(maxlen=60)
        hist = deque(maxlen=600)
        colors = ["#4C78A8" if k == "P" else "#72B7B2" for k in topo.kind]
        while True:
            for _ in range(5):              # 5 × 100 ms samples per UI refresh
                time.sleep(0.1)
                buf.append(s.sample())
            df = M.add_derived(pd.DataFrame(buf))
            last = buf[-1]
            score, fc = None, None
            if mdl and len(buf) >= max(mdl[3], mdl[5]):
                sc, ae, thr, w_ae, fcm, w_fc = mdl
                X = sc.transform(df)
                with torch.no_grad():
                    xa = torch.tensor(X[-w_ae:][None])
                    raw = float(((ae(xa) - xa) ** 2).mean()) / thr
                    prev = hist[-1][1] if hist else raw
                    score = 0.3 * raw + 0.7 * prev       # same EWMA as training
                    now_load = np.array([last[f"core_{i}"] for i in range(s.n_cores)]) / 100
                    fc = np.clip(now_load + fcm(torch.tensor(X[-w_fc:][None]))[0].numpy(), 0, 1) * 100
                hist.append((last["t"], score))
            if score is not None:
                if score > 1:
                    status.error(f"🚨 ANOMALY DETECTED — score {score:.2f}× threshold")
                else:
                    status.success(f"✅ Normal — score {score:.2f}× threshold")
            with kpis.container():
                k = st.columns(5)
                k[0].metric("CPU total", f"{last['cpu_total']:.0f}%")
                k[1].metric("Memory", f"{last['mem_percent']:.0f}%")
                k[2].metric("Ctx switches/s", f"{last['ctx_switches_ps']:,.0f}")
                k[3].metric("GPU util", f"{last['gpu_util']:.0f}%")
                k[4].metric("GPU temp", f"{last['gpu_temp_c']:.0f} °C")
            core_vals = [last[f"core_{i}"] for i in range(s.n_cores)]
            fig = go.Figure(go.Bar(x=[f"{topo.kind[i] if i < len(topo.kind) else ''}{i}" for i in range(s.n_cores)],
                                   y=core_vals, marker_color=colors[:s.n_cores], name="now"))
            if fc is not None:
                fig.add_scatter(x=fig.data[0].x, y=fc, mode="markers", marker=dict(size=10, color="#E45756"),
                                name="LSTM forecast (+1 s)")
            fig.update_layout(height=320, yaxis_range=[0, 100], title="Per-core load (P=performance, E=efficiency)",
                              margin=dict(t=40, b=10))
            cores_ph.plotly_chart(fig, width="stretch", key=f"c{last['t']}")
            if hist:
                h = np.array(hist)
                f2 = go.Figure(go.Scatter(x=h[:, 0], y=h[:, 1], mode="lines", name="anomaly score"))
                f2.add_hline(y=1, line_dash="dash", line_color="red")
                f2.update_layout(height=260, title="LSTM-Autoencoder anomaly score (×threshold)",
                                 margin=dict(t=40, b=10))
                score_ph.plotly_chart(f2, width="stretch", key=f"s{last['t']}")

# ------------------------------------------------------------------ dataset
with tab_data:
    if os.path.exists(P("data", "telemetry.csv")):
        d = pd.read_csv(P("data", "telemetry.csv"))
        st.write(f"{len(d):,} samples · {d.t.max() / 60:.1f} min · anomaly rate {d.is_anomaly.mean():.1%}")
        step = max(1, len(d) // 4000)
        ds = d.iloc[::step]
        fig = go.Figure()
        fig.add_scatter(x=ds.t, y=ds.cpu_total, name="CPU %", line=dict(width=1))
        fig.add_scatter(x=ds.t, y=ds.mem_percent, name="Mem %", line=dict(width=1))
        an = ds[ds.is_anomaly == 1]
        fig.add_scatter(x=an.t, y=an.cpu_total, mode="markers", name="anomaly",
                        marker=dict(color="red", size=4))
        fig.update_layout(height=350, xaxis_title="time (s)")
        st.plotly_chart(fig, width="stretch")
        cores = [c for c in d.columns if c.startswith("core_")]
        st.plotly_chart(go.Figure(go.Heatmap(z=ds[cores].T.values, x=ds.t, y=cores, colorscale="Inferno"))
                        .update_layout(height=350, title="Per-core load heatmap"), width="stretch")
        st.dataframe(d.groupby("anomaly")[["cpu_total", "mem_percent", "ctx_switches_ps", "gpu_util"]]
                     .mean().round(1))
    else:
        st.info("Run Phase 1 (scripts/collect_dataset.py) first.")

# ------------------------------------------------------------------ anomaly
with tab_anom:
    m = read_json(P("results", "phase2_metrics.json"))
    if m:
        st.subheader("Anomaly detection (test set)")
        st.dataframe(pd.DataFrame(m["anomaly"]).set_index("model"))
        st.write("Per-anomaly-type detection rate:", m["per_type"])
        st.image(P("results", "phase2_anomaly.png"))
        st.subheader("Load forecasting (1 s ahead)")
        st.dataframe(pd.DataFrame(m["forecast"]).T)
        st.image(P("results", "phase2_forecast.png"))
    else:
        st.info("Run Phase 2 (scripts/train_models.py) first.")

# ------------------------------------------------------------------ scheduler
with tab_sched:
    r = read_json(P("results", "phase4_results.json")) or read_json(P("results", "phase3_baselines.json"))
    if r:
        load_key = st.radio("Offered load", list(r), horizontal=True, index=min(1, len(r) - 1))
        st.dataframe(pd.DataFrame(r[load_key]).T)
        if os.path.exists(P("results", "phase4_comparison.png")):
            st.image(P("results", "phase4_comparison.png"))
    st.subheader("Run a simulation")
    pols = {f().name if hasattr(f(), "name") else str(f): f for f in BASELINES}
    if os.path.exists(P("models", "ppo_full.zip")):
        from stable_baselines3 import PPO
        from coresense.rl_env import RLPolicy
        ppo = PPO.load(P("models", "ppo_full.zip"), device="cpu")
        pols["RL-CoreSense (ours)"] = lambda: RLPolicy(ppo, "RL-CoreSense (ours)")
    c1, c2, c3 = st.columns(3)
    pol_name = c1.selectbox("Policy", list(pols))
    load = c2.slider("Offered load", 0.3, 0.95, 0.75, 0.05)
    seed = c3.number_input("Seed", value=100)
    if st.button("▶ Simulate"):
        sim = make_sim(ROOT, load=load, seed=int(seed))
        res = sim.run(pols[pol_name]())
        st.json(res)
        util = sim.metrics.busy / max(1, sim.metrics.ticks) * 100
        st.plotly_chart(go.Figure(go.Bar(x=[f"{k}{i}" for i, k in enumerate(sim.topo.kind)], y=util))
                        .update_layout(height=300, title="Per-CPU utilisation by scheduled tasks (%)"),
                        width="stretch")
