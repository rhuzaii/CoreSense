"""Phase 2 models: LSTM load forecaster + LSTM autoencoder anomaly detector."""
import json

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

META_COLS = {"ts", "t", "workload", "intensity", "anomaly", "is_anomaly"}
# absolute levels that drift with whatever else is open on the machine; their
# rates of change (see add_derived) are used instead
DRIFT_COLS = {"n_procs", "mem_used_gb", "gpu_mem_mb"}


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    """Derived features: memory growth rate (MB/s over 1 s) exposes leaks that
    raw memory % hides on machines with lots of RAM."""
    df = df.copy()
    df["mem_growth_mbps"] = (df["mem_used_gb"].diff(10).fillna(0) * 1024).clip(lower=0)
    df["proc_spawn_ps"] = df["n_procs"].diff(10).fillna(0).clip(lower=0)
    return df


def feature_columns(df: pd.DataFrame) -> list[str]:
    cols = [c for c in df.columns if c not in META_COLS | DRIFT_COLS]
    # drop constant columns (e.g. GPU metrics on a machine without NVIDIA)
    return [c for c in cols if df[c].std() > 1e-9]


def core_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith("core_")]


class Scaler:
    def __init__(self, cols, mean=None, std=None):
        self.cols, self.mean, self.std = cols, mean, std

    def fit(self, df):
        x = df[self.cols].to_numpy(np.float32)
        x = np.log1p(np.clip(x, 0, None))  # tame heavy-tailed rates (ctx/s, disk MB/s)
        self.mean, self.std = x.mean(0), x.std(0) + 1e-6
        return self

    def transform(self, df) -> np.ndarray:
        x = np.log1p(np.clip(df[self.cols].to_numpy(np.float32), 0, None))
        return ((x - self.mean) / self.std).astype(np.float32)

    def save(self, path):
        with open(path, "w") as f:
            json.dump({"cols": self.cols, "mean": self.mean.tolist(), "std": self.std.tolist()}, f)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            d = json.load(f)
        return cls(d["cols"], np.array(d["mean"], np.float32), np.array(d["std"], np.float32))


def windows(x: np.ndarray, w: int, stride: int = 1) -> np.ndarray:
    idx = np.arange(0, len(x) - w + 1, stride)
    return np.stack([x[i:i + w] for i in idx]), idx + w - 1  # window, index of last sample


class LSTMForecaster(nn.Module):
    """Past W steps of all telemetry -> mean per-core load over next H steps."""

    def __init__(self, n_in, n_out, hidden=64, layers=2):
        super().__init__()
        self.lstm = nn.LSTM(n_in, hidden, layers, batch_first=True, dropout=0.1)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, n_out))
        nn.init.zeros_(self.head[-1].weight)   # residual model starts as persistence
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1])


class LSTMAutoencoder(nn.Module):
    """Reconstructs a telemetry window; high reconstruction error => anomaly."""

    def __init__(self, n_in, hidden=64, latent=16):
        super().__init__()
        self.enc = nn.LSTM(n_in, hidden, batch_first=True)
        self.to_lat = nn.Linear(hidden, latent)
        self.from_lat = nn.Linear(latent, hidden)
        self.dec = nn.LSTM(hidden, hidden, batch_first=True)
        self.out = nn.Linear(hidden, n_in)

    def forward(self, x):
        _, (h, _) = self.enc(x)
        z = self.to_lat(h[-1])
        rep = self.from_lat(z).unsqueeze(1).repeat(1, x.size(1), 1)
        d, _ = self.dec(rep)
        return self.out(d)


def train(model, x, y, epochs=20, lr=1e-3, bs=256, log=print, name="model", wd=0.0, val=None):
    """Adam training; if `val=(xv, yv)` is given, keeps the best-validation epoch."""
    import copy
    dev = device()
    model.to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    xt, yt = torch.tensor(x), torch.tensor(y)
    n = len(xt)

    def val_loss():
        p = predict(model, val[0])
        model.to(dev)
        return float(((p - val[1]) ** 2).mean())
    best = (val_loss(), copy.deepcopy(model.state_dict()), 0) if val is not None else None
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        tot = 0.0
        for i in range(0, n, bs):
            b = perm[i:i + bs]
            xb, yb = xt[b].to(dev), yt[b].to(dev)
            loss = nn.functional.mse_loss(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
        vl = ""
        if best is not None:
            v = val_loss()
            vl = f"  val={v:.4f}"
            if v < best[0]:
                best = (v, copy.deepcopy(model.state_dict()), ep + 1)
        if ep % 5 == 0 or ep == epochs - 1:
            log(f"  {name} epoch {ep + 1:>3}/{epochs}  loss={tot / n:.4f}{vl}")
    if best is not None:
        model.load_state_dict(best[1])
        log(f"  {name}: kept epoch {best[2]} (val={best[0]:.4f})")
    return model


@torch.no_grad()
def predict(model, x, bs=1024) -> np.ndarray:
    dev = device()
    model.to(dev).eval()
    return np.concatenate([model(torch.tensor(x[i:i + bs]).to(dev)).cpu().numpy()
                           for i in range(0, len(x), bs)])


@torch.no_grad()
def recon_error(model, x, bs=1024) -> np.ndarray:
    dev = device()
    model.to(dev).eval()
    errs = []
    for i in range(0, len(x), bs):
        xb = torch.tensor(x[i:i + bs]).to(dev)
        errs.append(((model(xb) - xb) ** 2).mean(dim=(1, 2)).cpu().numpy())
    return np.concatenate(errs)


def ewma(e: np.ndarray, alpha=0.3) -> np.ndarray:
    return pd.Series(e).ewm(alpha=alpha).mean().to_numpy()


def dynamic_threshold(err_s: np.ndarray, ref: np.ndarray, zs=np.arange(2.0, 10.5, 0.5)) -> float:
    """Unsupervised threshold selection (Hundman et al., KDD 2018).

    Picks eps = mu + z*sigma that maximises the relative drop in mean and std of
    the error signal when points above eps are removed, penalised by how many
    points get flagged.
    """
    mu, sd = ref.mean(), ref.std() + 1e-9
    best, best_eps = -np.inf, mu + 3 * sd
    for z in zs:
        eps = mu + z * sd
        below = err_s[err_s < eps]
        above = err_s >= eps
        if above.sum() == 0 or len(below) == 0:
            continue
        score = ((mu - below.mean()) / mu + (sd - below.std()) / sd) / (np.log1p(above.sum()))
        if score > best:
            best, best_eps = score, eps
    return float(best_eps)
