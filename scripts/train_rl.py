"""Phase 4 — train the PPO scheduler (+ ablations) and compare with baselines.

Variants
  RL-CoreSense (ours) : PPO + LSTM forecast + LSTM-AE anomaly score
  RL-no-AI            : PPO with forecast & anomaly inputs zeroed (ablation)
"""
import argparse
import json
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.env_util import make_vec_env  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from coresense.evaluate import HEADER, LOADS, evaluate, fmt  # noqa: E402
from coresense.rl_env import RLPolicy, SchedulingEnv  # noqa: E402
from coresense.simulator import BASELINES, make_sim  # noqa: E402

VARIANTS = {"RL-CoreSense (ours)": (True, True), "RL-no-AI (ablation)": (False, False)}


VAL_SEEDS = range(500, 506)    # validation episodes (disjoint from evaluation seeds 100-119)


def val_score(model, use_fc, use_an, load=0.75):
    pol = RLPolicy(model, "val", use_fc, use_an)
    return float(np.mean([make_sim(ROOT, load=load, seed=s).run(pol)["avg_turnaround_s"]
                          for s in VAL_SEEDS]))


def behaviour_clone(model, env, n_obs=8000, epochs=1):
    """Warm start: imitate the contention-aware choice (candidate 0)."""
    import torch as th
    obs_buf = []
    obs = env.reset()
    while len(obs_buf) * env.num_envs < n_obs:
        obs_buf.append(obs.copy())
        obs, _, _, _ = env.step(np.zeros(env.num_envs, dtype=int))
    X = th.tensor(np.concatenate(obs_buf), dtype=th.float32)
    A = th.zeros(len(X), dtype=th.long)
    opt = th.optim.Adam(model.policy.parameters(), lr=1e-3)
    for _ in range(epochs):
        perm = th.randperm(len(X))
        for i in range(0, len(X), 512):
            idx = perm[i:i + 512]
            _, logp, _ = model.policy.evaluate_actions(X[idx], A[idx])
            loss = -logp.mean()
            opt.zero_grad()
            loss.backward()
            opt.step()


def train(name, use_fc, use_an, steps, seed=0, chunk=20000):
    env = make_vec_env(lambda: SchedulingEnv(lambda: make_sim(ROOT), use_fc, use_an),
                       n_envs=4, seed=seed)
    model = PPO("MlpPolicy", env, n_steps=1024, batch_size=256, learning_rate=3e-4,
                gamma=0.95, ent_coef=0.005, clip_range=0.2,
                policy_kwargs={"net_arch": [128, 128]}, device="cpu", seed=seed, verbose=0)
    t0 = time.time()
    behaviour_clone(model, env)
    path = os.path.join(ROOT, "models", f"ppo_{'full' if use_fc else 'noai'}.zip")
    best = val_score(model, use_fc, use_an)
    model.save(path)
    print(f"  after warm-start: val turnaround {best:.3f}s")
    done = 0
    while done < steps:
        model.learn(total_timesteps=chunk, reset_num_timesteps=False)
        done += chunk
        v = val_score(model, use_fc, use_an)
        tag = ""
        if v < best:
            best, tag = v, "  <- best"
            model.save(path)
        print(f"  {done:>7} steps: val turnaround {v:.3f}s{tag}")
    print(f"  trained {name} in {time.time() - t0:.0f}s (best val {best:.3f}s)")
    return PPO.load(path, device="cpu")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--timesteps", type=int, default=200_000)
    args = ap.parse_args()
    os.makedirs(os.path.join(ROOT, "models"), exist_ok=True)

    policies = {}
    for name, (fc, an) in VARIANTS.items():
        print(f"Training {name} for {args.timesteps} steps ...")
        m = train(name, fc, an, args.timesteps)
        policies[name] = (lambda m=m, n=name, fc=fc, an=an: RLPolicy(m, n, fc, an))

    results = {}
    for load in LOADS:
        print(f"\nOffered load {load:.0%}\n{HEADER}")
        results[str(load)] = {}
        for f in BASELINES:
            n, r = evaluate(ROOT, f, load)
            results[str(load)][n] = r
            print(fmt(n, r))
        for n, f in policies.items():
            _, r = evaluate(ROOT, f, load)
            results[str(load)][n] = r
            print(fmt(n, r))
    with open(os.path.join(ROOT, "results", "phase4_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    # figure: turnaround + energy per policy per load
    names = list(results[str(LOADS[0])])
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, key, lab in zip(axes, ["avg_turnaround_s", "p95_turnaround_s", "energy_j"],
                            ["avg turnaround (s)", "p95 turnaround (s)", "energy (J)"]):
        w = 0.8 / len(names)
        for i, n in enumerate(names):
            ax.bar(np.arange(len(LOADS)) + i * w, [results[str(l)][n][key] for l in LOADS],
                   w, label=n)
        ax.set_xticks(np.arange(len(LOADS)) + 0.4 - w / 2, [f"{l:.0%}" for l in LOADS])
        ax.set(xlabel="offered load", ylabel=lab)
    axes[0].legend(fontsize=7)
    fig.suptitle("Scheduler comparison (lower is better)")
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "results", "phase4_comparison.png"), dpi=150)
    print("\nSaved results/phase4_results.json, results/phase4_comparison.png")


if __name__ == "__main__":
    main()
