"""Shared evaluation protocol: every policy runs the same 20 seeded episodes."""
import numpy as np

from coresense.simulator import make_sim

SEEDS = range(100, 120)
LOADS = (0.5, 0.75, 0.9)


def evaluate(root, policy_factory, load=0.75, n_tasks=300):
    rows, pol = [], None
    for s in SEEDS:
        sim = make_sim(root, n_tasks=n_tasks, load=load, seed=s)
        pol = policy_factory()
        rows.append(sim.run(pol))
    name = getattr(pol, "name", type(pol).__name__)
    return name, {k: round(float(np.mean([r[k] for r in rows])), 3) for k in rows[0]}


HEADER = (f"  {'policy':<22}{'turnaround':>11}{'p95':>8}{'wait':>8}{'slowdown':>9}"
          f"{'energy J':>10}{'imbal':>8}{'hot%':>7}")


def fmt(name, m):
    return (f"  {name:<22}{m['avg_turnaround_s']:>11.3f}{m['p95_turnaround_s']:>8.2f}"
            f"{m['avg_wait_s']:>8.3f}{m['avg_slowdown']:>9.2f}{m['energy_j']:>10.1f}"
            f"{m['load_imbalance']:>8.3f}{m['placed_on_hot_cpu_pct']:>7.1f}")
