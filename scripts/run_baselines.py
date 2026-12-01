"""Phase 3 — evaluate classic schedulers on the trace-driven multicore simulator."""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from coresense.evaluate import HEADER, LOADS, evaluate, fmt  # noqa: E402
from coresense.simulator import BASELINES, make_sim  # noqa: E402


def main():
    T = make_sim(ROOT).topo
    print(f"Topology: {T.n_cpu} logical CPUs  P-threads={T.kind.count('P')}  E-cores={T.kind.count('E')}")
    out = {}
    for load in LOADS:
        print(f"\nOffered load {load:.0%}\n{HEADER}")
        out[str(load)] = {}
        for f in BASELINES:
            name, m = evaluate(ROOT, f, load)
            out[str(load)][name] = m
            print(fmt(name, m))
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "phase3_baselines.json"), "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
