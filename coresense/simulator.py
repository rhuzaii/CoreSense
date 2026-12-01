"""Phase 3 — trace-driven multicore scheduling simulator.

Models the demo machine's real topology (from hw_profile.json):
  * Intel hybrid: P-cores (fast, 2 SMT threads) + E-cores (slower, 1 thread)
  * SMT slowdown when both hyper-threads of a P-core are busy
  * Shared LLC / memory-bandwidth contention between memory-intensive tasks
  * Background load replayed from the REAL telemetry log (Phase 1), including
    the injected anomalies (runaway core, process burst, cache thrash, ...)

Scheduling decision: when a task arrives, the policy picks a logical CPU run
queue. Time advances in 100 ms ticks (same as the telemetry sampling rate).
"""
import json
import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

DT = 0.1                      # s per tick (matches telemetry interval)
P_SPEED, E_SPEED = 1.0, 0.6   # relative per-thread throughput
SMT_FACTOR = 0.62             # per-thread speed when sibling thread is busy
CONTENTION_K = 0.45           # LLC/memory-bandwidth interference strength
POWER = {"P": (0.6, 6.5), "E": (0.15, 1.8)}  # (idle W, active W) per physical core


@dataclass
class Task:
    tid: int
    arrival: float
    work: float          # seconds of work on an uncontended P-core thread
    mem: float           # memory intensity in [0, 1]
    remaining: float = 0.0
    start: float | None = None
    finish: float | None = None
    cpu: int = -1


@dataclass
class Topology:
    n_cpu: int
    kind: list           # "P" / "E" per logical CPU
    speed: np.ndarray
    sibling: np.ndarray  # sibling logical CPU (-1 if none)
    phys: np.ndarray     # physical core id per logical CPU

    @classmethod
    def from_profile(cls, prof: dict, n_trace_cpus: int | None = None):
        P, E = prof["p_cores"], prof["e_cores"]
        ht = prof.get("hyperthreading", False)
        kind, sib, phys = [], [], []
        for c in range(P):                 # Windows enumerates P threads first
            if ht:
                kind += ["P", "P"]
                sib += [len(kind) - 1, len(kind) - 2]
                phys += [c, c]
            else:
                kind.append("P")
                sib.append(-1)
                phys.append(c)
        for c in range(E):
            kind.append("E")
            sib.append(-1)
            phys.append(P + c)
        n = len(kind)
        if n_trace_cpus and n_trace_cpus != n:   # fallback: homogeneous
            kind, sib, phys = ["P"] * n_trace_cpus, [-1] * n_trace_cpus, list(range(n_trace_cpus))
            n = n_trace_cpus
        speed = np.array([P_SPEED if k == "P" else E_SPEED for k in kind])
        return cls(n, kind, speed, np.array(sib), np.array(phys))


class Trace:
    """Background load + anomaly labels + AI signals replayed from Phase 1/2 outputs."""

    def __init__(self, root: str):
        df = pd.read_csv(os.path.join(root, "data", "telemetry.csv"))
        cores = [c for c in df.columns if c.startswith("core_")]
        self.bg = (df[cores].to_numpy(np.float32) / 100.0).clip(0, 1)
        self.anomaly = df["anomaly"].to_numpy()
        self.n_cpu = len(cores)
        self.len = len(df)
        sp = os.path.join(root, "data", "anomaly_scores.csv")
        if os.path.exists(sp):
            s = pd.read_csv(sp)
            self.score = s["anomaly_score"].to_numpy(np.float32)
            fc = [c for c in s.columns if c.startswith("fc_")]
            self.forecast = (s[fc].to_numpy(np.float32).clip(0, 1) if fc else self.bg)
        else:  # before Phase 2 has been run
            self.score = np.zeros(self.len, np.float32)
            self.forecast = self.bg.copy()


@dataclass
class Metrics:
    finished: list = field(default_factory=list)
    energy_j: float = 0.0
    busy: np.ndarray | None = None
    ticks: int = 0
    on_hot_cpu: int = 0

    def summary(self) -> dict:
        ta = np.array([t.finish - t.arrival for t in self.finished])
        wt = np.array([t.start - t.arrival for t in self.finished])
        slow = np.array([(t.finish - t.arrival) / max(t.work, 1e-3) for t in self.finished])
        util = self.busy / max(1, self.ticks)
        return {"tasks": len(self.finished),
                "avg_turnaround_s": round(float(ta.mean()), 3),
                "p95_turnaround_s": round(float(np.percentile(ta, 95)), 3),
                "avg_wait_s": round(float(wt.mean()), 3),
                "avg_slowdown": round(float(slow.mean()), 3),
                "makespan_s": round(self.ticks * DT, 2),
                "energy_j": round(self.energy_j, 1),
                "load_imbalance": round(float(util.std()), 4),
                "placed_on_hot_cpu_pct": round(100 * self.on_hot_cpu / max(1, len(self.finished)), 2)}


class MulticoreSim:
    def __init__(self, topo: Topology, trace: Trace, n_tasks=300, load=0.75, seed=0,
                 mean_work=0.8):
        self.topo, self.trace = topo, trace
        self.n_tasks, self.load, self.mean_work = n_tasks, load, mean_work
        self.rng = np.random.default_rng(seed)
        self.reset()

    # ---------------- setup ----------------
    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        T = self.topo
        self.t0 = int(self.rng.integers(0, self.trace.len))
        self.tick = 0
        self.queues = [[] for _ in range(T.n_cpu)]
        self.metrics = Metrics(busy=np.zeros(T.n_cpu))
        # arrival rate chosen so offered load ~= `load` of the free capacity
        free = (T.speed * (1 - self.trace.bg.mean(0)[:T.n_cpu])).sum()
        lam = self.load * free / self.mean_work  # tasks per second
        gaps = self.rng.exponential(1 / lam, self.n_tasks)
        arr = np.cumsum(gaps)
        kinds = self.rng.choice(3, self.n_tasks, p=[0.45, 0.30, 0.25])  # cpu / mem / mixed
        mem = np.where(kinds == 0, self.rng.uniform(0, 0.15, self.n_tasks),
                       np.where(kinds == 1, self.rng.uniform(0.7, 1.0, self.n_tasks),
                                self.rng.uniform(0.3, 0.6, self.n_tasks)))
        work = self.rng.lognormal(np.log(self.mean_work) - 0.5, 1.0, self.n_tasks).clip(0.05, 10)
        self.tasks = [Task(i, float(a), float(w), float(m), remaining=float(w))
                      for i, (a, w, m) in enumerate(zip(arr, work, mem))]
        self.next_task = 0
        return self

    # ---------------- state helpers ----------------
    @property
    def now(self) -> float:
        return self.tick * DT

    def trace_idx(self) -> int:
        return (self.t0 + self.tick) % self.trace.len  # wrap around the trace

    def bg_now(self) -> np.ndarray:
        return self.trace.bg[self.trace_idx(), :self.topo.n_cpu]

    def forecast_now(self) -> np.ndarray:
        return self.trace.forecast[self.trace_idx(), :self.topo.n_cpu]

    def anomaly_score_now(self) -> float:
        return float(self.trace.score[self.trace_idx()])

    def queued_work(self) -> np.ndarray:
        return np.array([sum(t.remaining for t in q) for q in self.queues])

    def queue_len(self) -> np.ndarray:
        return np.array([len(q) for q in self.queues])

    def running_mem(self) -> np.ndarray:
        return np.array([q[0].mem if q else 0.0 for q in self.queues])

    def pending_task(self) -> Task | None:
        if self.next_task < self.n_tasks and self.tasks[self.next_task].arrival <= self.now:
            return self.tasks[self.next_task]
        return None

    def done(self) -> bool:
        return self.next_task >= self.n_tasks and not any(self.queues)

    # ---------------- dynamics ----------------
    def assign(self, task: Task, cpu: int):
        task.cpu = cpu
        if self.bg_now()[cpu] > 0.85:
            self.metrics.on_hot_cpu += 1
        self.queues[cpu].append(task)
        self.next_task += 1

    def step_tick(self) -> int:
        """Advance one tick; returns number of tasks in system (for RL reward)."""
        T, bg = self.topo, self.bg_now()
        anom = self.trace.anomaly[self.trace_idx()]
        busy = np.array([bool(q) for q in self.queues])
        occupied = busy | (bg > 0.5)
        mem = self.running_mem()
        total_mem = mem.sum() + (0.35 * T.n_cpu if anom == "cache_thrash" else 0.0)
        for c in range(T.n_cpu):
            q = self.queues[c]
            if not q:
                continue
            task = q[0]
            if task.start is None:
                task.start = self.now
            rate = T.speed[c] * max(0.05, 1 - bg[c])
            s = T.sibling[c]
            if s >= 0 and occupied[s]:
                rate *= SMT_FACTOR
            cont = CONTENTION_K * task.mem * (total_mem - task.mem) / T.n_cpu
            rate *= max(0.2, 1 - cont)
            task.remaining -= rate * DT
            if task.remaining <= 0:
                task.finish = self.now + DT
                self.metrics.finished.append(q.pop(0))
        # energy per physical core
        util = np.maximum(busy.astype(float), bg)
        for p in np.unique(T.phys):
            cpus = np.where(T.phys == p)[0]
            idle_w, act_w = POWER[T.kind[cpus[0]]]
            self.metrics.energy_j += (idle_w + (act_w - idle_w) * util[cpus].max()) * DT
        self.metrics.busy += busy
        self.metrics.ticks += 1
        self.tick += 1
        return sum(len(q) for q in self.queues)

    def run(self, policy, max_ticks=200_000) -> dict:
        while not self.done() and self.tick < max_ticks:
            while (task := self.pending_task()) is not None:
                self.assign(task, policy(self, task))
            self.step_tick()
        return self.metrics.summary()


# ---------------- baseline policies ----------------
class RoundRobin:
    name = "Round-Robin"

    def __init__(self):
        self.i = -1

    def __call__(self, sim, task):
        self.i = (self.i + 1) % sim.topo.n_cpu
        return self.i


def least_loaded(sim, task):
    """Least queued work (ignores background load) — classic load balancer."""
    return int(np.argmin(sim.queued_work()))


least_loaded.name = "Least-Loaded"


def cfs_like(sim, task):
    """Linux CFS/EEVDF-style wake-up: idle CPU with lowest tracked utilisation (PELT-like),
    else shortest run-queue weighted by current utilisation."""
    ql, bg = sim.queue_len(), sim.bg_now()
    load = ql + bg
    idle = np.where(ql == 0)[0]
    if len(idle):
        return int(idle[np.argmin(bg[idle])])
    return int(np.argmin(load))


cfs_like.name = "CFS-like"


def contention_aware(sim, task):
    """Zhuravlev et al. (ASPLOS'10)-style: estimated finish time on each CPU
    including speed, background load and a shared-cache contention penalty."""
    T = sim.topo
    bg = sim.bg_now()
    eff = T.speed * np.maximum(0.05, 1 - bg)
    est = (sim.queued_work() + task.work) / eff
    mem_pressure = sim.running_mem().sum() / T.n_cpu
    est *= 1 + CONTENTION_K * task.mem * mem_pressure
    return int(np.argmin(est))


contention_aware.name = "Contention-Aware"

BASELINES = [RoundRobin, lambda: least_loaded, lambda: cfs_like, lambda: contention_aware]


def make_sim(root, n_tasks=300, load=0.75, seed=0):
    with open(os.path.join(root, "data", "hw_profile.json")) as f:
        prof = json.load(f)
    trace = Trace(root)
    topo = Topology.from_profile(prof, trace.n_cpu)
    return MulticoreSim(topo, trace, n_tasks=n_tasks, load=load, seed=seed)
