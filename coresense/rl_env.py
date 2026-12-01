"""Phase 4 — Gymnasium environment: RL agent places each arriving task on a CPU.

Action: index into the K best candidate CPUs (ranked by contention-aware
estimated finish time), so the agent learns *when to deviate* from greedy.
Observation (per candidate CPU): queued work, queue length, current background
load (from the real telemetry trace), LSTM forecast of that CPU's load, memory
intensity of the running task, core speed (P/E), SMT-sibling busy flag.
Global: task size, task memory intensity, LSTM-AE anomaly score, memory pressure.

Reward per decision = -(Σ tasks-in-system × dt) - β·energy    (sums to
-total turnaround time - β·total energy over an episode, as in DeepRM).

`use_forecast` / `use_anomaly` switch the AI signals off for the ablation study.
"""
import gymnasium as gym
import numpy as np
from gymnasium import spaces

from coresense.simulator import CONTENTION_K, DT, MulticoreSim

ENERGY_BETA = 0.02
REWARD_SCALE = 0.1
K_CAND = 4          # agent chooses among the K best CPUs by estimated finish time
PER_CPU_F = 10
GLOBAL_F = 4


def candidates(sim: MulticoreSim, task) -> tuple[np.ndarray, np.ndarray]:
    """Contention-aware estimated finish time per CPU -> K best candidate CPUs."""
    T = sim.topo
    eff = T.speed * np.maximum(0.05, 1 - sim.bg_now())
    est = (sim.queued_work() + task.work) / eff
    est *= 1 + CONTENTION_K * task.mem * sim.running_mem().sum() / T.n_cpu
    k = min(K_CAND, T.n_cpu)
    return np.argsort(est, kind="stable")[:k], est


def observe(sim: MulticoreSim, task, use_forecast=True, use_anomaly=True):
    T = sim.topo
    cand, est = candidates(sim, task)
    ql = sim.queue_len()
    bg = sim.bg_now()
    busy = (ql > 0) | (bg > 0.5)
    sib_busy = np.array([busy[s] if s >= 0 else 0.0 for s in T.sibling], dtype=np.float32)
    fc = sim.forecast_now() if use_forecast else bg
    best = est[cand[0]]
    per = np.stack([np.clip(est / max(best, 1e-3) - 1, 0, 5), np.clip(est / 10.0, 0, 3),
                    np.clip(sim.queued_work() / 5.0, 0, 3), np.clip(ql / 5.0, 0, 3), bg,
                    fc, fc - bg, sim.running_mem(), T.speed, sib_busy], axis=1)[cand]
    if len(cand) < K_CAND:  # pad tiny machines
        per = np.vstack([per, np.zeros((K_CAND - len(cand), PER_CPU_F))])
    score = np.clip(sim.anomaly_score_now(), 0, 3) / 3.0 if use_anomaly else 0.0
    glob = np.array([min(task.work / 5.0, 2.0), task.mem, score,
                     sim.running_mem().sum() / T.n_cpu], np.float32)
    return np.concatenate([per.astype(np.float32).ravel(), glob]), cand


class SchedulingEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, sim_factory, use_forecast=True, use_anomaly=True,
                 loads=(0.5, 0.95), n_tasks=300):
        super().__init__()
        self.sim: MulticoreSim = sim_factory()
        self.use_forecast, self.use_anomaly = use_forecast, use_anomaly
        self.loads, self.n_tasks = loads, n_tasks
        self.action_space = spaces.Discrete(K_CAND)
        self.observation_space = spaces.Box(-5, 5, (K_CAND * PER_CPU_F + GLOBAL_F,), np.float32)
        self.task, self.cand = None, None

    def _advance(self):
        """Run ticks until a task is pending (or everything is finished)."""
        cost = 0.0
        e0 = self.sim.metrics.energy_j
        while (t := self.sim.pending_task()) is None:
            if self.sim.done():
                break
            cost += self.sim.step_tick() * DT
        self.task = t
        return cost, self.sim.metrics.energy_j - e0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.sim.load = float(self.np_random.uniform(*self.loads))
        self.sim.n_tasks = self.n_tasks
        self.sim.reset(seed=int(self.np_random.integers(0, 2**31 - 1)))
        self._advance()
        obs, self.cand = observe(self.sim, self.task, self.use_forecast, self.use_anomaly)
        return obs, {}

    def step(self, action):
        a = int(action) if int(action) < len(self.cand) else 0
        self.sim.assign(self.task, int(self.cand[a]))
        cost, de = self._advance()
        reward = -REWARD_SCALE * (cost + ENERGY_BETA * de)
        terminated = self.task is None
        if terminated:
            obs = np.zeros(self.observation_space.shape, np.float32)
        else:
            obs, self.cand = observe(self.sim, self.task, self.use_forecast, self.use_anomaly)
        info = self.sim.metrics.summary() if terminated else {}
        return obs, reward, terminated, False, info


class RLPolicy:
    """Wraps a trained SB3 model as a simulator policy (sim, task) -> cpu."""

    def __init__(self, model, name, use_forecast=True, use_anomaly=True):
        self.model, self.name = model, name
        self.use_forecast, self.use_anomaly = use_forecast, use_anomaly

    def __call__(self, sim, task):
        obs, cand = observe(sim, task, self.use_forecast, self.use_anomaly)
        a, _ = self.model.predict(obs, deterministic=True)
        a = int(a)
        return int(cand[a if a < len(cand) else 0])
