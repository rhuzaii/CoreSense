"""Controlled workload + anomaly generators (multiprocessing, Windows-safe).

All workers are top-level functions so they work with the Windows 'spawn'
start method. Every group is bounded (process count, memory cap, duration)
so anomaly injection is safe to run on a demo laptop.
"""
import math
import multiprocessing as mp
import os
import tempfile
import time

import numpy as np

PERIOD = 0.05  # duty-cycle period (s)


def _duty_loop(stop, duty, work):
    while not stop.is_set():
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < PERIOD * duty:
            work()
        rest = PERIOD - (time.perf_counter() - t0)
        if rest > 0:
            time.sleep(rest)


def cpu_worker(stop, duty, pin=None):
    if pin is not None:
        try:
            import psutil
            psutil.Process().cpu_affinity([pin])
        except Exception:
            pass  # affinity unsupported (macOS)
    x = [1.0001]

    def work():
        v = x[0]
        for i in range(2000):
            v = math.sqrt(v * v + i) % 1e6
        x[0] = v
    _duty_loop(stop, duty, work)


def mem_worker(stop, duty, mb=96):
    a = np.ones(mb * 2**20 // 8)
    b = np.empty_like(a)
    _duty_loop(stop, duty, lambda: np.copyto(b, a))


def io_worker(stop, duty):
    chunk = os.urandom(4 * 2**20)
    fd, path = tempfile.mkstemp(prefix="coresense_")
    os.close(fd)

    def work():
        with open(path, "wb") as f:
            f.write(chunk)
            f.flush()
            os.fsync(f.fileno())
        with open(path, "rb") as f:
            f.read()
    try:
        _duty_loop(stop, duty, work)
    finally:
        try:
            os.remove(path)
        except OSError:
            pass


def cache_thrash_worker(stop, duty, mb=256):
    a = np.random.rand(mb * 2**20 // 8)
    idx = np.random.randint(0, a.size, 400_000)
    _duty_loop(stop, duty, lambda: a[idx].sum())


def leak_worker(stop, cap_mb, step_mb=80):
    held = []
    while not stop.is_set():
        if len(held) * step_mb < cap_mb:
            held.append(np.ones(step_mb * 2**20 // 8))  # touch pages
        time.sleep(0.25)


def gpu_worker(stop, duty):
    try:
        import torch
        if not torch.cuda.is_available():
            return
        a = torch.randn(2048, 2048, device="cuda")

        def work():
            (a @ a).sum().item()
        _duty_loop(stop, duty, work)
    except Exception:
        return


class Group:
    """A set of worker processes sharing one stop event."""

    def __init__(self, target, n, args=(), pin_cores=None):
        self.stop_evt = mp.Event()
        self.procs = []
        for i in range(n):
            extra = (pin_cores[i % len(pin_cores)],) if pin_cores else ()
            p = mp.Process(target=target, args=(self.stop_evt, *args, *extra), daemon=True)
            p.start()
            self.procs.append(p)

    def stop(self):
        self.stop_evt.set()
        for p in self.procs:
            p.join(timeout=3)
            if p.is_alive():
                p.terminate()


def start_workload(kind: str, intensity: float, n_logical: int) -> list[Group]:
    """Normal workloads. intensity in [0,1] scales process count and duty."""
    if kind == "idle" or intensity <= 0:
        return []
    n = max(1, round(n_logical * intensity))
    duty = 0.4 + 0.5 * intensity
    if kind == "cpu":
        return [Group(cpu_worker, n, (duty,))]
    if kind == "memory":
        return [Group(mem_worker, max(1, n // 2), (duty,))]
    if kind == "io":
        return [Group(io_worker, max(1, n // 4), (duty,))]
    if kind == "mixed":
        return [Group(cpu_worker, max(1, n // 2), (duty,)),
                Group(mem_worker, max(1, n // 4), (duty,)),
                Group(io_worker, 1, (duty * 0.5,))]
    raise ValueError(kind)


ANOMALIES = ["runaway_core", "process_burst", "memory_leak", "cache_thrash", "gpu_hog"]


def start_anomaly(kind: str, n_logical: int, ram_gb: float, has_gpu: bool) -> list[Group]:
    if kind == "runaway_core":      # one thread stuck at 100 % on one core
        return [Group(cpu_worker, 1, (1.0,), pin_cores=[0])]
    if kind == "process_burst":     # sudden flood of busy processes
        return [Group(cpu_worker, min(2 * n_logical, 48), (1.0,))]
    if kind == "memory_leak":       # steadily growing memory (capped)
        cap = int(min(0.25 * ram_gb * 1024, 3072))
        return [Group(leak_worker, 1, (cap,))]
    if kind == "cache_thrash":      # random access > LLC size
        return [Group(cache_thrash_worker, max(2, n_logical // 3), (1.0,))]
    if kind == "gpu_hog":           # crypto-miner-like GPU abuse
        if not has_gpu:
            return start_anomaly("process_burst", n_logical, ram_gb, has_gpu)
        return [Group(gpu_worker, 1, (1.0,)), Group(cpu_worker, 1, (1.0,))]
    raise ValueError(kind)


def stop_all(groups: list[Group]):
    for g in groups:
        g.stop()
