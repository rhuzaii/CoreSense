"""Telemetry collector: samples per-core CPU + system + NVIDIA GPU metrics.

Runs in a background thread at a fixed interval (default 100 ms) and appends
rows to a CSV. A shared `labels` dict (set by the experiment orchestrator)
is stamped onto every row so the dataset is ground-truth labelled.
"""
import csv
import threading
import time

import psutil


class GPUSampler:
    """NVIDIA GPU metrics via NVML; returns zeros if no GPU is present."""

    def __init__(self):
        self.ok = False
        try:
            import pynvml
            pynvml.nvmlInit()
            self.nv = pynvml
            self.h = pynvml.nvmlDeviceGetHandleByIndex(0)
            self.ok = True
        except Exception:
            pass

    def sample(self) -> dict:
        if not self.ok:
            return {"gpu_util": 0.0, "gpu_mem_mb": 0.0, "gpu_temp_c": 0.0,
                    "gpu_power_w": 0.0, "gpu_clock_mhz": 0.0}
        nv, h = self.nv, self.h
        out = {}
        for key, fn in (
            ("gpu_util", lambda: nv.nvmlDeviceGetUtilizationRates(h).gpu),
            ("gpu_mem_mb", lambda: nv.nvmlDeviceGetMemoryInfo(h).used / 2**20),
            ("gpu_temp_c", lambda: nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU)),
            ("gpu_power_w", lambda: nv.nvmlDeviceGetPowerUsage(h) / 1000.0),
            ("gpu_clock_mhz", lambda: nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM)),
        ):
            try:
                out[key] = float(fn())
            except Exception:  # some laptop GPUs don't expose power, etc.
                out[key] = 0.0
        return out


class TelemetrySampler:
    """Computes one telemetry sample (dict of metric columns). Reused by the
    offline Collector and the live dashboard."""

    def __init__(self):
        self.n_cores = psutil.cpu_count(logical=True)
        self.gpu = GPUSampler()
        psutil.cpu_percent(percpu=True)  # prime the counters
        self.prev_stats = psutil.cpu_stats()
        self.prev_disk = psutil.disk_io_counters()
        self.prev_t = self.t0 = time.perf_counter()

    def metric_columns(self) -> list[str]:
        return (["cpu_total"] + [f"core_{i}" for i in range(self.n_cores)]
                + ["freq_mhz", "ctx_switches_ps", "interrupts_ps",
                   "mem_percent", "mem_used_gb", "swap_percent",
                   "disk_read_mbps", "disk_write_mbps", "n_procs",
                   "gpu_util", "gpu_mem_mb", "gpu_temp_c", "gpu_power_w", "gpu_clock_mhz"])

    def sample(self) -> dict:
        now = time.perf_counter()
        dt = max(now - self.prev_t, 1e-6)
        cores = psutil.cpu_percent(percpu=True)
        stats = psutil.cpu_stats()
        disk = psutil.disk_io_counters()
        vm = psutil.virtual_memory()
        freq = psutil.cpu_freq()
        g = self.gpu.sample()
        pd_ = self.prev_disk
        rd = (disk.read_bytes - pd_.read_bytes) / dt / 2**20 if disk and pd_ else 0.0
        wr = (disk.write_bytes - pd_.write_bytes) / dt / 2**20 if disk and pd_ else 0.0
        out = {"ts": round(time.time(), 3), "t": round(now - self.t0, 3),
               "cpu_total": round(sum(cores) / len(cores), 2)}
        out.update({f"core_{i}": round(c, 1) for i, c in enumerate(cores)})
        out.update({
            "freq_mhz": round(freq.current, 1) if freq else 0.0,
            "ctx_switches_ps": round(max(0, stats.ctx_switches - self.prev_stats.ctx_switches) / dt, 1),
            "interrupts_ps": round(max(0, stats.interrupts - self.prev_stats.interrupts) / dt, 1),
            "mem_percent": vm.percent, "mem_used_gb": round(vm.used / 2**30, 3),
            "swap_percent": psutil.swap_memory().percent,
            "disk_read_mbps": round(max(0.0, rd), 3), "disk_write_mbps": round(max(0.0, wr), 3),
            "n_procs": len(psutil.pids()),
            "gpu_util": round(g["gpu_util"], 1), "gpu_mem_mb": round(g["gpu_mem_mb"], 1),
            "gpu_temp_c": g["gpu_temp_c"], "gpu_power_w": round(g["gpu_power_w"], 2),
            "gpu_clock_mhz": g["gpu_clock_mhz"]})
        self.prev_stats, self.prev_disk, self.prev_t = stats, disk, now
        return out


class Collector:
    LABEL_COLS = ["workload", "intensity", "anomaly", "is_anomaly"]

    def __init__(self, out_csv: str, interval: float = 0.1, labels: dict | None = None):
        self.out_csv = out_csv
        self.interval = interval
        self.labels = labels if labels is not None else {}
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self.rows = 0

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=5)

    def _run(self):
        sampler = TelemetrySampler()
        cols = ["ts", "t"] + sampler.metric_columns() + self.LABEL_COLS
        with open(self.out_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(cols)
            next_tick = time.perf_counter() + self.interval
            while not self._stop.is_set():
                time.sleep(max(0.0, next_tick - time.perf_counter()))
                next_tick += self.interval
                row = sampler.sample()
                lab = dict(self.labels)
                an = lab.get("anomaly", "none")
                row.update(workload=lab.get("workload", "idle"),
                           intensity=lab.get("intensity", 0.0), anomaly=an,
                           is_anomaly=int(an != "none"))
                w.writerow([row[c] for c in cols])
                self.rows += 1
                if self.rows % 10 == 0:
                    f.flush()
