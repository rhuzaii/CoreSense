"""Hardware profile detection (Windows / Linux / macOS).

Detects CPU model, physical/logical cores, Intel hybrid P-core/E-core split,
RAM and NVIDIA GPU (via NVML). Saved to data/hw_profile.json so that every
later phase (models, simulator, dashboard) adapts to the demo machine.
"""
import json
import os
import platform
import subprocess

import psutil


def _cpu_name() -> str:
    system = platform.system()
    try:
        if system == "Windows":
            out = subprocess.run(
                ["powershell", "-NoProfile", "-Command",
                 "(Get-CimInstance Win32_Processor).Name"],
                capture_output=True, text=True, timeout=10)
            if out.stdout.strip():
                return out.stdout.strip().splitlines()[0].strip()
        elif system == "Darwin":
            out = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                 capture_output=True, text=True, timeout=5)
            if out.stdout.strip():
                return out.stdout.strip()
        elif system == "Linux":
            with open("/proc/cpuinfo") as f:
                for line in f:
                    if line.startswith("model name"):
                        return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or "Unknown CPU"


def _hybrid_split(physical: int, logical: int) -> tuple[int, int]:
    """Estimate Intel hybrid layout (12th gen+).

    P-cores have Hyper-Threading (2 threads), E-cores do not (1 thread):
        logical  = 2P + E,  physical = P + E
    =>  P = logical - physical,  E = 2*physical - logical
    Non-hybrid HT CPUs give E = 0; non-HT CPUs are treated as all P-cores.
    """
    if logical == physical:
        return physical, 0
    p = logical - physical
    e = 2 * physical - logical
    if p <= 0 or e < 0:
        return physical, 0
    return p, e


def _gpu_info() -> dict:
    info = {"available": False}
    try:
        import pynvml
        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        name = pynvml.nvmlDeviceGetName(h)
        mem = pynvml.nvmlDeviceGetMemoryInfo(h)
        info = {
            "available": True,
            "name": name.decode() if isinstance(name, bytes) else name,
            "memory_mb": int(mem.total / 2**20),
            "driver": (lambda d: d.decode() if isinstance(d, bytes) else d)(
                pynvml.nvmlSystemGetDriverVersion()),
        }
    except Exception as exc:  # no NVIDIA GPU / driver
        info["reason"] = type(exc).__name__
    try:
        import torch
        info["torch_cuda"] = bool(torch.cuda.is_available())
        if info["torch_cuda"]:
            info["torch_device"] = torch.cuda.get_device_name(0)
    except Exception:
        info["torch_cuda"] = False
    return info


def get_profile() -> dict:
    physical = psutil.cpu_count(logical=False) or 1
    logical = psutil.cpu_count(logical=True) or physical
    p_cores, e_cores = _hybrid_split(physical, logical)
    if platform.system() == "Darwin":  # Apple silicon reports P/E levels directly
        try:
            lv = [int(subprocess.run(["sysctl", "-n", f"hw.perflevel{i}.physicalcpu"],
                                     capture_output=True, text=True).stdout) for i in (0, 1)]
            p_cores, e_cores = lv
        except Exception:
            pass
    freq = psutil.cpu_freq()
    return {
        "os": f"{platform.system()} {platform.release()}",
        "cpu_name": _cpu_name(),
        "physical_cores": physical,
        "logical_cores": logical,
        "p_cores": p_cores,
        "e_cores": e_cores,
        "hyperthreading": logical > physical,
        "max_freq_mhz": round(freq.max, 1) if freq and freq.max else None,
        "ram_gb": round(psutil.virtual_memory().total / 2**30, 1),
        "gpu": _gpu_info(),
    }


def save_profile(path: str = "data/hw_profile.json") -> dict:
    prof = get_profile()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(prof, f, indent=2)
    return prof


def load_profile(path: str = "data/hw_profile.json") -> dict:
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return save_profile(path)


if __name__ == "__main__":
    print(json.dumps(save_profile(), indent=2))
