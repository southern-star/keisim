"""Shared helpers of the benchmark scripts (bench/): the accelerator of this machine and how to wait for it."""
from __future__ import annotations

import os
import platform
import subprocess
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def accel():
    """'cuda', 'mps' or None (CPU only)."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return None


def sync(dev):
    if str(dev).startswith("cuda"):
        torch.cuda.synchronize()
    elif str(dev).startswith("mps"):
        torch.mps.synchronize()


def stats_ms(ts_s):
    """Median, mean, p10 and p90 of durations in seconds, in ms."""
    a = np.asarray(ts_s, np.float64) * 1000
    return {"n": int(a.size), "median_ms": float(np.median(a)), "mean_ms": float(a.mean()),
            "p10_ms": float(np.percentile(a, 10)), "p90_ms": float(np.percentile(a, 90))}


def machine():
    """What the results were measured on."""
    info = {"platform": platform.platform(), "machine": platform.machine(), "python": platform.python_version(),
            "torch": torch.__version__, "cpu_count": os.cpu_count(), "torch_threads": torch.get_num_threads(),
            "accel": accel()}
    try:
        if sys.platform == "darwin":
            info["cpu"] = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
            info["ram_gb"] = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"])) / 2**30
        else:
            for line in open("/proc/cpuinfo"):
                if line.startswith("model name"):
                    info["cpu"] = line.split(":", 1)[1].strip()
                    break
            for line in open("/proc/meminfo"):
                if line.startswith("MemTotal"):
                    info["ram_gb"] = int(line.split()[1]) / 2**20
    except Exception:
        pass
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
        info["gpu_mem_gb"] = torch.cuda.get_device_properties(0).total_memory / 2**30
        info["cuda"] = torch.version.cuda
    return info
