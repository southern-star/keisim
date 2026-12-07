#!/usr/bin/env python3
"""Run a command and sample memory every 0.5 s until it exits; write the peaks (and the wall time) as JSON.

Peaks above the value just before the start (other programs' memory is not counted, but what they allocate
meanwhile is, so a quiet machine gives cleaner numbers):
  sys_used_gb  macOS: active + wired + compressor pages (vm_stat); Linux: MemTotal - MemAvailable (/proc/meminfo).
               What the run really takes from the machine; on macOS it includes MPS buffers (unified memory).
  anon_gb      macOS: anonymous + wired + compressor pages; Linux: AnonPages + Shmem. Without the file cache
               (e.g. the pages of shards read through train.py --mmap, which the OS can drop).
  tree_rss_gb  the RSS of the command's process tree, summed. Counts shared pages once per process (too high
               with many workers) and misses MPS buffers (too low on Apple GPUs).
  gpu_mem_gb   NVIDIA only: memory.used of GPU 0 (nvidia-smi), above the start.

Usage: python3 bench/memwatch.py OUT.json -- command args...
"""
import json
import re
import shutil
import subprocess
import sys
import time

MAC = sys.platform == "darwin"
PAGE = int(subprocess.check_output(["sysctl", "-n", "hw.pagesize"])) if MAC else 4096
NVSMI = shutil.which("nvidia-smi")


def mem():
    """(sys_used, anon) in bytes."""
    if MAC:
        out = subprocess.check_output(["vm_stat"], text=True)
        p = {m[0].strip(): int(m[1]) for m in re.findall(r'"?(?:Pages )?([^:"\n]+)"?:\s+(\d+)', out)}
        hard = p.get("wired down", 0) + p.get("occupied by compressor", 0)
        return (p.get("active", 0) + hard) * PAGE, (p.get("Anonymous pages", 0) + hard) * PAGE
    m = {}
    for line in open("/proc/meminfo"):
        k, v = line.split(":", 1)
        m[k] = int(v.split()[0]) * 1024
    return m["MemTotal"] - m["MemAvailable"], m.get("AnonPages", 0) + m.get("Shmem", 0)


def gpu_used():
    if not NVSMI:
        return 0
    out = subprocess.check_output([NVSMI, "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", "0"],
                                  text=True)
    return int(out.strip().split()[0]) * 2**20


def tree_rss(root):
    out = subprocess.check_output(["ps", "-axo" if MAC else "-eo", "pid=,ppid=,rss="], text=True)
    kids, rss = {}, {}
    for line in out.split("\n"):
        if line.strip():
            p, pp, r = map(int, line.split())
            kids.setdefault(pp, []).append(p)
            rss[p] = r * 1024
    tot, stack, n = 0, [root], 0
    while stack:
        p = stack.pop()
        tot += rss.get(p, 0)
        n += 1
        stack += kids.get(p, [])
    return tot, n


def main():
    out, cmd = sys.argv[1], sys.argv[sys.argv.index("--") + 1:]
    base_sys, base_anon = mem()
    base_gpu = gpu_used()
    t0 = time.time()
    proc = subprocess.Popen(cmd)
    pk = {"sys": 0, "anon": 0, "rss": 0, "gpu": 0, "procs": 0}
    while proc.poll() is None:
        try:
            s, a = mem()
            r, n = tree_rss(proc.pid)
            pk["sys"] = max(pk["sys"], s - base_sys)
            pk["anon"] = max(pk["anon"], a - base_anon)
            pk["rss"] = max(pk["rss"], r)
            pk["procs"] = max(pk["procs"], n)
            pk["gpu"] = max(pk["gpu"], gpu_used() - base_gpu)
        except Exception:
            pass
        time.sleep(0.5)
    res = {"cmd": " ".join(cmd), "exit": proc.returncode, "wall_s": time.time() - t0,
           "sys_used_gb": pk["sys"] / 2**30, "anon_gb": pk["anon"] / 2**30, "tree_rss_gb": pk["rss"] / 2**30,
           "gpu_mem_gb": pk["gpu"] / 2**30 if NVSMI else None, "procs": pk["procs"],
           "base_sys_used_gb": base_sys / 2**30}
    print("MEMWATCH", json.dumps(res), flush=True)
    json.dump(res, open(out, "w"), indent=1)
    sys.exit(proc.returncode)


if __name__ == "__main__":
    main()
