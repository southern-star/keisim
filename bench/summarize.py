#!/usr/bin/env python3
"""Tables of bench/run_all.sh results. One directory: writes <dir>/summary.md and summary.json. Several: prints one
table with a column per machine (e.g. python3 bench/summarize.py bench/results/macmini-m6 bench/results/rtx3060).
Standard library only."""
import glob
import json
import os
import statistics
import sys


def load(path):
    try:
        return json.load(open(path))
    except (OSError, ValueError):
        return None


def summarize(d):
    """{row label: value string}, in display order."""
    rows = {}
    m = (load(f"{d}/sim.json") or {}).get("machine", {})
    acc = m.get("accel")
    rows["machine"] = m.get("gpu") or m.get("cpu", "?")
    rows["CPU / RAM"] = f"{m.get('cpu', '?')}, {m.get('cpu_count', '?')} threads, {m.get('ram_gb', 0):.0f} GB"
    rows["torch / accelerator"] = f"{m.get('torch', '?')} / {acc}"
    s = load(f"{d}/sim.json")
    if s:
        rows["sim: town generation (s)"] = f"{s['town_s']:.2f}"
        rows["sim: textures+meshes (s)"] = f"{s['assets_s']:.2f}"
        rows["sim: no rendering (x real time)"] = f"{s['sim']['x_real_time']:.1f}"
        rows["sim: RGB camera (x real time)"] = f"{s['cam']['x_real_time']:.1f}"
        rows["sim: RGB + labels (steps/s)"] = f"{s['seg']['steps_per_s_median']:.0f}"
    inf = load(f"{d}/infer.json")
    if inf:
        for dev in ("cpu", acc):
            r = inf.get(dev) if dev else None
            if not r:
                continue
            prec = "bf16" if r.get("agent_amp") else "fp32"
            rows[f"infer {dev}: agent.plan bs1 (ms, {prec})"] = f"{r['agent_plan_bs1']['median_ms']:.1f}"
            for bs in (1, 8, 32):
                for suf in ("", "_bf16"):
                    k = f"forward_bs{bs}{suf}"
                    if k in r:
                        rows[f"infer {dev}: forward bs{bs} {suf[1:] or 'fp32'} (frames/s)"] = f"{r[k]['frames_per_s']:.0f}"
    ts = load(f"{d}/train_step.json")
    if ts:
        for p in ("fp32", "bf16", "fp16"):
            rows[f"train step {ts['device']} {p}, bs{ts['bs']} (ms)"] = f"{ts[p]['median_ms']:.0f}"
    cols = [load(f"{d}/collect_r{r}.json") for r in (1, 2, 3)]
    cols = [c["wall_s"] for c in cols if c and c.get("exit") == 0]
    if cols:
        w = statistics.median(cols)
        rows["collect 4000 frames (s, median of %d)" % len(cols)] = f"{w:.1f} ({4000 / w:.0f} frames/s)"
    for tag in (acc, "mps_bf16", "cpu"):
        st = load(f"{d}/train_{tag}_steps.json") if tag else None
        if not st or len(st["step_times"]) < 12:
            continue
        t = st["step_times"]
        dt = [b - a for a, b in zip(t[10:], t[11:])]
        med = statistics.median(dt)
        rows[f"train.py {tag}: s/iter (bs32, median)"] = f"{med:.3f} ({32 / med:.1f} samples/s)"
        h = load(f"{d}/train_{tag}_history.json")
        if h:
            rows[f"train.py {tag}: val loss"] = f"{h[-1]['loss']:.3f}"
    for tag in (acc, "cpu"):
        e = load(f"{d}/eval_{tag}.json") if tag else None
        if not e:
            continue
        sm = e["summary"]
        sim_s = sum(r["time"] for r in e["results"])
        rows[f"eval {tag}: wall (s)"] = f"{e['time']:.0f} ({sim_s / e['time']:.1f}x simulated time)"
        rows[f"eval {tag}: success / DS"] = f"{sm['status'].get('success', 0)}/{sm['routes']} / {sm['DS']:.3f}"
    mems = [(os.path.basename(f)[4:-5], f) for f in sorted(glob.glob(f"{d}/mem_*.json"))]
    mems.insert(1, ("collect", f"{d}/collect_r1.json"))      # collect's memwatch output (run 1)
    for name, f in mems:
        mm = load(f)
        if mm and "sys_used_gb" in mm:
            g = f", GPU {mm['gpu_mem_gb']:.1f}" if mm.get("gpu_mem_gb") is not None else ""
            rows[f"memory {name} (GB sys / anon{', GPU' if g else ''})"] = \
                f"{mm['sys_used_gb']:.1f} / {mm['anon_gb']:.1f}{g}"
    db = load(f"{d}/dataset_bytes.json")
    if db:
        rows["dataset bytes per frame in memory / per worker (KB)"] = \
            f"{db['in_memory']['kb_per_frame']:.1f} / {db['in_memory']['pickled_kb_per_frame']:.1f}"
        rows["dataset bytes per frame, --mmap (KB)"] = \
            f"{db['mmap']['kb_per_frame']:.2f} / {db['mmap']['pickled_kb_per_frame']:.2f}"
    return rows


def main():
    dirs = sys.argv[1:]
    sums = [summarize(d) for d in dirs]
    keys = []
    for s in sums:
        keys += [k for k in s if k not in keys]
    lines = ["| | " + " | ".join(os.path.basename(d.rstrip("/")) for d in dirs) + " |",
             "|---|" + "---|" * len(dirs)]
    lines += [f"| {k} | " + " | ".join(s.get(k, "—") for s in sums) + " |" for k in keys]
    md = "\n".join(lines)
    print(md)
    if len(dirs) == 1:
        open(f"{dirs[0]}/summary.md", "w").write(md + "\n")
        json.dump(sums[0], open(f"{dirs[0]}/summary.json", "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
