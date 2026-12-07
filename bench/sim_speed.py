#!/usr/bin/env python3
"""KeiSim throughput, one process (the same loop as scripts/bench_speed.py, without writing runs/eval/speed.json).

Town 1000, episode 1, the expert drives. Three measurements, each the median of --reps runs:
  sim : 600 control steps without rendering (physics + traffic + expert)
  cam : 300 steps with the default front camera rendered, RGB only (320x160, SSAA x2)
  seg : 300 steps with RGB + semantic labels
One control step is 0.1 s of simulated time, so steps/s / 10 = times real time.

Usage: uv run python bench/sim_speed.py OUT.json [--reps 3]
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

import common  # noqa: F401  (puts the repo on sys.path)
from keisim.config import EnvConfig
from keisim.env import KeiEnv, get_assets


def run(env, n, render):
    env.reset(town_seed=1000, episode_seed=1, render=render)
    t = time.perf_counter()
    for k in range(n):
        _, _, done, _ = env.step(env.expert_action())
        if done:
            env.reset(town_seed=1000, episode_seed=k + 2, render=render)
    return n / (time.perf_counter() - t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--reps", type=int, default=3)
    args = ap.parse_args()
    cfg = EnvConfig()
    t = time.perf_counter()
    a = get_assets(1000, cfg)
    _ = a.town
    t_town = time.perf_counter() - t
    t = time.perf_counter()
    _ = a.camera
    t_assets = time.perf_counter() - t
    env = KeiEnv(cfg)
    res = {"town_s": t_town, "assets_s": t_assets, "reps": args.reps}
    for name, n, render, seg in (("sim", 600, False, False), ("cam", 300, True, False), ("seg", 300, True, True)):
        cfg.render_seg = seg
        runs = [run(env, n, render) for _ in range(args.reps)]
        res[name] = {"steps_per_s_median": float(np.median(runs)), "x_real_time": float(np.median(runs)) / 10,
                     "runs": runs, "steps": n}
        print(f"{name}: {np.median(runs):.1f} steps/s ({np.median(runs) / 10:.1f}x real time), runs {np.round(runs, 1)}",
              flush=True)
    res["machine"] = common.machine()
    json.dump(res, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
