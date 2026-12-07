#!/usr/bin/env python3
"""KeiPilot inference latency on the CPU and on this machine's accelerator (CUDA or MPS).

* agent_plan_bs1: KeiPilotAgent.plan() on one real observation (town 1000, ep 1, the checkpoint's camera rig),
  as in closed-loop driving: BGR->tensor, model, decoding, copy back. The agent's own precision: bf16 autocast
  on CUDA (keipilot/agent.py), fp32 on MPS and CPU. 10 warm-up calls, then the median of --n calls.
* forward_bsB (B = 1, 8, 32): model forward only on random uint8 images, no segmentation head, under
  torch.no_grad; fp32, and also bf16 autocast on the accelerator (key forward_bsB_bf16). 5 warm-up calls, then
  the median of --n calls (--n_big for B >= 8). Every timed call ends with a device synchronize.

Usage: uv run python bench/bench_infer.py runs/keipilot_mc.pt OUT.json [--n 100] [--n_big 30]
"""
from __future__ import annotations

import argparse
import json
import time

import torch

import common
from keipilot.agent import KeiPilotAgent, checkpoint_rig, load_model
from keisim.config import EnvConfig, set_camera_rig
from keisim.env import KeiEnv


def timeit(fn, dev, n, warm):
    for _ in range(warm):
        fn()
    common.sync(dev)
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        fn()
        common.sync(dev)
        ts.append(time.perf_counter() - t)
    return common.stats_ms(ts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--n_big", type=int, default=30)
    args = ap.parse_args()
    env = KeiEnv(set_camera_rig(EnvConfig(), checkpoint_rig(args.ckpt)))
    obs = env.reset(town_seed=1000, episode_seed=1)
    imgs = obs.get("rgbs", obs["rgb"])
    res = {"machine": common.machine()}
    devs = ["cpu"] + ([common.accel()] if common.accel() else [])
    for dev in devs:
        agent = KeiPilotAgent(args.ckpt, device=dev)
        r = {"agent_amp": bool(agent.amp),
             "agent_plan_bs1": timeit(lambda: agent.plan(imgs, obs["command"], obs["target_point"],
                                                         speed=obs.get("speed", 0.0), stand_m=10.0), dev, args.n, 10)}
        del agent
        m = load_model(args.ckpt, dev)
        K = m.n_cams
        for bs in (1, 8, 32):
            img = torch.randint(0, 256, (bs, K, 3, 160, 320), dtype=torch.uint8, device=dev)
            cmd = torch.ones(bs, dtype=torch.long, device=dev)
            tp = torch.tensor([[18.0, -3.0]] * bs, device=dev)
            kw = dict(speed=torch.full((bs,), 5.0, device=dev), stand_m=torch.full((bs,), 3.0, device=dev))
            for amp in ([False, True] if dev != "cpu" else [False]):
                def fwd():
                    with torch.no_grad(), torch.autocast(dev, dtype=torch.bfloat16, enabled=amp):
                        m(img, cmd, tp, with_seg=False, **kw)
                t = timeit(fwd, dev, args.n if bs == 1 else args.n_big, 5)
                t["frames_per_s"] = bs / (t["median_ms"] / 1000)
                r[f"forward_bs{bs}" + ("_bf16" if amp else "")] = t
        res[dev] = r
        del m
        print(dev, json.dumps({k: (v["median_ms"] if isinstance(v, dict) else v) for k, v in r.items()}), flush=True)
    json.dump(res, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
