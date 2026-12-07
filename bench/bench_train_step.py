#!/usr/bin/env python3
"""Pure compute of one KeiPilot training step on the accelerator (CUDA or MPS), no data loader.

The checkpoint's model in train mode; a synthetic batch of --bs samples (random uint8 images for every camera of
the rig, 160x320, command, target point, speed, stand_m); forward with the segmentation head, the mean of every
floating output as the loss, backward, AdamW step. fp32, bf16 autocast and fp16 autocast (no grad scaler: speed
only). 3 warm-up steps, then the median of --n steps, each ended with a device synchronize.

Usage: uv run python bench/bench_train_step.py runs/keipilot_mc.pt OUT.json [--bs 32] [--n 10]
"""
from __future__ import annotations

import argparse
import json
import time

import torch

import common
from keipilot.model import KeiPilot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("out")
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--n", type=int, default=10)
    args = ap.parse_args()
    dev = common.accel()
    if dev is None:
        raise SystemExit("no accelerator (CUDA or MPS)")
    sd = torch.load(args.ckpt, map_location="cpu")
    model = KeiPilot(pretrained=False, **sd["model_cfg"]).to(dev).train()
    model.load_state_dict(sd["model"])
    model = model.to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
    bs, K = args.bs, model.n_cams
    img = torch.randint(0, 256, (bs, K, 3, 160, 320), dtype=torch.uint8, device=dev)
    cmd = torch.ones(bs, dtype=torch.long, device=dev)
    tp = torch.tensor([[18.0, -3.0]] * bs, device=dev)
    kw = dict(speed=torch.full((bs,), 5.0, device=dev), stand_m=torch.full((bs,), 3.0, device=dev))

    def step(dt):
        with torch.autocast(dev, dtype=dt or torch.float32, enabled=dt is not None):
            out = model(img, cmd, tp, with_seg=True, **kw)
            loss = sum(v.float().mean() for v in out.values() if torch.is_tensor(v) and v.is_floating_point())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    res = {"machine": common.machine(), "device": dev, "bs": bs}
    for name, dt in (("fp32", None), ("bf16", torch.bfloat16), ("fp16", torch.float16)):
        for _ in range(3):
            step(dt)
        common.sync(dev)
        ts = []
        for _ in range(args.n):
            t = time.perf_counter()
            step(dt)
            common.sync(dev)
            ts.append(time.perf_counter() - t)
        r = common.stats_ms(ts)
        r["samples_per_s"] = bs / (r["median_ms"] / 1000)
        if dev == "cuda":
            r["max_allocated_gb"] = torch.cuda.max_memory_allocated() / 2**30
            torch.cuda.reset_peak_memory_stats()
        else:
            r["driver_allocated_gb"] = torch.mps.driver_allocated_memory() / 2**30
        res[name] = r
        print(f"{name}: {r['median_ms']:.0f} ms/step, {r['samples_per_s']:.1f} samples/s (bs {bs})", flush=True)
    json.dump(res, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
