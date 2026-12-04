#!/usr/bin/env python3
"""Speed of the camera-pixel memory, and whether a faster one draws the same picture.

Replays a captured drive (runs/reality/p2_resolution/capture, read only) once. Every tick feeds the same observation
to the reference memory (keireality/pixel_memory.py PixelMemory) and to the candidates; the chase view and the sweep
view are drawn by each, timed with the GPU synchronised, and compared pixel by pixel.

  .venv/bin/python scripts/bench_reality_pixel_memory.py [--town 41] [--ticks 320] [--profile] [--only PixelMemoryLean]
"""
import argparse
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from keireality import pixel_memory
from keireality.geometry import orbit_camera, relative_pose, view_pose
from keireality.pixel_memory import MOVING, PixelMemory
from keireality.refined_display import RefinedDrive
from collect_reality_resolution import open_fields
from collect_reality_sweep import sweep
from diagnose_reality_blur import frozen, inputs
from eval_reality_pixel_memory import BASE
from eval_reality_pixel_memory_384 import CAPTURE
from reality_vehicle_edge_release import load_vehicle_edge_experiment

MEMORY = dict(step=1.0, keys=40, policy="sticky", closer=1.5, plane=True, despeckle=True, safe_px=1.0)


def timed(work):
    torch.cuda.synchronize()
    start = perf_counter()
    out = work()
    torch.cuda.synchronize()
    return out, 1000 * (perf_counter() - start)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--town", type=int, default=41)
    p.add_argument("--ticks", type=int, default=320)
    p.add_argument("--size", type=int, nargs=2, default=(128, 256))
    p.add_argument("--no-reference", action="store_true", help="time the candidates only")
    p.add_argument("--profile", action="store_true", help="where one memory spends its time (one late tick)")
    p.add_argument("--profile-of", default="reference")
    p.add_argument("--only", nargs="+", metavar="CLASS", help="the candidates to run (default: pixel_memory.FAST)")
    p.add_argument("--skip", type=int, default=8, help="ticks left out of the timing (warm-up, compiling)")
    a = p.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    device = "cuda"
    pilot, depth_head, renderer, detail = frozen(device)
    under = RefinedDrive(renderer, detail, None, BASE, compare=True)
    edge, confidence = load_vehicle_edge_experiment(device)
    raw = open_fields(CAPTURE / f"town{a.town}")
    n = min(a.ticks, len(raw["pose"]))
    views = {k: torch.tensor(view_pose(orbit_camera(k)), device=device)[None] for k in range(-36, 37, 3)}
    size = tuple(a.size)
    window = 5 if size[1] <= 256 else 7
    memories = {} if a.no_reference else {"reference": PixelMemory(device, **MEMORY)}
    for name in a.only or getattr(pixel_memory, "FAST", ()):
        memories[name] = getattr(pixel_memory, name)(device, **MEMORY)
    ms = {name: [] for name in memories}
    observe_ms = {name: [] for name in memories}
    differ = {name: dict(cover=0, rgb_mean=0., rgb_max=0., wrong=0, pixels=0) for name in memories if name != "reference"}
    for t in range(n):
        rgb = np.ascontiguousarray(raw["cameras"][t][..., ::-1])
        _, features = inputs(pilot, depth_head, rgb, device, t == 0)
        features = dict(features, estimated_depth=edge.metres(features, confidence))
        delta = relative_pose(raw["pose"][t - 1] if t else None, raw["pose"][t])
        under.observe(features, a.town, float(raw["nav"][t, 0]), delta)
        colors = under.control.encoded[0]
        for name, memory in memories.items():
            _, cost = timed(lambda: memory.observe(colors, features["estimated_depth"], features["source_logits"], a.town,
                                                   float(raw["nav"][t, 0]), delta))
            observe_ms[name].append(cost)
        for slot, angle in enumerate((0, sweep(t))):
            view = views[angle]
            under.render(view, slot)
            objects = under.control.reference.render(view)[1].float().softmax(1)[:, list(MOVING)].sum(1, keepdim=True)
            x = F.interpolate(objects, size=size, mode="bilinear", align_corners=False)
            allowed = ~(F.max_pool2d(x, window, 1, window // 2)[0, 0] > .25)
            out = {}
            for name, memory in memories.items():
                out[name], cost = timed(lambda: memory.render(view, size, history_allowed=allowed))
                if t >= a.skip:
                    ms[name].append(cost)
                elif cost > 1000:
                    print(f"  {name}: tick {t} view {slot} took {cost / 1000:.1f} s", flush=True)
            if "reference" in out:
                rgb0, cover0, _ = out["reference"]
                for name, d in differ.items():
                    rgb1, cover1, _ = out[name]
                    both = (cover0 & cover1)[0, 0]
                    gap = (rgb0 - rgb1).abs().amax(1)[0][both]
                    d["cover"] += int((cover0 != cover1).sum())
                    d["rgb_mean"] += float(gap.sum())
                    d["rgb_max"] = max(d["rgb_max"], float(gap.max()) if gap.numel() else 0.)
                    d["wrong"] += int((gap > 2 / 255).sum())
                    d["pixels"] += int(both.sum())
            if a.profile and t == n - 1 and slot == 0:
                from torch.profiler import ProfilerActivity, profile
                target = memories[a.profile_of]
                with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                    target.render(view, size, history_allowed=allowed)
                    torch.cuda.synchronize()
                print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=22))
    total = 2 * n * size[0] * size[1]
    print(f"town {a.town}, {n} ticks, {size[1]}x{size[0]}, both views")
    for name in memories:
        v, o = np.array(ms[name]), np.array(observe_ms[name][a.skip:])
        print(f"  {name:10s} render p50 {np.percentile(v, 50):7.1f} ms  p95 {np.percentile(v, 95):7.1f}  max {v.max():7.1f}   "
              f"observe p50 {np.percentile(o, 50):5.2f} ms  p95 {np.percentile(o, 95):5.2f}")
    for name, d in differ.items():
        print(f"  {name} against the reference: coverage differs on {d['cover']} of {total} pixels ({d['cover'] / total * 100:.4f}%), "
              f"colour differs by more than 2/255 on {d['wrong']} of {d['pixels']} shared pixels ({d['wrong'] / max(d['pixels'], 1) * 100:.4f}%), "
              f"mean abs {d['rgb_mean'] / max(d['pixels'], 1):.6f}, max {d['rgb_max']:.4f}")


if __name__ == "__main__":
    main()
