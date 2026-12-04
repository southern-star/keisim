#!/usr/bin/env python3
"""How long one display frame takes with the camera-pixel memory under the 384 head, built the way the closed-loop
runtime builds its display (scripts/reality_closed_loop.py Runtime.display: one chain, one view a tick).

Replays a captured drive (runs/reality/p2_resolution/capture, read only). Every tick each chain gets the same
observation and draws the same view; the time is observe + render + the copy of the bytes to the CPU, the work of
DisplayWorker.work after the depth head. Chains:

  R        the release (v1.2.0-alpha.1): E base, its head, background repair, vehicle-edge depth
  R/once   the same, the reference picture of a view drawn once a tick (pixel_memory.remember_reference)
  RM3/ref  memory base (PixelMemory, the reference code), the head fitted on it (fit384/Mr3)
  RM3      the same with the compiled memory
  RM3/once the same, the reference picture drawn once a tick

  .venv/bin/python scripts/time_reality_pixel_memory.py [--town 41] [--ticks 320] [--track chase]
"""
import argparse
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from keireality import pixel_memory
from keireality.dataset import write_json
from keireality.disocclusion import DisocclusionDrive
from keireality.geometry import orbit_camera, relative_pose, view_pose
from keireality.pixel_memory import PixelMemory, PixelMemoryDrive, remember_reference
from keireality.refined_display import RefinedDrive
from keireality.resolution import ResolutionDrive
from keireality.vehicle_edges import VehicleEdgeDrive
from collect_reality_resolution import open_fields
from collect_reality_sweep import sweep
from diagnose_reality_blur import frozen, inputs
from eval_reality_pixel_memory import BASE
from eval_reality_pixel_memory_384 import CAPTURE, load_head, load_own_head, load_repair
from reality_vehicle_edge_release import load_vehicle_edge_experiment

MEMORY = dict(step=1.0, keys=40, policy="sticky", closer=1.5, plane=True, despeckle=True, safe_px=1.0)
WARMUP = 16


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--town", type=int, default=41)
    p.add_argument("--ticks", type=int, default=320)
    p.add_argument("--track", choices=("chase", "sweep"), default="chase")
    p.add_argument("--head", default="runs/reality/pixel_memory/fit384/Mr3/head.pt")
    p.add_argument("--fast", default="PixelMemoryCompiled")
    p.add_argument("--only", nargs="+", help="the chains to run")
    p.add_argument("--out", default=None, help="a JSON file under runs/reality/pixel_memory")
    p.add_argument("--worker", action="store_true", help="draw in another thread on its own CUDA stream, like DisplayWorker")
    p.add_argument("--no-warm", action="store_true", help="let the first frame build the compiled memory")
    a = p.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    device = "cuda"
    pilot, depth_head, renderer, detail = frozen(device)
    head, strength = load_head(device)
    own, own_strength, base, cover = load_own_head(ROOT / a.head, device)
    if base != "M" or cover:
        raise ValueError("a head fitted on the memory base is needed")
    repair, repair_strength = load_repair(device)
    edge, confidence = load_vehicle_edge_experiment(device)

    def chain(memory, once, head, strength):
        under = RefinedDrive(renderer, detail, None, BASE)
        if once:
            remember_reference(under.control.reference)
        if memory is not None:
            under = PixelMemoryDrive(under, detail, device, kind=memory, **MEMORY)
        native = ResolutionDrive(under, head, strength)
        return VehicleEdgeDrive(DisocclusionDrive(native, repair, repair_strength), edge, confidence)
    fast = getattr(pixel_memory, a.fast)
    chains = {"R": lambda: chain(None, False, head, strength), "R/once": lambda: chain(None, True, head, strength),
              "RM3/ref": lambda: chain(PixelMemory, False, own, own_strength), "RM3": lambda: chain(fast, False, own, own_strength),
              "RM3/once": lambda: chain(fast, True, own, own_strength)}
    chains = {name: build() for name, build in chains.items() if not a.only or name in a.only}
    raw = open_fields(CAPTURE / f"town{a.town}")
    n = min(a.ticks, len(raw["pose"]))
    views = {k: torch.tensor(view_pose(orbit_camera(k)), device=device)[None] for k in range(-36, 37, 3)}
    ms = {name: [] for name in chains}
    pool = streams = None
    if a.worker:
        from concurrent.futures import ThreadPoolExecutor
        pool = ThreadPoolExecutor(1)
        streams = {name: torch.cuda.Stream() for name in chains}
    if not a.no_warm:
        start = perf_counter()
        for name, display in chains.items():
            memory = display.display.native.baseline
            if hasattr(memory, "warm"):
                work = lambda: memory.warm(views[0])
                if pool is None:
                    work()
                else:
                    def job(name=name, work=work):
                        with torch.inference_mode(), torch.cuda.stream(streams[name]):
                            work()
                    pool.submit(job).result()
        torch.cuda.synchronize()
        print(f"  warm-up of the memories: {perf_counter() - start:.1f} s", flush=True)
    pairs = [(x, y) for x, y in (("R/once", "R"), ("RM3", "RM3/ref"), ("RM3/once", "RM3/ref"), ("RM3/once", "RM3")) if x in chains and y in chains]
    gap = {pair: np.zeros(3) for pair in pairs}                              # sum of abs levels, pixels over 2 levels, largest
    for t in range(n):
        rgb = np.ascontiguousarray(raw["cameras"][t][..., ::-1])
        _, features = inputs(pilot, depth_head, rgb, device, t == 0)
        delta = relative_pose(raw["pose"][t - 1] if t else None, raw["pose"][t])
        view = views[0 if a.track == "chase" else sweep(t)]
        out = {}
        order = list(chains)
        for name in (order if t % 2 else order[::-1]):
            display = chains[name]
            torch.cuda.synchronize()

            def frame():
                start = perf_counter()
                display.observe(features, a.town, float(raw["nav"][t, 0]), delta)
                pixels = display.render(view)[0].permute(1, 2, 0)
                rgb = pixels.clamp(0, 1).mul(255).round().byte().contiguous().cpu().numpy()
                return rgb, 1000 * (perf_counter() - start)
            if pool is None:
                out[name], cost = frame()
            else:
                ready = torch.cuda.current_stream().record_event()

                def job():
                    with torch.inference_mode(), torch.cuda.stream(streams[name]):
                        streams[name].wait_event(ready)
                        return frame()
                out[name], cost = pool.submit(job).result()
            if t >= WARMUP:
                ms[name].append(cost)
            elif cost > 1000:
                print(f"  {name}: tick {t} took {cost / 1000:.1f} s", flush=True)
        for (x, y), g in gap.items():
            d = np.abs(out[x].astype(np.int16) - out[y].astype(np.int16)).max(-1)
            g += (d.sum(), (d > 2).sum(), 0)
            g[2] = max(g[2], d.max())
    pixels = n * 192 * 384
    result = dict(town=a.town, ticks=n, track=a.track, warmup=WARMUP, gpu=torch.cuda.get_device_name(), memory=a.fast, head=a.head,
                  worker=a.worker, ms={}, same={})
    print(f"town {a.town}, {n} ticks, {a.track} view, one 384x192 frame: observe + render + bytes on the CPU"
          + (" (worker thread, own stream)" if a.worker else ""))
    for name, v in ms.items():
        v = np.array(v)
        result["ms"][name] = dict(p50=float(np.percentile(v, 50)), p95=float(np.percentile(v, 95)), max=float(v.max()))
        print(f"  {name:9s} p50 {np.percentile(v, 50):6.1f} ms  p95 {np.percentile(v, 95):6.1f}  max {v.max():6.1f}")
    for (x, y), g in gap.items():
        result["same"][f"{x} vs {y}"] = dict(mean_levels=float(g[0] / pixels), over_2_levels=float(g[1] / pixels), largest=int(g[2]))
        print(f"  {x} against {y}: mean {g[0] / pixels:.5f} of 255 levels, more than 2 levels on {g[1] / pixels * 100:.4f}% of the pixels, largest {int(g[2])}")
    if a.out:
        write_json(ROOT / "runs/reality/pixel_memory" / a.out, result)


if __name__ == "__main__":
    main()
