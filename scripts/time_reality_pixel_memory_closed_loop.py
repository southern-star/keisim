#!/usr/bin/env python3
"""The camera-pixel memory in the real closed loop: the mc14 policy drives with the KeiView cameras at 10 Hz while the
display draws in its own thread (scripts/reality_closed_loop.py, the release's own timing benchmark
benchmark_reality_disocclusion.py: 320 ticks, the first 16 left out, pass = 9.9 Hz and control work p95 <= 100 ms).

Modes, one drive each in the order given (a name may come twice):

  edge384          the release v1.2.0-alpha.1
  edge384/once     the same, the reference picture of a view drawn once a tick
  memory384        memory base (compiled memory) under the head fitted on it
  memory384/once   the same, the reference picture drawn once a tick

Writes runs/reality/pixel_memory/closed_loop/ only.

  .venv/bin/python scripts/time_reality_pixel_memory_closed_loop.py --town 41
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
from keireality.dataset import file_hash, write_json
from keireality.disocclusion import DisocclusionDrive
from keireality.drive_metrics import summarize
from keireality.encoder import state_hash
from keireality.geometry import orbit_camera, view_pose
from keireality.pixel_memory import PixelMemoryDrive, remember_reference
from keireality.refined_display import RefinedDrive
from keireality.resolution import ResolutionDrive
from keireality.vehicle_edges import VehicleEdgeDrive
from benchmark_reality_closed_loop import compare
from eval_reality_pixel_memory import BASE
from eval_reality_pixel_memory_384 import load_own_head
from reality_closed_loop import Drive, Runtime, TOWNS

OUT = ROOT / "runs/reality/pixel_memory/closed_loop"
MEMORY = dict(step=1.0, keys=40, policy="sticky", closer=1.5, plane=True, despeckle=True, safe_px=1.0)
STEPS, WARMUP = 320, 16
MODES = ("edge384", "edge384/once", "memory384", "memory384/once")


class MemoryRuntime(Runtime):
    def __init__(self, head, kind):
        super().__init__(background_repair=True, vehicle_edge_experiment=True)
        if self.methods["repair384"] != BASE:
            raise ValueError("the release's base display is not the one the memory was evaluated on")
        self.own, self.own_strength, base, cover = load_own_head(head, self.device)
        if base != "M" or cover:
            raise ValueError("a head fitted on the memory base is needed")
        self.kind = kind
        self.view = torch.as_tensor(view_pose(orbit_camera(0)), device=self.device)[None]
        self.warm_s = None
        super().display("repair384")                                   # loads the release's head

    def display(self, mode):
        if mode not in MODES:
            return super().display(mode)
        if mode == "edge384":
            return super().display(mode)
        baseline = RefinedDrive(self.renderer, self.detail, self.refiner, BASE)
        if mode.endswith("/once"):
            remember_reference(baseline.control.reference)
        head, strength = self.resolution_head, self.resolution_strength
        if mode.startswith("memory384"):
            baseline = PixelMemoryDrive(baseline, self.detail, self.device, kind=self.kind, **MEMORY)
            start = perf_counter()
            with torch.inference_mode():
                baseline.warm(self.view)                               # builds the compiled memory before the drive
            torch.cuda.synchronize()
            self.warm_s = perf_counter() - start
            head, strength = self.own, self.own_strength
        native = ResolutionDrive(baseline, head, strength)
        return VehicleEdgeDrive(DisocclusionDrive(native, self.repair, self.repair_strength), self.edge_model, self.edge_confidence)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--town", type=int, default=41)
    p.add_argument("--modes", nargs="+", default=["edge384", "memory384/once", "edge384/once", "edge384"], choices=MODES)
    p.add_argument("--head", default="runs/reality/pixel_memory/fit384/Mr3/head.pt")
    p.add_argument("--memory-class", default="PixelMemoryCompiled")
    p.add_argument("--steps", type=int, default=STEPS)
    a = p.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    dest = OUT / f"town{a.town}"
    dest.mkdir(parents=True, exist_ok=True)
    runtime = MemoryRuntime(ROOT / a.head, getattr(pixel_memory, a.memory_class))
    try:
        driver = state_hash(runtime.agent.model)
        drives, reports, labels = {}, {}, []
        for mode in a.modes:
            label = mode if mode not in drives else f"{mode}#{sum(k.split('#')[0] == mode for k in drives) + 1}"
            labels.append(label)
            runtime.warm_s = None
            drive = Drive(runtime, a.town, mode, capture_trace=True, episode_seed=TOWNS[a.town])
            drive.run(a.steps)
            report = summarize(drive, WARMUP)
            frame, rgb = drive.latest
            if rgb is None or rgb.shape != (192, 384, 3) or rgb.dtype != np.uint8 or np.ptp(rgb) == 0:
                raise ValueError(f"no proper picture from {label}")
            report["last_rgb_tick"] = frame.tick
            report["timing_pass"] = bool(report["ticks"] == a.steps and report["wall_control_hz"] >= 9.9
                                         and report["control_work_ms"]["p95"] <= 100.)
            report["memory_warm_s"] = runtime.warm_s
            generation = np.array([r[2] for r in drive.rendered if r[0] >= WARMUP])
            report["generation_max_ms"] = float(generation.max())
            report["generation_over_100ms"] = int((generation > 100).sum())
            drives[label], reports[label] = drive, report
            name = label.replace("/", "-").replace("#", "-run")
            cv2.imwrite(str(dest / f"{name}.png"), rgb[..., ::-1])
            write_json(dest / f"{name}.json", dict(summary=report, control=drive.steps, rendered=drive.rendered,
                       rendered_columns=["tick", "wall_s", "generation_ms", "observation_to_rgb_ms"]))
            g, o = report["generation_work_ms"], report["observation_to_rgb_ms"]
            print(f'{a.town} {label:16s} {report["wall_control_hz"]:.3f} Hz  control work p50 {report["control_work_ms"]["p50"]:.1f} '
                  f'p95 {report["control_work_ms"]["p95"]:.1f}  display p50 {g["p50"]:.1f} p95 {g["p95"]:.1f} max {generation.max():.1f}  '
                  f'camera to picture p50 {o["p50"]:.1f} p95 {o["p95"]:.1f}  {report["generated_frames"]}/{report["ticks"]} pictures  '
                  f'{len(drive.result["infractions"])} infractions  pass {report["timing_pass"]}'
                  + (f'  (memory built in {runtime.warm_s:.1f} s)' if runtime.warm_s else ""), flush=True)
        if driver != state_hash(runtime.agent.model):
            raise ValueError("the driving weights changed across the drives")
        first = drives[labels[0]]
        paired = {label: compare(first.steps, drives[label].steps, first.result, drives[label].result) for label in labels[1:]}
        for label, c in paired.items():
            print(f'  {label} against {labels[0]}: first camera difference {c["first_camera_difference"]}, first action difference '
                  f'{c["first_action_difference"]}, largest position difference {c["max_xy_delta_m"]:.3f} m, same outcome {c["identical_outcome"]}')
        write_json(dest / "summary.json", dict(town=a.town, episode_seed=TOWNS[a.town], order=labels, methods=reports, paired=paired,
                   steps=a.steps, warmup=WARMUP, dt=runtime.dt, gpu=torch.cuda.get_device_name(), camera_gpu=runtime.env.keiview().gpu,
                   driver_sha256=driver, head=a.head, head_sha256=file_hash(ROOT / a.head), memory=dict(MEMORY, kind=a.memory_class),
                   program=file_hash(Path(__file__)), memory_code=file_hash(ROOT / "keireality/pixel_memory.py")))
    finally:
        runtime.env.close()


if __name__ == "__main__":
    main()
