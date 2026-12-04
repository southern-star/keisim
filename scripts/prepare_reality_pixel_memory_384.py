#!/usr/bin/env python3
"""The 384 head's inputs on its fit and selection towns, once on each 256x128 base: E (the release) and M (camera
pixels first, keireality/pixel_memory.py). Same captured drives as the release's own head
(runs/reality/p2_resolution/capture, read only), the vehicle-edge depth of v1.2.0-alpha.1 on.

Writes runs/reality/pixel_memory/features384/town{N}/{inputs_E,inputs_M,cover}.npy. Truth, labels and the scoring
geometry (warp, visible) stay where the release keeps them.

  .venv/bin/python scripts/prepare_reality_pixel_memory_384.py [--towns 0 1 2 3 4 5 6 7]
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
from keireality.dataset import file_hash, write_json
from keireality.geometry import orbit_camera, relative_pose, view_pose
from keireality.resolution import CHANNELS, SIZE
from collect_reality_resolution import CFG, open_fields
from collect_reality_sweep import sweep
from diagnose_reality_blur import frozen, inputs
from eval_reality_pixel_memory_384 import CAPTURE, VISIBLE, Displays

OUT = ROOT / "runs/reality/pixel_memory/features384"
MEMORY = dict(step=1.0, keys=40, policy="sticky", closer=1.5, plane=True, despeckle=True, safe_px=1.0)


@torch.inference_mode()
def prepare(town, modules, device):
    dest = OUT / f"town{town}"
    if (dest / "features.json").exists():
        print("town", town, "is there", flush=True)
        return
    dest.mkdir(parents=True, exist_ok=True)
    pilot, depth_head = modules[:2]
    raw = open_fields(CAPTURE / f"town{town}")
    released = open_fields(VISIBLE / f"town{town}")["inputs"]          # the release's own inputs: E base, no edge depth
    n = len(raw["pose"])
    displays = Displays(modules, device, MEMORY, edges=True)
    views = {a: torch.tensor(view_pose(orbit_camera(a)), device=device)[None] for a in range(-36, 37, 3)}
    fields = {base: np.lib.format.open_memmap(dest / f"inputs_{base}.npy", "w+", np.float16, (n, 2, *SIZE, CHANNELS))
              for base in ("E", "M")}
    cover = np.lib.format.open_memmap(dest / "cover.npy", "w+", np.uint8, (n, 2, *SIZE))
    gap = np.zeros(2)
    share = np.zeros(2)
    start = perf_counter()
    for t in range(n):
        rgb = np.ascontiguousarray(raw["cameras"][t][..., ::-1])                 # the capture keeps the cameras as BGR
        _, features = inputs(pilot, depth_head, rgb, device, t == 0)
        delta = relative_pose(raw["pose"][t - 1] if t else None, raw["pose"][t])
        displays.observe(features, town, float(raw["nav"][t, 0]), delta)
        for slot, angle in enumerate((0, sweep(t))):
            x, drawn = displays.features(views[angle], slot)
            for base, field in fields.items():
                if not torch.isfinite(x[base]).all():
                    raise ValueError(f"nonfinite inputs {town}/{t}/{slot}/{base}")
                field[t, slot] = x[base][0].permute(1, 2, 0).half().cpu().numpy()
            cover[t, slot] = drawn[0, 0].clamp(0, 1).mul(255).round().byte().cpu().numpy()
            old = released[t, slot].astype(np.float32)
            new = fields["E"][t, slot].astype(np.float32)
            gap += (np.abs(new[..., :3] - old[..., :3]).mean(), np.abs(new - old).mean())
            share[slot] += drawn.mean().item()
    for field in (*fields.values(), cover):
        field.flush()
    report = dict(town=town, ticks=n, channels=CHANNELS, memory=MEMORY, edges=True,
                  e_against_release_inputs=dict(base_mean_abs=float(gap[0] / (2 * n)), all_mean_abs=float(gap[1] / (2 * n))),
                  memory_share=dict(chase=float(share[0] / n), sweep=float(share[1] / n)),
                  capture=file_hash(CAPTURE / f"town{town}/capture.json"),
                  program=file_hash(Path(__file__)), memory_code=file_hash(ROOT / "keireality/pixel_memory.py"))
    write_json(dest / "features.json", report)
    print(f"town {town}: {n} ticks x 2 tracks in {perf_counter() - start:.0f} s; memory covers {share[0] / n * 100:.1f}% (chase) "
          f"{share[1] / n * 100:.1f}% (sweep); E inputs against the release's: base {gap[0] / (2 * n):.4f}, all {gap[1] / (2 * n):.4f}",
          flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--towns", type=int, nargs="+", default=[*CFG["fit_towns"], *CFG["selection_towns"]])
    a = p.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    modules = frozen("cuda")
    for town in a.towns:
        prepare(town, modules, "cuda")
