#!/usr/bin/env python3
"""Camera pixels first (keireality/pixel_memory.py) against A (Phase 2) and E (the stable 256 display under the 384
release) on the validation towns: the five fixed views and the moving sweep, the six release checks, the contour
guards against E, an alignment-free sharpness and the share of the view that comes from camera pixels.

  .venv/bin/python scripts/eval_reality_pixel_memory.py [--towns 40 41] [--out runs/reality/pixel_memory/val]
"""
import argparse
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from keireality.dataset import load_manifest, write_json
from keireality.geometry import ORBIT_ANGLES, orbit_camera, view_pose
from keireality.pixel_memory import PixelMemoryDrive
from keireality.refined_display import RefinedDrive
from keireality.temporal_metrics import correspondence
from keireality.video import quad, write_video
from keisim.render import rays
from collect_reality_sweep import sweep
from diagnose_reality_blur import frozen, inputs
from eval_reality_projection import bytes_rgb
from eval_reality_scene_detail import SceneScores, release
from prepare_reality_projection import checked_fields

DATA = ROOT / "data/reality/p2"
FRESH = ROOT / "data/reality/p2_surface_fresh"      # four towns no display was chosen on (320 ticks, fixed views only)
TRUTH = ROOT / "runs/reality/p2_blur/val/sweep_truth"
BASE = "ray_aa_strong"                      # E: runs/reality/p2_blur/development/paired-selection.json "secondary"
METHODS = ("A", "E", "M", "N")              # M: camera pixels first, with the object guard; N: without it
FIXED = tuple(f"fixed{a:+d}" for a in ORBIT_ANGLES)
TRACKS = (*FIXED, "sweep")


class Under:
    """RefinedDrive in comparison mode, as a display that returns E and remembers A."""
    def __init__(self, model, detail):
        self.drive = RefinedDrive(model, detail, None, BASE, compare=True)
        self.control = self.drive.control
        self.images = {}

    def observe(self, *args):
        self.drive.observe(*args)

    def render(self, view, slot=0):
        self.images[slot] = self.drive.render(view, slot)
        return self.images[slot][BASE]


def sharpness(image, gt):
    num = den = 0.
    for a, b in ((np.s_[:-1, :], np.s_[1:, :]), (np.s_[:, :-1], np.s_[:, 1:])):
        num += np.abs(image[b] - image[a]).mean(-1).sum(dtype=np.float64)
        den += np.abs(gt[b] - gt[a]).mean(-1).sum(dtype=np.float64)
    return num, den


@torch.inference_mode()
def generate(data, rows, modules, device, path, memory, tracks):
    pilot, head, model, detail = modules
    under = Under(model, detail)
    guarded = PixelMemoryDrive(under, detail, device, guard=True, **memory)
    views = {a: torch.tensor(view_pose(orbit_camera(a)), device=device)[None] for a in range(-36, 37, 3)}
    n = sum(r["count"] for r in rows)
    frames = np.lib.format.open_memmap(path, "w+", np.float32, (n, len(tracks), len(METHODS), 128, 256, 3))
    cover = np.zeros((n, len(tracks), 3))          # camera pixels, of which from the current tick, key frames used
    times = []
    tick = 0
    for row in rows:
        raw = checked_fields(data, row, ("step", "rgb_in", "t_sim", "delta_pose"))
        for j, t in enumerate(raw["t_sim"]):
            _, f = inputs(pilot, head, raw["rgb_in"][j], device, tick == 0)
            guarded.observe(f, row["episode_id"], t, raw["delta_pose"][j])
            for slot, angle in enumerate((*ORBIT_ANGLES, sweep(tick))[:len(tracks)]):
                torch.cuda.synchronize()
                start = perf_counter()
                out, e, covered, now = guarded.render(views[angle], slot, parts=True)
                torch.cuda.synchronize()
                middle = perf_counter()
                size = e.shape[-2:]
                rgb, free, _ = guarded.memory.render(views[angle], size)
                plain = torch.where(free, rgb, e.float())
                a = under.images[slot]["A"]
                frames[tick, slot] = torch.cat((a, e, out, plain)).permute(0, 2, 3, 1).float().cpu().numpy()
                cover[tick, slot] = (covered.float().mean().item(), now.float().mean().item(), guarded.memory.used)
                if tick >= 8:
                    times.append(1000 * (middle - start))
            tick += 1
    frames.flush()
    if not np.isfinite(frames).all():
        raise ValueError("nonfinite output")
    return frames, cover, times


def score(data, rows, frames, cover, town, dest, tracks):
    TRACKS = tracks
    n = len(frames)
    groups = (("A", "E", "M"), ("A", "E", "N"))
    total = [[SceneScores() for _ in groups] for _ in TRACKS]
    errors = [[None] * len(groups) for _ in TRACKS]
    sharp = np.zeros((len(TRACKS), len(METHODS), 2))
    angles = sorted({sweep(t) for t in range(48)} | set(ORBIT_ANGLES))
    cameras = {a: orbit_camera(a) for a in angles}
    directions = {a: rays.camera_rays(c) for a, c in cameras.items()}
    previous = [None] * len(TRACKS)
    moving = None
    if "sweep" in TRACKS:
        with np.load(TRUTH / f"town{town}.npz") as saved:
            moving = {k: saved[k] for k in saved.files}
    clips = {0: [], len(TRACKS) - 1: [], ORBIT_ANGLES.index(36): []}
    tick = 0
    for row in rows:
        truth = checked_fields(data, row, ("rgb_target", "depth_target", "seg_target", "view_pose", "visibility_now", "ego_pose_world"))
        for j in range(row["count"]):
            pose = truth["ego_pose_world"][j]
            if moving is not None and moving["angle"][tick] != sweep(tick):
                raise ValueError("sweep teacher does not match")
            for k, track in enumerate(TRACKS):
                if k < len(ORBIT_ANGLES):
                    angle = ORBIT_ANGLES[k]
                    if not np.allclose(truth["view_pose"][j, k], view_pose(cameras[angle]), atol=1e-6, rtol=0):
                        raise ValueError("teacher view does not match")
                    gt, seg, depth, seen = (truth[key][j, k] for key in ("rgb_target", "seg_target", "depth_target", "visibility_now"))
                else:
                    angle = sweep(tick)
                    gt, seg, depth, seen = (moving[key][tick] for key in ("rgb", "seg", "depth", "seen"))
                now = (seg, depth, pose)
                warp = None
                if previous[k] is not None:
                    old, old_camera = previous[k]
                    warp = correspondence(cameras[angle], directions[angle], now, old, previous_camera=old_camera)
                target = gt.astype(np.float32) / 255
                for g, names in enumerate(groups):
                    images = frames[tick, k, [METHODS.index(m) for m in names]]
                    errors[k][g] = total[k][g].add(images, target, seg, seen == 1, .10, warp, errors[k][g])
                for m in range(len(METHODS)):
                    sharp[k, m] += sharpness(frames[tick, k, m], target)
                previous[k] = now, cameras[angle]
                if k in clips:
                    clips[k].append((gt.copy(), *bytes_rgb(frames[tick, k, :3]), angle))
            tick += 1
    report = {}
    for k, track in enumerate(TRACKS):
        merged = total[k][0].report(groups[0])
        other = total[k][1].report(groups[1])
        merged["N"] = other["N"]
        for cls, values in other["classes"].items():
            for key in ("edge", "l1"):
                merged["classes"][cls][key]["N"] = values[key]["N"]
        row = {m: dict(merged[m], sharpness=float(sharp[k, i, 0] / sharp[k, i, 1])) for i, m in enumerate(METHODS)}
        row["classes"] = {c: dict(share=v["pixels"] / (n * 128 * 256), edge=v["edge"], l1={m: float(x) for m, x in v["l1"].items()})
                          for c, v in merged["classes"].items()}
        static = merged["static_by_class"]
        for cls, values in other["static_by_class"].items():
            static[cls]["N"] = values["N"]
        row["flicker_by_class"] = static
        row["camera_pixels"] = dict(share=float(cover[:, k, 0].mean()), from_current_tick=float(cover[:, k, 1].mean()),
                                    key_frames_used=float(cover[:, k, 2].mean()))
        row["checks"] = {}
        for m in ("E", "M", "N"):
            six = release(dict(A=merged["A"], C=merged[m]))
            marking = merged["classes"].get("marking", {}).get("edge", {})
            guards = dict(vehicle=merged[m]["silhouette"] >= merged["E"]["silhouette"] - 1e-5,
                          marking=marking.get(m) is not None and marking[m] >= marking["E"] - 1e-5)
            row["checks"][m] = dict(six_vs_A=six, contours_vs_E=guards)
        report[track] = row
    if dest is not None:
        for k, frames_k in clips.items():
            name = TRACKS[k]

            def panels():
                for t, (gt, a, e, m, angle) in enumerate(frames_k):
                    panel = quad([(gt, f"正解　町{town}　{t/10:.1f}秒　{angle:+d}°"), (a, "A　元のPhase 2"),
                                  (e, "E　現行（384版の土台）"), (m, "M　カメラの画素を先に貼る")])
                    if t == n // 2:
                        Image.fromarray(panel).save(dest / f"town{town}-{name}.png")
                    yield panel
            if write_video(dest / f"town{town}-{name}.mp4", panels()) != n:
                raise ValueError("incomplete movie")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--towns", type=int, nargs="+", default=[40, 41])
    p.add_argument("--fresh", action="store_true", help="the four fresh towns' 320-tick drives (fixed views, no sweep)")
    p.add_argument("--out", default="runs/reality/pixel_memory/val")
    p.add_argument("--step", type=float, default=1.0)
    p.add_argument("--keys", type=int, default=40)
    p.add_argument("--no-video", action="store_true")
    p.add_argument("--policy", choices=("sticky", "newest"), default="sticky")
    p.add_argument("--closer", type=float, default=1.5)
    p.add_argument("--no-plane", action="store_true")
    p.add_argument("--no-despeckle", action="store_true")
    p.add_argument("--safe-px", type=float, default=0.)
    p.add_argument("--smooth", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    dest = ROOT / a.out
    dest.mkdir(parents=True, exist_ok=True)
    data, split, tracks = (FRESH, "test", FIXED) if a.fresh else (DATA, "val", TRACKS)
    raw = load_manifest(data)
    modules = frozen("cuda")
    memory = dict(step=a.step, keys=a.keys, policy=a.policy, closer=a.closer, plane=not a.no_plane, despeckle=not a.no_despeckle,
                  safe_px=a.safe_px, smooth=a.smooth)
    result = dict(memory=memory, base=BASE, towns={})
    for town in a.towns:
        rows = [r for r in raw["shards"] if r["split"] == split and r["town_seed"] == town]
        if not rows:
            raise ValueError(f"no drive of town {town}")
        path = dest / f"town{town}-outputs.npy"
        frames, cover, times = generate(data, rows, modules, "cuda", path, memory, tracks)
        report = score(data, rows, frames, cover, town, None if a.no_video else dest, tracks)
        report["render_ms"] = dict(p50=float(np.percentile(times, 50)), p95=float(np.percentile(times, 95)))
        result["towns"][town] = report
        del frames
        path.unlink()
        write_json(dest / f"town{town}.json", report)
        for track in [t for t in ("fixed+0", "fixed+36", "fixed-36", "sweep") if t in tracks]:
            r = report[track]
            print(f"town {town} {track:9s} camera pixels {r['camera_pixels']['share']*100:4.1f}% (now {r['camera_pixels']['from_current_tick']*100:4.1f}%)")
            for m in METHODS:
                x = r[m]
                six = "" if m == "A" else f"  six {sum(r['checks'][m]['six_vs_A'].get('checks', {}).values())}/6  contours vs E {r['checks'][m]['contours_vs_E']}" if m != "E" else f"  six {sum(r['checks'][m]['six_vs_A'].get('checks', {}).values())}/6"
                print(f"   {m}  L1 {x['all_l1']:.4f}  SSIM {x['ssim']:.4f}  contour {x['scene_edges']*100:5.2f}%  car contour {x['silhouette']*100:5.2f}%"
                      f"  flicker {x['static_flicker']:.4f}  vacated {x['vacated_l1']:.4f}  sharpness {x['sharpness']:.2f}{six}")
        r = report["fixed+0"]
        print("   chase by class: share | L1 E / M | contour E / M | flicker E / M")
        for cls, v in r["classes"].items():
            fl = r["flicker_by_class"].get(cls, {})
            if v["share"] < .003:
                continue
            e, m = v["edge"].get("E"), v["edge"].get("M")
            print(f"     {cls:11s} {v['share']*100:5.1f}% | {v['l1']['E']:.3f} / {v['l1']['M']:.3f} | "
                  f"{(e or 0)*100:5.1f}% / {(m or 0)*100:5.1f}% | " + (f"{fl['E']:.4f} / {fl['M']:.4f}" if fl else "-"))
        print(f"town {town} render ms p50 {report['render_ms']['p50']:.1f} p95 {report['render_ms']['p95']:.1f}", flush=True)
    write_json(dest / "metrics.json", result)


if __name__ == "__main__":
    main()
