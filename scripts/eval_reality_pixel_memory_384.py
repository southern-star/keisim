#!/usr/bin/env python3
"""Does the camera-pixel memory (keireality/pixel_memory.py) still help after the 384 release's finishing stages?

The release (keireality-384-v1.2.0-alpha.1): vehicle-edge depth -> E (256x128) -> 384 head -> background repair.
On the same observations:
  R      the release as it is
  RM     the release with M (camera pixels first, 256x128) in the place of E under the 384 head
  R+M    the release, and the camera-pixel memory drawn at 384x192 over it (the release where the memory has no
         safe colour)
  RM+M   both
  E^ M^  the two 256x128 displays, bicubic to 384x192 (controls)
  --head NAME=PATH   one more picture: a 384 head fitted by fit_reality_pixel_memory_384.py (its base, E or M, and
         its strength come with the weights), the same background repair after it
R+M and RM+M are drawn only with --paste.

native (default): towns 40 / 41, KeiPilot's own 320-tick drives with 384x192 truth of the chase view and the sweep
  (runs/reality/p2_resolution/capture), the release's native scorer plus L1 / SSIM / sharpness.
--grid val|fresh: the 256x128 protocol of the release gate (one antialiased bicubic reduction, six checks against A),
  chase view and sweep, on the validation drives or the four fresh towns.

  .venv/bin/python scripts/eval_reality_pixel_memory_384.py [--towns 41 40] [--ticks 320]
  .venv/bin/python scripts/eval_reality_pixel_memory_384.py --grid fresh --towns 20400 20401 20402 20403
"""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from keireality.dataset import file_hash, load_manifest, write_json
from keireality.disocclusion import BackgroundRepair, DisocclusionDrive
from keireality.geometry import ORBIT_ANGLES, orbit_camera, relative_pose, view_pose
from keireality.metrics import local_ssim
from keireality import pixel_memory
from keireality.pixel_memory import MOVING, PixelMemory, remember_reference
from keireality.refined_display import RefinedDrive
from keireality.resolution import CHANNELS, SIZE, ResolutionDrive, ResolutionHead
from keireality.temporal_metrics import correspondence
from keireality.video import quad, write_video
from keisim.config import SEM
from keisim.render import rays
from collect_reality_resolution import open_fields
from collect_reality_sweep import sweep
from diagnose_reality_blur import frozen, inputs
from eval_reality_pixel_memory import BASE, DATA, FRESH, TRUTH, sharpness
from eval_reality_projection import bytes_rgb
from eval_reality_scene_detail import NAMES, SceneScores, release
from prepare_reality_projection import checked_fields
from reality_vehicle_edge_release import load_vehicle_edge_experiment
from score_reality_resolution import Scores, bytes_rgb as tensor_bytes

CAPTURE = ROOT / "runs/reality/p2_resolution/capture"
VISIBLE = ROOT / "runs/reality/p2_resolution/features"          # only `visible` and `warp` (scoring geometry) are read
FRESH_SWEEP = ROOT / "runs/reality/release384_gate/fresh"
NATIVE = ["E^", "M^", "R", "RM"]                 # main() adds the pictures asked for
GRID = ["A", "E", "M", "R", "RM"]
SHOWN = ["R", "RM", "M"]                        # the three pictures beside the truth in stills and movies
CLASSES = sorted(SEM, key=SEM.get)
TITLES = {"R": "R　現行の384版", "RM": "RM　土台をカメラ画素先貼りに", "R+M": "R+M　384で上から貼る",
          "RM+M": "RM+M　両方", "M": "M　先貼り（256）", "M^": "M^　先貼り（256を拡大）",
          "RM*": "RM*　先貼り土台＋学習し直した仕上げ段", "R*": "R*　現行土台＋同じ手順で学習し直し",
          "RMc": "RMc　先貼り土台＋学習し直し（貼った範囲も入力）", "R3": "R3　現行土台＋学習3倍",
          "RM3": "RM3　先貼り土台＋学習3倍", "RMc3": "RMc3　先貼り土台＋学習3倍（貼った範囲も入力）"}


def title(name):
    return TITLES.get(name, name)


def load_head(device):
    folder = ROOT / "runs/reality/p2_resolution/fit"
    selection = json.loads((folder / "selection.json").read_text())
    if file_hash(folder / "head.pt") != selection["checkpoint"] or file_hash(ROOT / "keireality/resolution.py") != selection["model"]:
        raise ValueError("the 384 head differs from the selected one")
    head = ResolutionHead().to(device, memory_format=torch.channels_last)
    head.load_state_dict(torch.load(folder / "head.pt", map_location="cpu")["model"])
    return head.eval().requires_grad_(False), selection["strength"]


def load_repair(device):
    folder = ROOT / "runs/reality/disocclusion384/fit"
    selection = json.loads((folder / "selection.json").read_text())
    if (selection["method"] != "learned" or file_hash(folder / "repair.pt") != selection["repair"]
            or selection["model"] != file_hash(ROOT / "keireality/disocclusion.py")):
        raise ValueError("the background repair differs from the selected one")
    model = BackgroundRepair().to(device, memory_format=torch.channels_last)
    model.load_state_dict(torch.load(folder / "repair.pt", map_location="cpu")["model"])
    return model.eval().requires_grad_(False), selection["strength"]


class CoverHead(ResolutionHead):
    """The 384 head with one more input: where its base holds a remembered camera pixel."""
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(CHANNELS + 1, 24, 3, padding=1, padding_mode="replicate")


class CoverDrive(ResolutionDrive):
    def prepare(self, view, slot=0):
        low, x = super().prepare(view, slot)
        return low, torch.cat((x, self.baseline.cover(slot).to(x.dtype)), 1)


class ReleaseInputs(nn.Module):
    """The background repair was fitted on the release head's 17 inputs."""
    def __init__(self, repair):
        super().__init__()
        self.repair = repair

    def forward(self, release, inputs, context, strength=1.):
        return self.repair(release, inputs[:, :CHANNELS], context, strength)


def load_own_head(path, device):
    """A head of fit_reality_pixel_memory_384.py: (head, strength, base 'E' or 'M', whether it reads the coverage)."""
    state = torch.load(path, map_location="cpu")
    head = (CoverHead if state["cover"] else ResolutionHead)().to(device, memory_format=torch.channels_last)
    head.load_state_dict(state["model"])
    return head.eval().requires_grad_(False), float(state["strength"]), state["base"], bool(state["cover"])


def cover_map(covered):
    """Where the memory drew, on the 384x192 grid of the head's inputs (soft like the bicubic base)."""
    return F.interpolate(covered.float(), size=SIZE, mode="bilinear", align_corners=False)


class Pick:
    """What a 384 head sees as its 256x128 baseline: an image the shared tick has already drawn."""
    def __init__(self, owner, name):
        self.owner, self.name = owner, name

    @property
    def control(self):
        return self.owner.under.control

    def observe(self, *args):
        pass

    def render(self, view, slot=0):
        return self.owner.low[slot][self.name]

    def cover(self, slot=0):
        return cover_map(self.owner.low[slot]["cover"])


OPTIONS = dict(kind=PixelMemory, once=False)          # --memory-class, --once


class Displays:
    """One observation per tick for every display; per view: A, E, M (256x128) and the 384x192 pictures."""
    def __init__(self, modules, device, memory, *, edges=True, guard_p=.25, heads=(), paste=False):
        _, _, renderer, detail = modules
        self.under = RefinedDrive(renderer, detail, None, BASE, compare=True)
        self.memory = OPTIONS["kind"](device, **memory)
        if OPTIONS["once"]:
            remember_reference(self.under.control.reference)
        head, strength = load_head(device)
        repair, repair_strength = load_repair(device)
        self.edge = load_vehicle_edge_experiment(device) if edges else None
        # R first: its repair stage reads the surface the E render has just left in the shared display
        self.chains = {name: DisocclusionDrive(ResolutionDrive(Pick(self, base), head, strength), repair, repair_strength)
                       for name, base in (("R", "E"), ("RM", "M"))}
        for name, path in heads:
            own, own_strength, base, cover = load_own_head(path, device)
            native = (CoverDrive if cover else ResolutionDrive)(Pick(self, base), own, own_strength)
            self.chains[name] = DisocclusionDrive(native, ReleaseInputs(repair) if cover else repair, repair_strength)
        self.guard_p = guard_p
        self.paste = paste
        self.low = {}
        self.ms = {k: [] for k in ("E", "M256", *self.chains, "M384")}

    @torch.inference_mode()
    def observe(self, features, episode, t, delta):
        if self.edge is not None:
            model, confidence = self.edge
            features = dict(features, estimated_depth=model.metres(features, confidence))
        self.under.observe(features, episode, t, delta)
        colors = self.under.control.encoded[0]
        self.memory.observe(colors, features["estimated_depth"], features["source_logits"], episode, t, delta)
        for chain in self.chains.values():
            chain.observe(features, episode, t, delta)
        self.low = {}

    def _timed(self, key, work, record):
        torch.cuda.synchronize()
        start = perf_counter()
        out = work()
        torch.cuda.synchronize()
        if record:
            self.ms[key].append(1000 * (perf_counter() - start))
        return out

    def bases(self, view, slot, record):
        """A, E and M at 256x128; leaves them where the 384 heads look for their base."""
        images = self._timed("E", lambda: self.under.render(view, slot), record)
        e = images[BASE].float()
        # older frames do not fill where the base renderer's own semantics of the view show a car or a pedestrian
        objects = self.under.control.reference.render(view)[1].float().softmax(1)[:, list(MOVING)].sum(1, keepdim=True)

        def blocked(size, window):
            x = F.interpolate(objects, size=size, mode="bilinear", align_corners=False)
            return F.max_pool2d(x, window, 1, window // 2)[0, 0] > self.guard_p
        rgb, covered, _ = self._timed("M256", lambda: self.memory.render(view, e.shape[-2:], history_allowed=~blocked(e.shape[-2:], 5)), record)
        m = torch.where(covered, rgb, e)
        self.low[slot] = {"E": images[BASE], "M": m, "cover": covered}
        return images["A"].float(), e, m, covered, blocked

    @torch.inference_mode()
    def features(self, view, slot):
        """The 384 head's 17 inputs of this view on each base, and where the memory drew (for fitting a head)."""
        _, _, _, covered, _ = self.bases(view, slot, False)
        return {base: self.chains[name].native.prepare(view, slot)[1] for name, base in (("R", "E"), ("RM", "M"))}, cover_map(covered)

    @torch.inference_mode()
    def render(self, view, slot, record=True):
        a, e, m, covered, blocked = self.bases(view, slot, record)
        out = {"A": a, "E": e, "M": m}
        for name, chain in self.chains.items():
            out[name] = self._timed(name, lambda chain=chain: chain.render(view, slot), record).float()
        share = None
        if self.paste:
            rgb, high, _ = self._timed("M384", lambda: self.memory.render(view, SIZE, history_allowed=~blocked(SIZE, 7)), record)
            out["R+M"], out["RM+M"] = torch.where(high, rgb, out["R"]), torch.where(high, rgb, out["RM"])
            share = high.float().mean().item()
        return out, (covered.float().mean().item(), share)


def up(x):
    return F.interpolate(x, size=SIZE, mode="bicubic", align_corners=False).clamp(0, 1)


def down(x):
    return F.interpolate(x, size=(128, 256), mode="bicubic", align_corners=False, antialias=True).clamp(0, 1)


def timing(displays):
    ms = {k: (float(np.percentile(v, 50)), float(np.percentile(v, 95))) for k, v in displays.ms.items() if v}
    return {k: dict(p50=a, p95=b) for k, (a, b) in ms.items()}


# ---------------------------------------------------------------------------------------------- native 384x192

class Extra:
    """L1 (all, seen now, not seen now, by class), SSIM and the alignment-free sharpness at the native size."""
    def __init__(self, names):
        self.names = names
        self.l1 = np.zeros((len(names), 3))
        self.pixels = np.zeros(3)
        self.ssim = np.zeros(len(names))
        self.sharp = np.zeros((len(names), 2))
        self.class_l1 = np.zeros((len(names), len(CLASSES)))
        self.class_n = np.zeros(len(CLASSES))
        self.frames = 0

    def frame(self, images, gt, seg, seen):
        gt = gt.astype(np.float32) / 255
        images = images.astype(np.float32) / 255
        mae = np.abs(images - gt).mean(-1)
        self.pixels += (seg.size, seen.sum(), (~seen).sum())
        self.class_n += np.bincount(seg.ravel(), minlength=len(CLASSES))
        self.frames += 1
        for i, x in enumerate(images):
            self.l1[i] += (mae[i].sum(dtype=np.float64), mae[i][seen].sum(dtype=np.float64), mae[i][~seen].sum(dtype=np.float64))
            self.ssim[i] += local_ssim(x, gt).mean()
            self.sharp[i] += sharpness(x, gt)
            self.class_l1[i] += np.bincount(seg.ravel(), weights=mae[i].ravel(), minlength=len(CLASSES))

    def results(self):
        return {m: dict(l1=float(self.l1[i, 0] / self.pixels[0]), l1_seen_now=float(self.l1[i, 1] / self.pixels[1]),
                        l1_not_seen_now=float(self.l1[i, 2] / self.pixels[2]), ssim=float(self.ssim[i] / self.frames),
                        sharpness=float(self.sharp[i, 0] / self.sharp[i, 1]),
                        class_l1={c: float(self.class_l1[i, k] / n) for k, (c, n) in enumerate(zip(CLASSES, self.class_n)) if n})
                for i, m in enumerate(self.names)}, {c: float(n / self.pixels[0]) for c, n in zip(CLASSES, self.class_n) if n}


@torch.inference_mode()
def native_town(town, modules, memory, device, dest, ticks, edges, video, heads=(), paste=False):
    pilot, depth_head = modules[:2]
    raw = open_fields(CAPTURE / f"town{town}")
    geometry = open_fields(VISIBLE / f"town{town}")
    n = min(ticks, len(raw["pose"]))
    displays = Displays(modules, device, memory, edges=edges, heads=heads, paste=paste)
    views = {a: torch.tensor(view_pose(orbit_camera(a)), device=device)[None] for a in range(-36, 37, 3)}
    tracks = ("chase", "sweep")
    scores = [Scores(list(NATIVE)) for _ in tracks]
    extras = [Extra(NATIVE) for _ in tracks]
    cover = np.full((n, 2, 2), np.nan)
    shown = [k + "^" if k in ("E", "M") else k for k in SHOWN]
    clips = [np.zeros((n, len(shown), *SIZE, 3), np.uint8) for _ in tracks]
    check = []
    for t in range(n):
        rgb = np.ascontiguousarray(raw["cameras"][t][..., ::-1])                 # the capture keeps the cameras as BGR
        _, features = inputs(pilot, depth_head, rgb, device, t == 0)
        delta = relative_pose(raw["pose"][t - 1] if t else None, raw["pose"][t])
        displays.observe(features, town, float(raw["nav"][t, 0]), delta)
        for slot, angle in enumerate((0, sweep(t))):
            out, (cover[t, slot, 0], high) = displays.render(views[angle], slot, record=t >= 8)
            if high is not None:
                cover[t, slot, 1] = high
            if "baseline" in geometry:                                           # the release's own cached E of this tick
                mine = tensor_bytes(out["E"])[0].astype(np.int16)
                check.append(np.abs(mine - geometry["baseline"][t, slot].astype(np.int16)).mean())
            stack = torch.cat((up(out["E"]), up(out["M"]), *(out[k] for k in NATIVE[2:])))
            if not torch.isfinite(stack).all():
                raise ValueError("nonfinite output")
            images = tensor_bytes(stack)
            gt, seg, seen = raw["rgb"][t, slot], raw["labels"][t, slot], geometry["visible"][t, slot]
            scores[slot].frame(images, gt, seg, seen, geometry["warp"][t, slot])
            extras[slot].frame(images, gt, seg, seen)
            clips[slot][t] = images[[NATIVE.index(k) for k in shown]]
    report = dict(ticks=n, edges=edges, baseline_check_mean_abs_8bit=float(np.mean(check)) if check else None,
                  render_ms=timing(displays), tracks={})
    for slot, track in enumerate(tracks):
        row = scores[slot].results()
        extra, share = extras[slot].results()
        report["tracks"][track] = dict(counts=row["counts"], class_share=share,
                                       memory_share=dict(at_256=float(cover[:, slot, 0].mean()),
                                                         at_384=None if np.isnan(cover[:, slot, 1]).any() else float(cover[:, slot, 1].mean())),
                                       methods={m: dict(row["methods"][m], **extra[m]) for m in NATIVE})
        if video:
            def panels():
                for t in range(n):
                    angle = 0 if slot == 0 else sweep(t)
                    tiles = [(raw["rgb"][t, slot], f"正解384　町{town}　{t / 10:.1f}秒　{angle:+d}°")]
                    tiles += [(clips[slot][t, i], title(k)) for i, k in enumerate(shown)]
                    panel = quad(tiles)
                    if t in (n // 4, n // 2, 3 * n // 4):
                        Image.fromarray(panel).save(dest / f"town{town}-{track}-{t:03d}.png")
                    yield panel
            if write_video(dest / f"town{town}-{track}.mp4", panels()) != n:
                raise ValueError("incomplete movie")
    write_json(dest / f"town{town}.json", report)
    print(f"town {town}: {n} ticks, E against the release's cached E: {report['baseline_check_mean_abs_8bit']} (8-bit levels)")
    for track in tracks:
        r = report["tracks"][track]
        print(f"  {track}: memory covers {r['memory_share']['at_256'] * 100:.1f}% at 256")
        print("    method   L1     seen   unseen SSIM   sharp  car-c  line-c flicker bld-fl veg-fl")
        for m in NATIVE:
            x = r["methods"][m]
            print(f"    {m:6s} {x['l1']:.4f} {x['l1_seen_now']:.4f} {x['l1_not_seen_now']:.4f} {x['ssim']:.4f} {x['sharpness']:5.2f}"
                  f"  {x['vehicle_contrast']:.3f}  {x['white_line_contrast']:.3f}  {x['static_flicker']:.4f} "
                  f"{x['building_flicker']:.4f} {x['vegetation_flicker']:.4f}")
        print(f"    class L1 ({' / '.join(NATIVE[2:])}): " + "  ".join(
            f"{c} {s * 100:.0f}% " + "/".join(f"{r['methods'][m]['class_l1'][c]:.3f}" for m in NATIVE[2:])
            for c, s in r["class_share"].items() if s >= .01))
    print("  render ms (p50): " + "  ".join(f"{k} {v['p50']:.0f}" for k, v in report["render_ms"].items()), flush=True)
    return report


# ---------------------------------------------------------------------------------------------- 256x128 protocol

@torch.inference_mode()
def grid_generate(data, rows, modules, memory, device, path, tracks, edges, heads=(), paste=False):
    pilot, depth_head = modules[:2]
    displays = Displays(modules, device, memory, edges=edges, heads=heads, paste=paste)
    views = {a: torch.tensor(view_pose(orbit_camera(a)), device=device)[None] for a in range(-36, 37, 3)}
    n = sum(r["count"] for r in rows)
    frames = np.lib.format.open_memmap(path, "w+", np.float32, (n, len(tracks), len(GRID), 128, 256, 3))
    tick = 0
    for row in rows:
        raw = checked_fields(data, row, ("step", "rgb_in", "t_sim", "delta_pose"))
        for j, t in enumerate(raw["t_sim"]):
            _, features = inputs(pilot, depth_head, raw["rgb_in"][j], device, tick == 0)
            displays.observe(features, row["episode_id"], t, raw["delta_pose"][j])
            for slot, track in enumerate(tracks):
                angle = sweep(tick) if track == "sweep" else int(track[5:])
                out, _ = displays.render(views[angle], slot, record=tick >= 8)
                stack = torch.cat([out[k] if out[k].shape[-2:] == (128, 256) else down(out[k]) for k in GRID])
                frames[tick, slot] = stack.permute(0, 2, 3, 1).float().cpu().numpy()
            tick += 1
    frames.flush()
    if not np.isfinite(frames).all():
        raise ValueError("nonfinite output")
    return frames, timing(displays)


def grid_score(data, rows, frames, town, tracks, teacher, dest):
    n = len(frames)
    candidates = [m for m in GRID if m not in ("A", "E")]
    total = [[SceneScores() for _ in candidates] for _ in tracks]
    errors = [[None] * len(candidates) for _ in tracks]
    sharp = np.zeros((len(tracks), len(GRID), 2))
    cameras = {a: orbit_camera(a) for a in range(-36, 37, 3)}
    directions = {a: rays.camera_rays(c) for a, c in cameras.items()}
    previous = [None] * len(tracks)
    moving = None
    if "sweep" in tracks:
        with np.load(teacher) as saved:
            moving = {k: saved[k] for k in saved.files}
        if len(moving["angle"]) != n:
            raise ValueError("the sweep teacher covers another drive")
    shown = list(SHOWN)
    clips = [[] for _ in tracks]
    tick = 0
    for row in rows:
        truth = checked_fields(data, row, ("rgb_target", "depth_target", "seg_target", "view_pose", "visibility_now", "ego_pose_world"))
        for j in range(row["count"]):
            pose = truth["ego_pose_world"][j]
            for k, track in enumerate(tracks):
                if track == "sweep":
                    angle = sweep(tick)
                    if moving["angle"][tick] != angle:
                        raise ValueError("sweep teacher does not match")
                    gt, seg, depth, seen = (moving[key][tick] for key in ("rgb", "seg", "depth", "seen"))
                else:
                    angle = int(track[5:])
                    i = ORBIT_ANGLES.index(angle)
                    if not np.allclose(truth["view_pose"][j, i], view_pose(cameras[angle]), atol=1e-6, rtol=0):
                        raise ValueError("teacher view does not match")
                    gt, seg, depth, seen = (truth[key][j, i] for key in ("rgb_target", "seg_target", "depth_target", "visibility_now"))
                now = (seg, depth, pose)
                warp = None
                if previous[k] is not None:
                    old, old_camera = previous[k]
                    warp = correspondence(cameras[angle], directions[angle], now, old, previous_camera=old_camera)
                target = gt.astype(np.float32) / 255
                for g, name in enumerate(candidates):
                    images = frames[tick, k, [GRID.index(m) for m in ("A", "E", name)]]
                    errors[k][g] = total[k][g].add(images, target, seg, seen == 1, .10, warp, errors[k][g])
                for m in range(len(GRID)):
                    sharp[k, m] += sharpness(frames[tick, k, m], target)
                previous[k] = now, cameras[angle]
                clips[k].append((gt.copy(), *bytes_rgb(frames[tick, k, [GRID.index(m) for m in shown]]), angle))
            tick += 1
    report = {}
    for k, track in enumerate(tracks):
        rows_k = {}
        classes, flicker = {}, {}
        for g, name in enumerate(candidates):
            merged = total[k][g].report(("A", "E", name))
            for m in (("A", "E", name) if g == 0 else (name,)):
                rows_k[m] = dict(merged[m], sharpness=float(sharp[k, GRID.index(m), 0] / sharp[k, GRID.index(m), 1]))
                for cls, v in merged["classes"].items():
                    classes.setdefault(cls, dict(share=v["pixels"] / (n * 128 * 256), l1={}, edge={}))
                    classes[cls]["l1"][m], classes[cls]["edge"][m] = float(v["l1"][m]), v["edge"][m]
                for cls, v in merged["static_by_class"].items():
                    flicker.setdefault(cls, {})[m] = v[m]
        checks = {}
        for m in GRID[1:]:
            six = release(dict(A=rows_k["A"], C=rows_k[m]))
            checks[m] = dict(six_vs_A=six, passed=int(sum(six.get("checks", {}).values())))
        better = {m: {key: bool(rows_k[m][key] > rows_k["R"][key]) if key in ("ssim", "scene_edges", "silhouette")
                      else bool(rows_k[m][key] < rows_k["R"][key]) for key in NAMES} for m in GRID[4:]}
        report[track] = dict(methods=rows_k, classes=classes, flicker_by_class=flicker, checks=checks, better_than_R=better)
    if dest is not None:
        for k, track in enumerate(tracks):
            def panels():
                for t, (gt, x, y, z, angle) in enumerate(clips[k]):
                    panel = quad([(gt, f"正解256　町{town}　{t / 10:.1f}秒　{angle:+d}°"), (x, title(shown[0])),
                                  (y, title(shown[1])), (z, title(shown[2]))])
                    if t == n // 2:
                        Image.fromarray(panel).save(dest / f"town{town}-{track}.png")
                    yield panel
            if write_video(dest / f"town{town}-{track}.mp4", panels()) != n:
                raise ValueError("incomplete movie")
    return report


def grid_town(town, which, modules, memory, device, dest, edges, video, heads=(), paste=False):
    data, split = (FRESH, "test") if which == "fresh" else (DATA, "val")
    tracks = ("fixed+0", "sweep")                    # the release gate's own pair
    teacher = (FRESH_SWEEP / f"town{town}-teacher.npz") if which == "fresh" else (TRUTH / f"town{town}.npz")
    rows = [r for r in load_manifest(data)["shards"] if r["split"] == split and r["town_seed"] == town]
    if not rows:
        raise ValueError(f"no drive of town {town}")
    path = dest / f"town{town}-outputs.npy"
    frames, ms = grid_generate(data, rows, modules, memory, device, path, tracks, edges, heads, paste)
    report = grid_score(data, rows, frames, town, tracks, teacher, dest if video else None)
    report["render_ms"] = ms
    del frames
    path.unlink()
    write_json(dest / f"town{town}.json", report)
    for track in tracks:
        r = report[track]
        print(f"town {town} {track}")
        for m in GRID:
            x = r["methods"][m]
            six = "" if m == "A" else f"  six {r['checks'][m]['passed']}/6"
            print(f"   {m:5s} L1 {x['all_l1']:.4f}  SSIM {x['ssim']:.4f}  contour {x['scene_edges'] * 100:5.2f}%  car contour {x['silhouette'] * 100:6.2f}%"
                  f"  flicker {x['static_flicker']:.4f}  vacated {x['vacated_l1']:.4f}  sharpness {x['sharpness']:.2f}{six}")
    print("  render ms (p50): " + "  ".join(f"{k} {v['p50']:.0f}" for k, v in ms.items()), flush=True)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--grid", choices=("val", "fresh"), help="the 256x128 protocol instead of the native 384x192 truth")
    p.add_argument("--towns", type=int, nargs="+", default=[41, 40])
    p.add_argument("--ticks", type=int, default=320, help="native: only the first ticks of each drive")
    p.add_argument("--out", default=None)
    p.add_argument("--no-edges", action="store_true", help="without the vehicle-edge depth (v1.1.0)")
    p.add_argument("--no-video", action="store_true")
    p.add_argument("--safe-px", type=float, default=1.0)
    p.add_argument("--head", action="append", default=[], metavar="NAME=PATH", help="one more 384 head (fit_reality_pixel_memory_384.py)")
    p.add_argument("--paste", action="store_true", help="also R+M and RM+M (the memory drawn at 384x192 on top)")
    p.add_argument("--show", nargs=3, default=None, help="the three pictures beside the truth")
    p.add_argument("--memory-class", default="PixelMemory", help="e.g. PixelMemoryCompiled (the same picture, fast)")
    p.add_argument("--once", action="store_true", help="the reference picture of a view is drawn once a tick")
    a = p.parse_args()
    OPTIONS.update(kind=getattr(pixel_memory, a.memory_class), once=a.once)
    heads = [(x.split("=", 1)[0], ROOT / x.split("=", 1)[1]) for x in a.head]
    more = [name for name, _ in heads] + (["R+M", "RM+M"] if a.paste else [])
    NATIVE.extend(more)
    GRID.extend(more)
    SHOWN[:] = a.show or ["R", "RM", more[0] if more else "M"]
    if any(k not in GRID for k in SHOWN):
        raise ValueError("--show names a picture that is not drawn")
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    dest = ROOT / (a.out or f"runs/reality/pixel_memory/{'grid_' + a.grid if a.grid else 'native384'}")
    dest.mkdir(parents=True, exist_ok=True)
    modules = frozen("cuda")
    memory = dict(step=1.0, keys=40, policy="sticky", closer=1.5, plane=True, despeckle=True, safe_px=a.safe_px)
    result = dict(memory=memory, base=BASE, release="keireality-384-v1.1.0" if a.no_edges else "keireality-384-v1.2.0-alpha.1",
                  heads={name: dict(path=str(path.relative_to(ROOT)), sha256=file_hash(path)) for name, path in heads}, towns={})
    for town in a.towns:
        if a.grid:
            result["towns"][town] = grid_town(town, a.grid, modules, memory, "cuda", dest, not a.no_edges, not a.no_video, heads, a.paste)
        else:
            result["towns"][town] = native_town(town, modules, memory, "cuda", dest, a.ticks, not a.no_edges, not a.no_video, heads, a.paste)
        write_json(dest / "metrics.json", result)


if __name__ == "__main__":
    main()
