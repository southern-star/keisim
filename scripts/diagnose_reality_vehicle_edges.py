#!/usr/bin/env python3
"""Isolate the influence of vehicle-boundary depth in the released native 384 renderer."""
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
import torch

from collect_reality_resolution import ANGLES, OUT as ORIGINAL, ROOT, TRACKS, camera, open_fields, sweep
from keireality.dataset import file_hash, load_manifest, write_json, writer_lock
from keireality.geometry import relative_pose, view_pose
from keireality.video import title_font
from keisim.config import SEM
from keisim.render import rays
from prepare_reality_projection import checked_fields
from reality_closed_loop import Runtime
from score_reality_resolution import Scores, bytes_rgb


CONFIG = ROOT / "configs/reality/p2_vehicle_edges.json"
CFG = json.loads(CONFIG.read_text())
OUT = ROOT / "runs/reality/vehicle_edges384"
DATA = ROOT / "data/reality/p2"
BASE = "repair384"
EDGE_KEYS = ("vehicle_contrast", "vehicle_gradient_mae", "white_line_contrast", "white_line_gradient_mae")


def vehicle_band(labels):
    radius = CFG["oracle_source_band_radius_px"]
    kernel = np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)
    boundary = [cv2.morphologyEx((cam == SEM["vehicle"]).astype(np.uint8), cv2.MORPH_GRADIENT,
                                 kernel, borderType=cv2.BORDER_REPLICATE) for cam in labels]
    return np.stack(boundary)[:, ::2, ::2].astype(bool)


def source_labels(town, raw):
    if town not in CFG["fit_towns"] + CFG["selection_towns"]:
        raise ValueError("Oracle inputs are restricted to the training drives")
    rows = [r for r in load_manifest(DATA)["shards"] if r["split"] == "train" and r["town_seed"] == town]
    labels, n = [], 0
    for row in rows:
        saved = checked_fields(DATA, row, ("step", "ego_pose_world", "depth_in", "seg_in"))
        stop = n + row["count"]
        if (not np.array_equal(saved["step"], np.arange(rows[0]["first"] + n, rows[0]["first"] + stop))
                or not np.array_equal(raw["pose"][n:stop], saved["ego_pose_world"])
                or not np.array_equal(raw["source_depth"][n:stop], saved["depth_in"])):
            raise ValueError(f"Source geometry does not match the saved native capture of town {town}")
        labels.append(saved["seg_in"])
        n = stop
    if n != len(raw["pose"]):
        raise ValueError("Incomplete training labels")
    return np.concatenate(labels)


def live_features(runtime, raw, t):
    _, speed, cmd, tx, ty = raw["nav"][t]
    _, plan = runtime.agent.act(list(raw["cameras"][t]), int(cmd), (tx, ty), speed, runtime.dt, with_reality=True)
    shared = plan["reality"]
    features = {key: shared[key].half() for key in ("mem", "c2", "c3")}
    features.update(stem=shared["stem"], source_logits=shared["source_logits"])
    features["estimated_depth"] = runtime.depth.depth_metres(
        runtime.depth.forward_depth(shared["rgb_in"])).reshape(1, 2, 80, 160)
    return features


def raw_sums(score, keys):
    return {k: (score.sums[k].copy(), score.denom[k], score.counts[k]) for k in keys}


def merge(score, values):
    for key, (sums, denom, count) in values.items():
        score.add(key, np.asarray(sums), denom, count)


def snapshot(path, truth, images, seg, seen, title, names):
    mask = ((seg == SEM["vehicle"]) & seen).astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n < 2:
        return
    x, y, w, h, _ = stats[1 + stats[1:, -1].argmax()]
    width, height = max(64, int(w) + 12), max(36, int(h) + 12)
    width, height = min(width, seg.shape[1]), min(height, seg.shape[0])
    x = int(np.clip(x + w // 2 - width // 2, 0, seg.shape[1] - width))
    y = int(np.clip(y + h // 2 - height // 2, 0, seg.shape[0] - height))
    scale = min(4, max(1, 480 // width))
    panels = [("同じ姿勢の正解", truth), *zip(names, images, strict=True)]
    board = Image.new("RGB", (len(panels) * width * scale, 54 + height * scale), (25, 27, 30))
    draw = ImageDraw.Draw(board)
    draw.text((6, 2), title, font=title_font())
    for i, (name, image) in enumerate(panels):
        left = i * width * scale
        draw.text((left + 6, 28), name, font=title_font())
        patch = Image.fromarray(image[y:y + height, x:x + width])
        board.paste(patch.resize((width * scale, height * scale), Image.Resampling.NEAREST), (left, 54))
    board.save(path)


def check_reference(runtime, ref, original, t, slot, rendered):
    def tensor(data):
        return torch.from_numpy(data[t, slot].copy()).permute(2, 0, 1)[None].cuda().float()
    with torch.autocast("cuda", dtype=torch.float16):
        cached = runtime.repair(tensor(ref["release"]), tensor(original["inputs"]),
                                tensor(ref["context"]), runtime.repair_strength)
    diff = np.abs(rendered.astype(np.int16) - bytes_rgb(cached)[0].astype(np.int16))
    if diff.mean() > .15:
        raise ValueError(f"Release replay differs from its published native cache by {diff.mean()} RGB levels")
    return float(diff.mean())


@torch.inference_mode()
def replay(runtime, town, dest, candidates=None):
    """Candidates receive live features only. The training oracle is a separate diagnostic branch."""
    capture = ORIGINAL / "capture" / f"town{town}"
    cachedir = ORIGINAL / "features" / f"town{town}"
    raw, scoring = open_fields(capture), open_fields(cachedir)
    archived = open_fields(ROOT / "runs/reality/disocclusion384/cache" / f"town{town}")
    capture_sha = file_hash(capture / "capture.json")
    meta = json.loads((capture / "capture.json").read_text())
    if json.loads((cachedir / "features.json").read_text())["spec"]["capture"] != capture_sha:
        raise ValueError("Mismatched native evaluation geometry")
    if any(file_hash(capture / name) != sha for name, sha in meta["files"].items()):
        raise ValueError("Native drive checksum mismatch")
    n = meta["spec"]["count"]
    if n != len(raw["nav"]) or not np.allclose(np.diff(raw["nav"][:, 0]), .1, rtol=0, atol=1e-7):
        raise ValueError("Incomplete or discontinuous capture")
    labels = source_labels(town, raw) if candidates is None else None
    names = [BASE, *(["oracle"] if labels is not None else candidates)]
    displays = [runtime.display(BASE) for _ in names]
    totals = [Scores(names) for _ in TRACKS]
    by_angle = {a: Scores(names) for a in ANGLES}
    views = {a: torch.tensor(view_pose(camera(a)), device="cuda")[None] for a in ANGLES}
    runtime.agent.reset()
    band_count, ref_error, examples = 0, 0., {}
    for t in range(n):
        features = live_features(runtime, raw, t)
        z = features["estimated_depth"]
        if labels is not None:
            band = vehicle_band(labels[t])
            measured = rays.decode_depth(raw["source_depth"][t, :, ::2, ::2]).astype(np.float32)
            depth = torch.where(torch.from_numpy(band).cuda()[None], torch.from_numpy(measured).cuda()[None], z)
            band_count += int(band.sum())
            variants = [z, depth]
        else:
            variants = [z, *(candidate(features) for candidate in candidates.values())]
        delta = relative_pose(raw["pose"][t-1] if t else None, raw["pose"][t])
        for display, depth in zip(displays, variants, strict=True):
            display.observe(dict(features, estimated_depth=depth), town, raw["nav"][t, 0], delta)
        for slot, angle in enumerate((0, sweep(t))):
            outputs = torch.cat([display.render(views[angle], slot) for display in displays])
            if not torch.isfinite(outputs).all():
                raise ValueError("Nonfinite native prediction")
            images = bytes_rgb(outputs)
            if t in (0, n//2, n-1):
                ref_error = max(ref_error, check_reference(runtime, archived, scoring, t, slot, images[0]))
            gt, seg = raw["rgb"][t, slot], raw["labels"][t, slot]
            seen, warp = scoring["visible"][t, slot], scoring["warp"][t, slot]
            score = totals[slot]
            before = raw_sums(score, EDGE_KEYS)
            score.frame(images, gt, seg, seen, warp)
            if slot == 1:
                for key, (old_sum, old_den, old_count) in before.items():
                    by_angle[angle].add(key, score.sums[key] - old_sum, score.denom[key] - old_den,
                                        score.counts[key] - old_count)
                count = score.counts["vehicle_contrast"] - before["vehicle_contrast"][2]
                if abs(angle) == 36 and count > examples.get(angle, {}).get("edges", 0):
                    examples[angle] = dict(tick=t, edges=count)
                    title = f"町{town}　開始から{t / 10:.1f}秒　視点{angle:+d}°"
                    captions = ["現行 v1.1", *["車の縁だけ正解深度" if m == "oracle" else m for m in names[1:]]]
                    snapshot(dest / f"town{town}-{angle:+d}.png", gt, images, seg, seen, title, captions)
    pooled = {track: {k: [s.tolist(), d, count] for k, (s, d, count) in raw_sums(score, score.sums).items()}
              for track, score in zip(TRACKS, totals, strict=True)}
    return dict(town=town, ticks=n, capture=capture_sha, methods=names, oracle_rays=band_count,
                total_input_rays=n*2*80*160, max_sampled_reference_mae_in_8bit=ref_error,
                tracks={k: s.results() for k, s in zip(TRACKS, totals, strict=True)}, sums=pooled,
                angles={a: score.results() for a, score in by_angle.items()}, examples=examples)


def pool(rows):
    result = {}
    for track in TRACKS:
        score = Scores(rows[0]["methods"])
        for row in rows:
            merge(score, row["sums"][track])
        result[track] = score.results()
    return result


def diagnose():
    dest = OUT / "diagnosis"
    with writer_lock(dest):
        contract = dict(protocol=file_hash(CONFIG), replay=file_hash(Path(__file__)),
                        release=file_hash(ROOT / "configs/reality/releases/keireality-384-v1.1.0.json"))
        runtime = Runtime(background_repair=True)
        rows = []
        try:
            for town in CFG["fit_towns"] + CFG["selection_towns"]:
                path = dest / f"town{town}.json"
                if path.exists():
                    row = json.loads(path.read_text())
                    if row["contract"] != contract:
                        raise ValueError("Existing oracle result has a different experiment contract")
                else:
                    row = replay(runtime, town, dest)
                    row["contract"] = contract
                    write_json(path, row)
                rows.append(row)
                scores = row["tracks"]["sweep"]["methods"]
                print(town, [(k, round(v["vehicle_contrast"], 5), round(v["vehicle_gradient_mae"], 5))
                             for k, v in scores.items()], flush=True)
        finally:
            runtime.env.close()
        totals = pool(rows)
        b, o = (totals["sweep"]["methods"][m] for m in (BASE, "oracle"))
        beneficial = o["vehicle_contrast"] > b["vehicle_contrast"] and o["vehicle_gradient_mae"] < b["vehicle_gradient_mae"]
        write_json(dest / "summary.json", dict(contract=contract, towns=[r["town"] for r in rows],
                   ticks=sum(r["ticks"] for r in rows), tracks=totals, beneficial=beneficial))
        print("oracle", beneficial, totals["sweep"], flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    diagnose()
