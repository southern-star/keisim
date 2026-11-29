#!/usr/bin/env python3
"""Validate a frozen, camera-only depth candidate and conditionally collect the four unused drives."""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from collect_reality_resolution import ANGLES, TRACKS, camera, open_fields, sweep
from diagnose_reality_blur import inputs
from diagnose_reality_vehicle_edges import BASE, CFG, CONFIG, DATA, ORIGINAL, OUT, ROOT, live_features, replay
from eval_reality_depth_refiner import gate
from eval_reality_release_gate import OUT as ARCHIVE, PRIOR, load_release, verify_controls
from eval_reality_scene_detail import SceneScores
from fit_reality_vehicle_edges import FIT, MODEL
from keireality.background_history import BackgroundHistoryDisplay
from keireality.dataset import file_hash, load_manifest, write_json, writer_lock
from keireality.disocclusion import DisocclusionDrive
from keireality.drive_metrics import summarize
from keireality.geometry import orbit_camera, view_pose, visibility_now
from keireality.refined_display import RefinedDrive
from keireality.resolution import ResolutionDrive
from keireality.snapshot import state_digest
from keireality.temporal_metrics import correspondence
from keireality.vehicle_edges import VehicleEdgeDrive
from keireality.video import quad, write_video
from keisim.config import EnvConfig, set_camera_rig
from keisim.env import KeiEnv
from keisim.render import rays
from prepare_reality_projection import checked_fields
from reality_closed_loop import Drive, Runtime, TOWNS, load_background_repair
from run_reality_blur_fresh import moving_teacher
from score_reality_resolution import Scores, bytes_rgb
from select_reality_vehicle_edge_agreement import SELECTED, selected_model


METHOD = "edge384"
GUARD = .01
FRESH = ROOT / "data/reality/vehicle_edges384_fresh"


def read(path):
    return json.loads(path.read_text())


def selection():
    row = read(SELECTED)
    if (row["checkpoint"] != file_hash(FIT / "depth.pt") or row["model"] != file_hash(MODEL)
            or row["protocol"] != file_hash(CONFIG) or set(map(int, row["development"])) != set(CFG["selection_towns"])):
        raise ValueError("Selected vehicle depth no longer matches the development result")
    for town, digest in row["development"].items():
        if digest != file_hash(OUT / "development" / f"town{town}.json"):
            raise ValueError("Different development replay")
    if row["original_selection"] != file_hash(FIT / "selection.json"):
        raise ValueError("Different first-stage selection")
    for town, digest in row["agreement_development"].items():
        if digest != file_hash(OUT / "agreement-development" / f"town{town}.json"):
            raise ValueError("Different cross-camera development replay")
    return row


def preserved(row, *, temporal):
    old, new = (row["methods"][n] for n in (BASE, METHOD))
    checks = {}
    for key in ("vehicle_contrast", "white_line_contrast"):
        checks[key] = (old[key] is not None and new[key] is not None
                       and new[key] >= old[key] - GUARD * abs(old[key]) - 1e-5)
    if temporal:
        checks["static_flicker"] = new["static_flicker"] <= old["static_flicker"] * (1 + GUARD)
    return checks


def native_town(runtime, model, town, dest, confidence):
    recordings = []

    def record_display(mode):
        branch = runtime.display(mode)
        frames = []
        recordings.append(frames)

        def render(view, slot=0):
            rgb = branch.render(view, slot)
            if slot == 1:
                frames.append(bytes_rgb(rgb)[0])
            return rgb

        return SimpleNamespace(observe=branch.observe, render=render)

    recorder = SimpleNamespace(display=record_display, agent=runtime.agent, dt=runtime.dt, depth=runtime.depth,
                               repair=runtime.repair, repair_strength=runtime.repair_strength)
    row = replay(recorder, town, dest, {METHOD: lambda f: model.metres(f, confidence)})
    raw = open_fields(ORIGINAL / "capture" / f"town{town}")
    movie = dest / f"town{town}-native-sweep.mp4"

    def panels():
        for t, (old, new) in enumerate(zip(*recordings, strict=True)):
            yield quad(((raw["rgb"][t, 1], f"正解384　町{town}　{t/10:.1f}秒　{sweep(t):+d}°"),
                        (raw["cameras"][t, 0, :, :, ::-1], "同時刻の広角カメラ"),
                        (old, "現行384 v1.1"), (new, "車の境界深度384")))

    if write_video(movie, panels()) != row["ticks"]:
        raise ValueError("Incomplete native comparison video")
    guards = {track: preserved(row["tracks"][track], temporal=True) for track in TRACKS}
    for angle in (-36, 36):
        guards[str(angle)] = preserved(row["angles"][angle], temporal=False)
    row.update(selected=file_hash(SELECTED), movie_sha256=file_hash(movie), guards=guards,
               passed=all(g["vehicle_contrast"] and g["white_line_contrast"] for g in guards.values()))
    write_json(dest / f"town{town}-native.json", row)
    return row


@torch.inference_mode()
def historical_town(data, rows, teacher, models, model, confidence, dest, archived=None):
    pilot, depth, renderer, detail, refiner, head, variant, strength = models
    repair = load_background_repair()

    def display():
        native = ResolutionDrive(RefinedDrive(renderer, detail, refiner, variant), head, strength)
        return DisocclusionDrive(native, *repair)

    old = BackgroundHistoryDisplay(renderer, detail)
    baseline, candidate = display(), VehicleEdgeDrive(display(), model, confidence)
    town = rows[0]["town_seed"]
    with np.load(teacher) as datafile:
        moving = {k: datafile[k] for k in ("angle", "rgb", "seg", "seen", "depth")}
    cams = {a: orbit_camera(a) for a in ANGLES}
    views = {a: torch.tensor(view_pose(c), device="cuda")[None] for a, c in cams.items()}
    directions = {a: rays.camera_rays(c) for a, c in cams.items()}
    metrics = [SceneScores(), SceneScores()]
    comparison = [Scores(("D", BASE, METHOD)) for _ in TRACKS]
    errors, previous = [None, None], [None, None]
    frames, t = [], 0
    for shard in rows:
        raw = checked_fields(data, shard, ("step", "t_sim", "rgb_in", "delta_pose", "rgb_target", "seg_target",
                                          "depth_target", "visibility_now", "ego_pose_world"))
        for j, tm in enumerate(raw["t_sim"]):
            if raw["step"][j] != rows[0]["first"] + t or moving["angle"][t] != sweep(t):
                raise ValueError("Teacher sequence does not match the camera replay")
            _, features = inputs(pilot, depth, raw["rgb_in"][j], "cuda", t == 0)
            for branch in (old, baseline, candidate):
                branch.observe(features, shard["episode_id"], tm, raw["delta_pose"][j])
            for slot, angle in enumerate((0, sweep(t))):
                view = views[angle]
                a, _, d = old.render(view, slot, comparisons=True)
                both = torch.cat((baseline.render(view, slot), candidate.render(view, slot)))
                if not both.isfinite().all():
                    raise ValueError("Invalid release or candidate frame")
                low = F.interpolate(both.float(), size=a.shape[-2:], mode="bicubic",
                                    align_corners=False, antialias=True).clamp(0, 1)
                images = torch.cat((a, d, low[1:])).permute(0,2,3,1).cpu().numpy()
                if slot == 0:
                    gt, seg, z, seen = (raw[k][j, 0] for k in ("rgb_target", "seg_target", "depth_target", "visibility_now"))
                else:
                    gt, seg, z, seen = (moving[k][t] for k in ("rgb", "seg", "depth", "seen"))
                    base_image, new_image = bytes_rgb(both)
                    frames.append(quad(((gt, f"正解256　町{town}　{t/10:.1f}秒　{angle:+d}°"),
                                        (raw["rgb_in"][j, 0], "同時刻の広角カメラ"),
                                        (base_image, "現行384 v1.1"), (new_image, "車の境界深度384"))))
                now = (seg, z, raw["ego_pose_world"][j])
                warp = None
                mapping = np.full(seg.shape, -1, np.int32)
                if previous[slot] is not None:
                    last, last_cam = previous[slot]
                    warp = correspondence(cams[angle], directions[angle], now, last, last_cam)
                    idx, prev = warp[0]
                    mapping.ravel()[idx] = prev
                previous[slot] = now, cams[angle]
                errors[slot] = metrics[slot].add(images, gt.astype(np.float32)/255., seg, seen == 1,
                                                  .10, warp, errors[slot])
                comparison[slot].frame(bytes_rgb(torch.cat((d, low))), gt, seg, seen == 1, mapping)
            t += 1
    if t != len(moving["angle"]) or write_video(dest / f"town{town}-sweep.mp4", frames) != t:
        raise ValueError("Incomplete historical replay")
    tracks = {track: score.report(("A", "D", METHOD)) for track, score in zip(TRACKS, metrics, strict=True)}
    if archived is not None:
        if archived["teacher_sha256"] != file_hash(teacher):
            raise ValueError("The historical sweep teacher has changed")
        verify_controls(tracks, archived)
    original = gate(tracks, METHOD)
    pairs = {track: score.results() for track, score in zip(TRACKS, comparison, strict=True)}
    white = {k: r["methods"][METHOD]["white_line_contrast"] >= r["methods"]["D"]["white_line_contrast"]-1e-5
             for k, r in pairs.items() if r["methods"][METHOD]["white_line_contrast"] is not None
             and r["methods"]["D"]["white_line_contrast"] is not None}
    guards = {k: preserved(v, temporal=True) for k, v in pairs.items()}
    passed = original["status"] == "PASS" and len(white) == 2 and all(white.values())
    result = dict(town=town, ticks=t, tracks=tracks, paired=pairs, original_gate=original, white_vs_D=white,
                  guards=guards, teacher=file_hash(teacher), selection=file_hash(SELECTED),
                  passed=passed and all(all(g.values()) for g in guards.values()))
    write_json(dest / f"town{town}-six.json", result)
    return result


class SelectedRuntime(Runtime):
    def __init__(self, model, confidence):
        super().__init__(background_repair=True)
        self.edge_model, self.confidence = model, confidence

    def display(self, mode):
        if mode == METHOD:
            return VehicleEdgeDrive(super().display(BASE), self.edge_model, self.confidence)
        return super().display(mode)


def time_drive(runtime, town, seed, dest):
    drive = Drive(runtime, town, METHOD, capture_trace=True, episode_seed=seed)
    drive.run(320, view_track=sweep)
    report = summarize(drive, 16)
    frame, rgb = drive.latest
    if (not drive.rendered or rgb is None or rgb.shape != (192, 384, 3) or not np.ptp(rgb)
            or [s["angle"] for s in drive.steps] != [sweep(t) for t in range(len(drive.steps))]):
        raise ValueError("Missing or mismatched live output")
    report.update(last_rgb_tick=frame.tick, selected=file_hash(SELECTED),
                  passed=(report["ticks"] == 320 and report["wall_control_hz"] >= 9.9
                          and report["control_work_ms"]["p95"] <= 100))
    write_json(dest / f"town{town}-timing.json", dict(summary=report, control=drive.steps, rendered=drive.rendered))
    return report


def validation():
    chosen = selection()
    confidence, model = chosen["confidence"], selected_model(chosen)
    manifest = load_manifest(DATA)
    dest = OUT / "validation"
    with writer_lock(dest):
        historical_models = load_release()
        runtime = SelectedRuntime(model, confidence)
        results = {}
        try:
            for town in CFG["validation_towns"]:
                native_file = dest / f"town{town}-native.json"
                native = read(native_file) if native_file.is_file() else {}
                if (native.get("selected") != file_hash(SELECTED)
                        or native.get("capture") != file_hash(ORIGINAL / "capture" / f"town{town}" / "capture.json")):
                    native = native_town(runtime, model, town, dest, confidence)
                rows = [s for s in manifest["shards"] if s["split"] == "val" and s["town_seed"] == town]
                teacher = PRIOR/f"val/sweep_truth/town{town}.npz"
                six_file = dest / f"town{town}-six.json"
                legacy = read(six_file) if six_file.is_file() else {}
                if legacy.get("selection") != file_hash(SELECTED) or legacy.get("teacher") != file_hash(teacher):
                    legacy = historical_town(DATA, rows, teacher, historical_models, model, confidence, dest,
                                             read(ARCHIVE / "val" / f"town{town}.json"))
                print("quality", town, native["guards"], legacy["original_gate"], flush=True)
            # Benchmark after offline work, with only the normal driving renderer active.
            del historical_models
            torch.cuda.empty_cache()
            for town in CFG["validation_towns"]:
                timing_file = dest / f"town{town}-timing.json"
                previous = read(timing_file) if timing_file.is_file() else {}
                timing = previous.get("summary", {})
                if (timing.get("selected") != file_hash(SELECTED) or timing.get("ticks") != 320
                        or len(previous.get("control", [])) != 320):
                    timing = time_drive(runtime, town, TOWNS[town], dest)
                native, legacy = (read(dest / f"town{town}-{kind}.json") for kind in ("native", "six"))
                results[town] = dict(native=native["passed"], historical=legacy["original_gate"]["six_vs_A"]["status"] == "PASS",
                                     additional_release_checks=legacy["passed"], timing=timing["passed"],
                                     ticks=timing["ticks"], control_hz=timing["wall_control_hz"],
                                     p95_ms=timing["control_work_ms"]["p95"])
                print("closed loop", town, results[town], flush=True)
        finally:
            runtime.env.close()
        write_json(dest / "summary.json", dict(towns=results, selected=file_hash(SELECTED),
                   passed=all(v["native"] and v["historical"] and v["timing"] for v in results.values())))


@torch.inference_mode()
def fresh_native(env, ep, rows, runtime, dest):
    """Capture independent native targets at the stored states and grade both causal displays."""
    town = ep["town_seed"]
    env.reset(town, ep["episode_seed"], render=False)
    for _ in range(ep["start_step"]):
        env.step(env.expert_action())
    runtime.agent.reset()
    displays = (runtime.display(BASE), runtime.display(METHOD))
    scores = [Scores((BASE, METHOD)) for _ in TRACKS]
    endpoints = {a: Scores((BASE, METHOD)) for a in (-36, 36)}
    views = {a: torch.tensor(view_pose(camera(a)), device="cuda")[None] for a in ANGLES}
    dirs = {a: rays.camera_rays(camera(a)) for a in ANGLES}
    fields = {k: [] for k in ("angle", "rgb", "seg", "depth")}
    previous = [None, None]
    for shard in rows:
        raw = checked_fields(FRESH, shard, ("rgb_in", "depth_in", "state_sha256", "delta_pose", "ego_pose_world"))
        for j in range(shard["count"]):
            t = len(fields["angle"])
            angle, world = sweep(t), env.world
            pose, scene = tuple(world.ego.pose), world.scene_state(include_ego=False)
            if state_digest(pose, world.t, scene) != bytes(raw["state_sha256"][j]).decode():
                raise ValueError("Native target differs from the recorded state")
            which = [2 + ANGLES.index(0)] + ([2 + ANGLES.index(angle)] if angle else [])
            rendered, depths = env.keiview().render_rig_depth(pose, scene, world.t, which=which)
            nav = (env.elapsed, world.ego.v, env.command(), *env.target_point())
            pair = raw["rgb_in"][j, :, :, :, ::-1]
            features = live_features(runtime, dict(nav=[nav], cameras=[pair]), 0)
            for display in displays:
                display.observe(features, town, env.elapsed, raw["delta_pose"][j])
            fields["angle"].append(angle)
            fields["rgb"].append(np.stack([rendered[i][0][:, :, ::-1] for i in (0, -1)]))
            fields["seg"].append(np.stack([rendered[i][1] for i in (0, -1)]))
            fields["depth"].append(np.stack([depths[i] for i in (0, -1)]))
            for slot, a in enumerate((0, angle)):
                cam = camera(a)
                gt, seg, z = (fields[k][-1][slot] for k in ("rgb", "seg", "depth"))
                seen = visibility_now(cam, z, env.cfg.cameras[:2], raw["depth_in"][j]) == 1
                images = bytes_rgb(torch.cat([d.render(views[a], slot) for d in displays]))
                now = (seg, z, pose)
                warp = np.full(seg.shape, -1, np.int32)
                if previous[slot] is not None:
                    old, old_cam = previous[slot]
                    (idx, prev), _ = correspondence(cam, dirs[a], now, old, old_cam)
                    warp.ravel()[idx] = prev
                previous[slot] = now, cam
                scores[slot].frame(images, gt, seg, seen, warp)
                if slot == 1 and a in endpoints:
                    endpoints[a].old_error = None
                    endpoints[a].frame(images, gt, seg, seen, warp)
            if t + 1 < ep["frames"]:
                env.step(env.expert_action())
    if len(fields["angle"]) != ep["frames"]:
        raise ValueError("Incomplete native teacher capture")
    teacher = dest / f"town{town}-native-teacher.npz"
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        stage = Path(tmp) / teacher.name
        np.savez_compressed(stage, **{k: np.stack(v) for k, v in fields.items()})
        stage.replace(teacher)
    tracks = {name: obj.results() for name, obj in zip(TRACKS, scores, strict=True)}
    angles = {str(a): obj.results() for a, obj in endpoints.items()}
    guards = {k: preserved(v, temporal=k in TRACKS) for k, v in {**tracks, **angles}.items()}
    row = dict(town=town, ticks=len(fields["angle"]), tracks=tracks, angles=angles, guards=guards,
               selected=file_hash(SELECTED), teacher=file_hash(teacher),
               passed=all(g["vehicle_contrast"] and g["white_line_contrast"] for g in guards.values()))
    write_json(dest / f"town{town}-native.json", row)
    return row


def fresh():
    validated = read(OUT / "validation/summary.json")
    if not validated["passed"] or validated["selected"] != file_hash(SELECTED):
        raise ValueError("Both towns must pass with these weights before opening the four new drives")
    episodes = [dict(split="test", town_seed=20408+i, episode_seed=32048+i, start_step=30*i, frames=320)
                for i in range(4)]
    used = {e["town_seed"] for plan in (ROOT/"data/reality").glob("*/plan.json") if plan.parent != FRESH
            for e in read(plan).get("episodes", [])}
    if any(e["town_seed"] in used for e in episodes):
        raise ValueError("Fresh town overlaps a recorded drive")
    dest = OUT / "fresh"
    with writer_lock(dest):
        plan = dest / "episodes.json"
        write_json(plan, episodes)
        subprocess.run([sys.executable, "-u", str(ROOT/"scripts/collect_reality.py"), "--gl", "hw", "--orbit",
                        "--audit", "--plan", str(plan), "--out", str(FRESH)], cwd=ROOT, check=True)
        manifest = load_manifest(FRESH)
        if read(FRESH/"plan.json")["episodes"] != episodes:
            raise ValueError("Recorded episodes differ from the four planned drives")
        cfg = set_camera_rig(EnvConfig(renderer="keiview", weather="noon", keiview_gl="hw"), "wide_narrow")
        cfg.extra_cameras = (*cfg.extra_cameras, *(orbit_camera(a) for a in ANGLES))
        env = KeiEnv(cfg)
        chosen = selection()
        confidence, model, models = chosen["confidence"], selected_model(chosen), load_release()
        results = {}
        try:
            for ep in episodes:
                town = ep["town_seed"]
                rows = [r for r in manifest["shards"] if r["town_seed"] == town and r["split"] == "test"]
                if sum(r["count"] for r in rows) != 320:
                    raise ValueError(f"Incomplete 32-second drive in town {town}")
                teacher = dest / f"town{town}-teacher.npz"
                moving_teacher(env, ANGLES, ep, rows, teacher, data=FRESH)
                row = historical_town(FRESH, rows, teacher, models, model, confidence, dest)
                results[town] = dict(quality=row["passed"], six=row["original_gate"]["six_vs_A"], ticks=row["ticks"])
                print("fresh", town, results[town], flush=True)
        finally:
            env.close()
        del models
        torch.cuda.empty_cache()
        runtime = SelectedRuntime(model, confidence)
        cfg.extra_cameras = (*cfg.extra_cameras[:1], *(camera(a) for a in ANGLES))
        native_env = KeiEnv(cfg)
        try:
            for ep in episodes:
                town = ep["town_seed"]
                rows = [r for r in manifest["shards"] if r["town_seed"] == town]
                native = fresh_native(native_env, ep, rows, runtime, dest)
                results[town]["native_outlines"] = native["passed"]
        finally:
            native_env.close()
        try:
            for ep in episodes:
                town = ep["town_seed"]
                timing = time_drive(runtime, town, ep["episode_seed"], dest)
                results[town].update(timing=timing["passed"], hz=timing["wall_control_hz"])
        finally:
            runtime.env.close()
        write_json(dest / "summary.json", dict(towns=results, selected=validated["selected"],
                   collection=manifest["contract_sha256"],
                   passed=all(r["quality"] and r["native_outlines"] and r["timing"] for r in results.values())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("validation", "fresh"), required=True)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    if parser.parse_args().stage == "validation":
        validation()
    else:
        fresh()
