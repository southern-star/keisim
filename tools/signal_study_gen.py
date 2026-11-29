"""Signal-size / camera-resolution study, part 1: frames of the signal heads ahead, with the light they show.

For random signalised approaches of procedural towns, the ego stands on an approach lane (small lateral and yaw
offsets) at a camera-to-head distance drawn uniformly from --dist, at a time drawn so that the head shows each class
equally often: 0 red, 1 yellow, 2 green, 3 red + right arrow lit (heads with an arrow only). No traffic, random
weather. Every pose is drawn by the narrow camera of the wide_narrow rig (50 deg, pitch 2 deg) three times:
* n320s: 320x160, KeiSim's large heads (meshes.SIGNAL_GEOMS["large"], the heads up to mc15)
* n320r: 320x160, real-size heads (SIGNAL_GEOMS["real"])
* n640r: 640x320, real-size heads (its upper-centre 320x160 crop is a 25 deg tele camera at the same pixel density)
Shards: OUT/<split>_<style>_<town>_<worker>.npz (uint8 BGR images + labels).

  python tools/signal_study_gen.py --out DIR --split train --style arrows --towns 0 1 2 --n 2000 --workers 8
"""
from __future__ import annotations

import argparse
import math
import os
import zlib
from dataclasses import replace
from multiprocessing import Pool

import numpy as np

from keisim.config import CAMERA_RIGS, town_config
from keisim.render.camera import CameraRenderer, SceneState, make_weather
from keisim.render.maptex import MapTexture
from keisim.render.meshes import StaticScene
from keisim.roadnet import Town

NARROW = CAMERA_RIGS["wide_narrow"][1]
WEATHERS = ("noon", "cloudy", "sunset", "fog")


def empty_scene(lamps, arrows):
    z2, z1 = np.zeros((0, 2)), np.zeros(0)
    return SceneState(z2, z1, np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0, int), np.zeros(0, bool), z2, z1, z1,
                      np.zeros((0, 3, 3)), z1, lamps, arrow_state=arrows)


def head_class(J, phase, t, has_arrow):
    st = J.signal_state(phase, t)
    if st == 0 and has_arrow and J.arrow_on(phase, t):
        return 3
    return int(st)


def project(ren, pose, P):
    C, R = ren.camera_pose(*pose)
    pc = (np.asarray(P, float) - C) @ R.T
    if pc[2] <= 0.1:
        return math.nan, math.nan
    return ren.f * pc[0] / pc[2] + ren.W / 2.0, ren.f * pc[1] / pc[2] + ren.H / 2.0


def work(job):
    out, split, style, town_seed, wid, n, dist, seed = job
    path = os.path.join(out, f"{split}_{style}_{town_seed}_{wid}.npz")
    if os.path.exists(path):
        return path
    rng = np.random.default_rng(seed)
    town = Town(town_seed, town_config(style))
    tex = MapTexture(town)
    st_large, st_real = StaticScene(town, "large"), StaticScene(town, "real")
    cams = {"n320s": CameraRenderer(town, tex, st_large, replace(NARROW)),
            "n320r": CameraRenderer(town, tex, st_real, replace(NARROW)),
            "n640r": CameraRenderer(town, tex, st_real, replace(NARROW, width=640, height=320))}
    heads = town.signal_heads
    J = town.junctions
    hj = [h["junction"] for h in heads]
    hp = [h["phase"] for h in heads]
    ha = [bool(h.get("arrow")) for h in heads]
    imgs = {k: [] for k in cams}
    lab = {k: [] for k in ("cls", "dist", "head", "arrow_head", "weather", "u320", "v320", "lane_off", "t")}
    tries = 0
    while len(lab["cls"]) < n and tries < 50 * n:
        tries += 1
        arrow_ids = [i for i, a in enumerate(ha) if a]
        # heads with a right arrow are few (bigjunction's main roads): 40 % of the draws when the town has any
        hi = int(rng.choice(arrow_ids)) if arrow_ids and rng.random() < 0.4 else int(rng.integers(len(heads)))
        sh = heads[hi]
        arm_lanes = None
        for arm in J[sh["junction"]].arms:
            if arm["in"] == sh["lane"]:
                arm_lanes = arm["ins"]
        lane = town.lanes[int(rng.choice(arm_lanes))] if arm_lanes else town.lanes[sh["lane"]]
        if lane.stop_s is None:
            continue
        D = rng.uniform(*dist)
        hx, hy = sh["head"]
        # the camera is NARROW.x ahead of the vehicle centre; solve for s on the lane with camera-head distance D
        s_lo, s_hi = 0.0, float(lane.stop_s) - 0.5
        if s_hi <= 1.0:
            continue
        ss = np.linspace(s_lo, s_hi, 200)
        pts = lane.poly.interp(ss)
        hdg = lane.poly.heading(ss)
        cam = pts + NARROW.x * np.stack([np.cos(hdg), np.sin(hdg)], 1)
        dd = np.hypot(cam[:, 0] - hx, cam[:, 1] - hy)
        k = int(np.argmin(np.abs(dd - D)))
        if abs(dd[k] - D) > 1.5:
            continue
        off = rng.uniform(-0.4, 0.4)
        yaw = float(hdg[k]) + math.radians(rng.uniform(-3, 3))
        x = pts[k, 0] - math.sin(hdg[k]) * off
        y = pts[k, 1] + math.cos(hdg[k]) * off
        pose = (float(x), float(y), yaw)
        target = int(rng.integers(4 if ha[hi] else 3))
        t = None
        for _ in range(2000):
            tt = float(rng.uniform(0, 20000))
            if head_class(J[sh["junction"]], sh["phase"], tt, ha[hi]) == target:
                t = tt
                break
        if t is None:
            continue
        lamps = np.array([J[j].signal_state(p, t) for j, p in zip(hj, hp)], int)
        arrows = np.array([a and J[j].arrow_on(p, t) for j, p, a in zip(hj, hp, ha)], bool) if any(ha) else None
        scene = empty_scene(lamps, arrows)
        wname = str(rng.choice(WEATHERS, p=[0.35, 0.3, 0.2, 0.15]))
        weather = make_weather(wname, rng)
        weather.exposure = float(rng.uniform(0.85, 1.12))
        weather.light = weather.light * rng.uniform(0.95, 1.05, 3)
        for kname, ren in cams.items():
            rgb, _ = ren.render(pose, scene, weather, want_rgb=True, want_seg=False)
            imgs[kname].append(rgb)
        u, v = project(cams["n320s"], pose, (hx, hy, sh["z"]))
        for kk, vv in (("cls", target), ("dist", float(dd[k])), ("head", hi), ("arrow_head", ha[hi]),
                       ("weather", WEATHERS.index(wname)), ("u320", u), ("v320", v), ("lane_off", off), ("t", t)):
            lab[kk].append(vv)
    arr = {k: np.stack(v) for k, v in imgs.items()}
    arr.update({k: np.asarray(v) for k, v in lab.items()})
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, **arr)
    os.replace(tmp, path)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--style", default="arrows")
    ap.add_argument("--towns", type=int, nargs="+", default=[0])
    ap.add_argument("--n", type=int, default=1000, help="frames per town and worker")
    ap.add_argument("--per_town", type=int, default=1, help="workers (shards) per town")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--dist", type=float, nargs=2, default=(10.0, 100.0))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    jobs = [(args.out, args.split, args.style, t, w, args.n, tuple(args.dist), zlib.crc32(f"{args.split}/{args.style}/{t}/{w}".encode()))
            for t in args.towns for w in range(args.per_town)]
    with Pool(args.workers) as pool:
        for p in pool.imap_unordered(work, jobs):
            print(p, flush=True)


if __name__ == "__main__":
    main()
