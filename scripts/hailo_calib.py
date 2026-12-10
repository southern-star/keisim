"""Camera images for the Hailo-8L's 8-bit calibration and for comparing the quantized head with fp32
(docs/raspi_hailo_design.md H2, H3; docs/raspi.md "Hailo-8L").

The expert drives the given towns and episodes (classic towns as the test suite, its traffic, --weather random); every
--stride control steps the rig's images are drawn (only then: the expert needs none) and kept with what the tail
needs to run on them (command, target point, speed, stand_m as OnnxAgent keeps it) and what the set is made of (the
expert's light state, the weather, the speed). At most --per_episode frames an episode, --n in all.

  images     (N, K, H, W, 3) uint8 RGB, the rig's cameras in its order (wide_narrow: wide, narrow)
  command (N,), target_point (N,2), speed (N,), stand_m (N,)    as OnnxAgent.act would get them on that step
  tl_state (N,) the expert's (0 red, 1 yellow, 2 green, 3 none), weather (N,: KeiSim's, or "keiview": KeiView draws
             its own lighting), sun_el (N,) the sun's elevation in degrees, town, episode, step (N,)

Keep the test suite (towns 1000-1004, episodes 9000-9003) out. The sets of docs/raspi.md H2 (KeiSim: fewer
frames an episode, more episodes, for more weathers):

  T="1005 1006 1007 1008 1009"; C="1020 1021 1022 1023 1024"     # calibration / comparison towns
  uv run scripts/hailo_calib.py runs/hailo/calib_keisim.npz --per_episode 26 --towns $T \
      --episodes 9150 9151 9154 9156 9157
  uv run scripts/hailo_calib.py runs/hailo/calib_keiview.npz --renderer keiview --towns $T --episodes 9152 9153 9155
  uv run scripts/hailo_calib.py runs/hailo/compare_keisim.npz --n 256 --per_episode 13 --towns $C \
      --episodes 9150 9151 9154 9156 9157
  uv run scripts/hailo_calib.py runs/hailo/compare_keiview.npz --renderer keiview --n 256 --per_episode 26 --towns $C \
      --episodes 9152 9153 9155
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from keipilot.safety import STAND_CAP, stand_update  # noqa: E402

TEST_SUITE = {(t, 9000 + e) for t in range(1000, 1005) for e in range(4)}
TL_NAMES = {0: "red", 1: "yellow", 2: "green", 3: "none"}


def make_env(rig, renderer):
    """A KeiEnv as scripts/evaluate.py makes one for the test suite (classic towns, default traffic), drawing nothing
    unless asked."""
    from keisim.config import EnvConfig, set_camera_rig, town_config
    from keisim.env import KeiEnv
    cfg = set_camera_rig(EnvConfig(), rig)
    cfg.town = town_config("classic")
    cfg.render_seg = False
    cfg.render_rgb = False
    cfg.renderer = renderer
    return KeiEnv(cfg)


def weather_name(env):
    """KeiSim's weather of the episode; KeiView draws its own lighting (sun, exposure, haze), not KeiSim's weather."""
    return "keiview" if env.cfg.renderer == "keiview" else env.weather.name


def sun_elevation(env):
    """The sun's elevation in degrees as the renderer draws it (KeiView without a random lighting: nan)."""
    if env.cfg.renderer == "keiview":
        return float((env.keiview()._light or {}).get("el", np.nan))
    return float(np.degrees(np.arcsin(np.clip(env.weather.sun_dir[2], -1.0, 1.0))))


def collect(env, town, episode, args, out):
    """One episode: the expert drives; every args.stride steps the rig's images and the inputs are kept in `out`."""
    env.reset(town_seed=town, episode_seed=episode, route_length=args.route_length, weather=args.weather)
    dt = env.cfg.dt * env.cfg.action_repeat
    stand_m, kept = STAND_CAP, 0
    for step in range(args.max_steps):
        v = float(env.world.ego.v)
        stand_m = stand_update(stand_m, v, dt)                  # as OnnxAgent.act, before the model runs
        if step % args.stride == 0 and step >= args.skip:
            env.cfg.render_rgb = True
            obs = env._obs()
            env.cfg.render_rgb = False
            bgr = obs["rgbs"] if "rgbs" in obs else [obs["rgb"]]
            out["images"].append(np.stack([b[:, :, ::-1] for b in bgr]).astype(np.uint8))
            out["command"].append(int(obs["command"]))
            out["target_point"].append(np.asarray(obs["target_point"], np.float32))
            out["speed"].append(v)
            out["stand_m"].append(stand_m)
            out["tl_state"].append(int(obs["expert"]["tl_state"]))
            out["weather"].append(weather_name(env))
            out["sun_el"].append(sun_elevation(env))
            out["town"].append(town)
            out["episode"].append(episode)
            out["step"].append(step)
            kept += 1
            if kept >= args.per_episode or len(out["images"]) >= args.n:
                break
        _, _, done, _ = env.step(env.expert_action())
        if done:
            break
    return kept


def summary(z):
    """What the set is made of: light states, weather, low sun, standing frames."""
    n = len(z["speed"])
    tl = collections.Counter(TL_NAMES.get(int(s), str(s)) for s in z["tl_state"])
    we = collections.Counter(str(w) for w in z["weather"])
    return {"frames": n, "images": int(n * z["images"].shape[1]), "tl_state": dict(tl.most_common()),
            "weather": dict(we.most_common()), "sun_below_20deg": int((np.asarray(z["sun_el"]) < 20).sum()),
            "standing": int((np.asarray(z["speed"]) < 0.1).sum()),
            "episodes": sorted({f"{t}:{e}" for t, e in zip(z["town"], z["episode"])})}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", help="the .npz to write (a .json summary beside it)")
    ap.add_argument("--towns", type=int, nargs="+", required=True)
    ap.add_argument("--episodes", type=int, nargs="+", required=True,
                    help="episode seeds, each in every town in turn (the last: spares if --n is not reached)")
    ap.add_argument("--renderer", default="keisim", choices=["keisim", "keiview"])
    ap.add_argument("--rig", default="wide_narrow")
    ap.add_argument("--n", type=int, default=512, help="frames in all (each the rig's K images)")
    ap.add_argument("--per_episode", type=int, default=52)
    ap.add_argument("--stride", type=int, default=10, help="control steps between frames (10: one a second)")
    ap.add_argument("--skip", type=int, default=0, help="control steps at the start of an episode not kept")
    ap.add_argument("--route_length", type=float, default=None, help="default: KeiEnv's (450-800 m, the test suite's)")
    ap.add_argument("--max_steps", type=int, default=4000)
    ap.add_argument("--weather", default="random")
    args = ap.parse_args()
    jobs = [(t, e) for e in args.episodes for t in args.towns]       # every town once before the next episode
    if set(jobs) & TEST_SUITE:
        raise SystemExit(f"{sorted(set(jobs) & TEST_SUITE)} are test-suite routes: keep them out of these sets")

    env = make_env(args.rig, args.renderer)
    out = collections.defaultdict(list)
    t0 = time.time()
    try:
        for town, ep in jobs:
            kept = collect(env, town, ep, args, out)
            print(f"{town}:{ep} {kept} frames ({len(out['images'])} in all, {time.time() - t0:.0f} s)", flush=True)
            if len(out["images"]) >= args.n:
                break
    finally:
        env.close()
    if len(out["images"]) < args.n:
        print(f"only {len(out['images'])} frames of --n {args.n}: give more towns or episodes")
    z = {"images": np.stack(out["images"]), "command": np.asarray(out["command"], np.int64),
         "target_point": np.stack(out["target_point"]), "speed": np.asarray(out["speed"], np.float32),
         "stand_m": np.asarray(out["stand_m"], np.float32), "tl_state": np.asarray(out["tl_state"], np.int64),
         "weather": np.asarray(out["weather"]), "sun_el": np.asarray(out["sun_el"], np.float32),
         "town": np.asarray(out["town"], np.int64), "episode": np.asarray(out["episode"], np.int64),
         "step": np.asarray(out["step"], np.int64)}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(args.out, **z)
    meta = {"args": vars(args), "renderer": args.renderer, "seconds": round(time.time() - t0, 1), **summary(z)}
    with open(os.path.splitext(args.out)[0] + ".json", "w") as f:
        json.dump(meta, f, indent=1)
    print(f"{args.out}: " + json.dumps({k: meta[k] for k in ("frames", "tl_state", "weather", "sun_below_20deg",
                                                              "standing")}))


if __name__ == "__main__":
    main()
