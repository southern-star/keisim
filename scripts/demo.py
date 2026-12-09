#!/usr/bin/env python3
"""Run one closed-loop episode and record a dashboard video.

  python scripts/demo.py --agent expert --out runs/demo_expert.mp4
  python scripts/demo.py --agent model --ckpt runs/keipilot/best.pt --town 1001 --episode 7
  python scripts/demo.py --agent model --ckpt runs/keipilot.pt --osm_town osm_sapporo --episode 110 --route 600
  python scripts/demo.py --agent model --ckpt runs/keipilot_mc.pt --osm_town osm_sapporo --episode 110 --route 600   # KeiPilot Mc
  python scripts/demo.py --agent expert --osm_town osm_sapporo --goal_latlon 43.0905 141.3700   # to a destination
  python scripts/demo.py --agent expert --town 1010 --town_style twophase --nav --route 1200   # to a random one
  python scripts/demo.py --agent expert --osm_town osm_nishioi --nav --nav_map osm --route 800   # planned on OSM
  python scripts/demo.py --agent model --ckpt runs/keipilot.pt --town 1010 --town_style twophase --nav --route 1200 \
      --nav_map road --map_error drop=0.2,shift=5 --guide map      # guided by a map with errors (blue: its line)
  python scripts/demo.py --agent model --ckpt runs/keipilot_nav1/last.pt --town 1010 --town_style twophase --nav \
      --route 1200 --stop_at_goal      # stopping at the destination (yellow: the route ahead a route-input model gets)
  python scripts/demo.py --agent onnx --onnx runs/keipilot_mc.onnx --rig wide_narrow   # through ONNX Runtime (docs/raspi.md)
  python scripts/demo.py --agent remote --remote tcp://192.168.50.2:5555 --rig front   # on a Raspberry Pi (pi_server.py)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from keisim.config import CAMERA_RIGS, TOWN_STYLES, EnvConfig, set_camera_rig, town_config  # noqa: E402
from keisim.env import KeiEnv  # noqa: E402
from keisim.geometry import world_to_local  # noqa: E402
from keisim.viz import VideoWriter, colorize_seg, compose_dashboard, info_lines  # noqa: E402

MC_YIELD_HOLD = (4, 1, 3.5, 4, 0.5, 0.5, 10)     # KeiPilot Mc's YieldHold, as it is evaluated (evaluate.py --yield_hold)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", default="expert", choices=["expert", "model", "onnx", "remote"],
                    help="onnx: the model as an ONNX file (--onnx) through ONNX Runtime (keipilot/onnx_agent.py); give --rig. "
                         "remote: scripts/pi_server.py's model at --remote (a Raspberry Pi, lockstep); give --rig")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--onnx", default=None, metavar="PATH",
                    help="--agent onnx: a file of scripts/export_onnx.py; --agent remote --shadow: the Pi's file")
    ap.add_argument("--onnx_threads", type=int, default=0, help="--agent onnx: ONNX Runtime's intra-op threads (0: default)")
    ap.add_argument("--remote", default=None, metavar="tcp://HOST:5555", help="--agent remote: the Pi's pi_server.py")
    ap.add_argument("--remote_timeout", type=float, default=5.0, help="--agent remote: s to wait for each answer")
    ap.add_argument("--act_delay", type=int, default=0, metavar="N",
                    help="a driving agent's action reaches the car N control steps late (evaluate.py --act_delay)")
    ap.add_argument("--realtime", action="store_true",
                    help="a driving agent on a thread of its own, a tick every dt of wall time (evaluate.py --realtime; "
                         "the frames before its first answer are not written)")
    ap.add_argument("--shadow", action="store_true",
                    help="--agent remote: run --onnx on the PC too and compare every step (evaluate.py --shadow)")
    ap.add_argument("--town", type=int, default=1000)
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--weather", default="random")
    ap.add_argument("--route", type=float, default=None)
    ap.add_argument("--max_steps", type=int, default=3000)
    ap.add_argument("--out", default="runs/demo.mp4")
    ap.add_argument("--show", action="store_true", help="also show a live OpenCV window")
    ap.add_argument("--renderer", default="keisim", choices=["keisim", "keiview"], help="camera renderer")
    ap.add_argument("--keiview_roads", default="plain", choices=["plain", "detail"],
                    help="KeiView road surface: plain (as trained) or detail (markings, signs, ...)")
    ap.add_argument("--keiview_peds", default="plain", choices=["plain", "detail"],
                    help="KeiView pedestrians: plain (as trained) or detail (types, clothes, gait)")
    ap.add_argument("--no_safety", action="store_true",
                    help="model: without the safety layers (BrakeHold / RedHold, and for camera rigs YieldHold and "
                         "the start hold)")
    ap.add_argument("--rig", default=None, choices=list(CAMERA_RIGS),
                    help="camera rig (keisim CAMERA_RIGS); default: the model's (front for the expert)")
    ap.add_argument("--yield_hold", type=float, nargs="*", default=None, metavar="X",
                    help="model: the YieldHold safety layer (keipilot.agent.YieldHold: on margin v stand [brake [none_p after_m]]); default: KeiPilot Mc's for camera-rig models, none for one camera")
    ap.add_argument("--crosswalks", type=float, default=0.0,
                    help="crosswalks at signals (TrafficConfig.crosswalks; evaluate.py --crosswalks)")
    ap.add_argument("--bicycles", type=float, default=0.0,
                    help="bicycles per km of road (TrafficConfig.bicycles; evaluate.py --bicycles)")
    ap.add_argument("--town_style", default="classic", choices=list(TOWN_STYLES),
                    help="twophase: Japan's two-phase signals, right turns wait for gaps in the oncoming traffic; "
                         "roadtypes: twophase with main roads, residential roads without sidewalks and alleys")
    ap.add_argument("--osm_town", default=None,
                    help="a real town (keisim.realworld.osm_town, cached at data/osm/<name>.json) instead of --town; "
                         "the same --episode and --route as evaluate.py --osm_town give the same route and traffic")
    ap.add_argument("--osm_bbox", type=float, nargs=4, metavar=("S", "W", "N", "E"),
                    default=None, help="--osm_town\'s box (default: the town\'s entry in keisim.realworld.OSM_BOXES)")
    ap.add_argument("--goal", type=float, nargs=2, metavar=("X", "Y"), default=None,
                    help="drive the fastest route from a random start to this destination (town metres, x east, "
                         "y north; keisim/navigation.py) instead of a random route")
    ap.add_argument("--goal_latlon", type=float, nargs=2, metavar=("LAT", "LON"), default=None,
                    help="--osm_town: the destination as latitude / longitude")
    ap.add_argument("--nav", action="store_true",
                    help="drive to a random destination about --route m away (the fastest route there)")
    ap.add_argument("--nav_map", default="town", choices=["town", "road", "osm"],
                    help="--goal / --goal_latlon / --nav: plan on the town's own lanes, on its roads as a road-level "
                         "map (keisim/navmap.py), or (--osm_town) on its OpenStreetMap data (keisim/osm_navmap.py); "
                         "the last two: then follow that on the town's lanes")
    ap.add_argument("--map_error", default=None,
                    help="--nav_map road / osm: errors put into the map, e.g. 'shift=5,drop=0.1,oneway=0.1' "
                         "(keisim/navmap.py MapError)")
    ap.add_argument("--map_seed", type=int, default=0, help="--map_error: which map with those errors")
    ap.add_argument("--guide", default="route", choices=["route", "map"],
                    help="the command and target point: from the world's route, or from the map's (keisim/guidance.py; "
                         "the video draws the map's line ahead in blue)")
    ap.add_argument("--stop_at_goal", action="store_true",
                    help="with a destination: stop there (navigation P3; the episode ends standing at it)")
    ap.add_argument("--reroute", action="store_true",
                    help="--goal / --goal_latlon / --nav: off the route, plan again from the road the car is on")
    args = ap.parse_args()
    if args.nav_map == "osm" and not args.osm_town:
        ap.error("--nav_map osm needs --osm_town (only real towns have OpenStreetMap data)")
    if (args.map_error or args.guide == "map") and args.nav_map == "town":
        ap.error("--map_error and --guide map are for the road-level maps: add --nav_map road (or osm)")
    if args.goal_latlon and not args.osm_town:
        ap.error("--goal_latlon needs --osm_town (only real towns have latitudes and longitudes)")
    if args.osm_town and args.osm_bbox is None:
        from keisim.realworld import OSM_BOXES
        if args.osm_town not in OSM_BOXES:
            ap.error(f"--osm_town {args.osm_town}: not in keisim.realworld.OSM_BOXES, give --osm_bbox S W N E")
        args.osm_bbox = list(OSM_BOXES[args.osm_town])
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    if args.agent == "onnx":            # an ONNX file does not say its rig: the caller gives it, the cameras must match
        if not args.onnx or args.rig is None:
            ap.error("--agent onnx needs --onnx PATH and --rig (the camera rig the model was trained on)")
        from keipilot.onnx_agent import onnx_n_cams
        k, n = onnx_n_cams(args.onnx), len(set_camera_rig(EnvConfig(), args.rig).cameras)
        if k != n:
            ap.error(f"--onnx {args.onnx} takes {k} camera image(s), --rig {args.rig} has {n}")
    if args.agent == "remote":
        if not args.remote or args.rig is None:
            ap.error("--agent remote needs --remote tcp://HOST:5555 and --rig (the camera rig the model was trained on)")
        if args.shadow and not args.onnx:
            ap.error("--shadow needs --onnx PATH (the Pi's ONNX file, on the PC)")
    elif args.shadow:
        ap.error("--shadow is for --agent remote")
    if args.act_delay < 0 or (args.act_delay and args.agent == "expert"):
        ap.error("--act_delay is 0 or more control steps, for a driving agent")
    if args.realtime and (args.agent == "expert" or args.act_delay or args.shadow):
        ap.error("--realtime is for a driving agent, without --act_delay or --shadow")
    if args.rig is None:
        if args.agent == "model":
            from keipilot.agent import checkpoint_rig
            args.rig = checkpoint_rig(args.ckpt)
        else:
            args.rig = "front"

    cfg = set_camera_rig(EnvConfig(), args.rig)
    cfg.renderer = args.renderer
    cfg.keiview_roads = args.keiview_roads
    cfg.keiview_peds = args.keiview_peds
    town = args.town
    if args.osm_town:
        from keisim.realworld import osm_town
        town = osm_town(tuple(args.osm_bbox), cache=f"data/osm/{args.osm_town}.json", name=args.osm_town)
        cfg.town = town.cfg
        cfg.blocked_timeout = 180.0
        cfg.traffic.max_vehicles *= 2           # evaluate.py's NPC caps for two-phase towns (CAP_SCALE)
        cfg.traffic.max_peds *= 2
    else:
        cfg.town = town_config(args.town_style)
    if args.osm_town or args.town_style != "classic":       # the long2 / long3 traffic rules (box rule, hidden jam release)
        cfg.traffic.box_rule = cfg.traffic.release_hidden = True
    cfg.traffic.crosswalks = args.crosswalks
    cfg.traffic.bicycles = args.bicycles
    env = KeiEnv(cfg)
    goal = tuple(args.goal) if args.goal else None
    if args.goal_latlon:
        from keisim.navigation import TownNavMap
        goal = TownNavMap(town).xy_of_latlon(*args.goal_latlon)
    try:
        obs = env.reset(town_seed=town, episode_seed=args.episode, route_length=args.route, weather=args.weather,
                        via_nav=args.nav, goal=goal, nav_map=args.nav_map, reroute=args.reroute,
                        map_error=args.map_error, map_seed=args.map_seed, guide=args.guide,
                        stop_at_goal=args.stop_at_goal)
    except ValueError as e:                 # a destination off the roads (or none reachable)
        ap.error(str(e))
    if env.nav is not None:
        nr = env.nav
        turns = [m for m in nr.maneuvers if m.kind != "straight"]
        print(f"route to ({nr.goal_xy[0]:.0f}, {nr.goal_xy[1]:.0f}): {nr.length:.0f} m, about {nr.cost / 60:.1f} min; "
              + ", ".join(f"{m.kind}{' (ramp)' if m.ramp else ''} at {m.s - env.route.s_start:.0f} m" for m in turns)
              + f" (straight on at {len(nr.maneuvers) - len(turns)} junctions)")
        if getattr(env._nav_map, "errors_made", None):     # --map_error: what went into the map
            print(f"  map errors ({env._nav_map.error}): {env._nav_map.errors_made}")
        if nr.events:                       # --nav_map road / osm: where the town could not follow the map's route
            print(f"  planned again {len(nr.events)} time(s) where the town has no road the map has: "
                  + ", ".join(f"{e['kind']} at ({e['pos'][0]:.0f}, {e['pos'][1]:.0f})" for e in nr.events))
    agent = None
    if args.agent != "expert":
        yield_hold = None
        if not args.no_safety:
            yield_hold = ((tuple(args.yield_hold) or True) if args.yield_hold is not None
                          else MC_YIELD_HOLD if args.rig != "front" else None)
        safety = dict(brake_hold=not args.no_safety, red_hold=not args.no_safety, yield_hold=yield_hold,
                      start_hold=not args.no_safety and args.rig != "front")
        if args.agent == "onnx":
            from keipilot.onnx_agent import OnnxAgent
            agent = OnnxAgent(args.onnx, threads=args.onnx_threads or None, **safety)
        elif args.agent == "remote":
            from keipilot.remote import RemoteAgent, ShadowAgent
            agent = RemoteAgent(args.remote, timeout=args.remote_timeout, **safety)
            k, n = agent.model.n_cams, len(cfg.cameras)
            if k != n:
                ap.error(f"the Pi's {agent.info['model']} takes {k} camera image(s), --rig {args.rig} has {n}")
            if args.shadow:
                agent = ShadowAgent(agent, args.onnx, threads=args.onnx_threads or None)
        else:
            from keipilot.agent import KeiPilotAgent
            agent = KeiPilotAgent(args.ckpt, **safety)
        if args.agent == "remote":
            agent.reset(f"{args.town}:{args.episode}")
        else:
            agent.reset()
    from keisim.control import Delay
    act_delay = Delay(args.act_delay, np.array([0.0, 0.0, 1.0]))        # full brake until the first action arrives
    vw = VideoWriter(args.out, fps=10)
    cam = env.assets.camera
    dt = cfg.dt * cfg.action_repeat
    done = False
    step = 0
    t0 = time.time()
    rt = None
    if args.realtime:
        from keipilot.realtime import RealtimeClock, RealtimeLink
        rt = RealtimeClock(RealtimeLink(agent, dt, with_seg=True), dt)
    try:
        while not done and step < args.max_steps:
            t_tick = time.perf_counter()
            plan = env.plan
            e = env.world.ego
            if agent is None:
                action = env.expert_action()
                paths_cam = [(plan["path"], (80, 255, 80))]
                seg_panel = colorize_seg(obs["seg"])
                lines = info_lines(e.v, plan["target_speed"], obs["command"], tl_gt=plan["tl_state"], reason=plan["reason"])
                title = "privileged expert"
            else:
                if rt is not None:              # the camera's shot of this tick to the link; the newest action back
                    rt.link.submit(step, obs.get("rgbs", obs["rgb"]), obs["command"], obs["target_point"], e.v,
                                   route=obs["route_pts"], goal_d=obs["goal_d"])
                    action, mp = rt.action(step)
                else:
                    action, mp = agent.act(obs.get("rgbs", obs["rgb"]), obs["command"], obs["target_point"], e.v, dt,
                                           with_seg=True, route=obs["route_pts"], goal_d=obs["goal_d"])
                    action = act_delay(action)
                if mp is None:                  # --realtime: no answer yet, no frame
                    obs, r, done, info = env.step(action)
                    step += 1
                    rt.wait(t_tick)
                    continue
                paths_cam = [(plan["path"], (80, 255, 80)), (mp["path"], (255, 80, 255))]
                seg_panel = colorize_seg(mp["seg"])
                lines = info_lines(e.v, mp["target_speed"], obs["command"], tl_pred=mp["tl"], tl_gt=plan["tl_state"],
                                   extra=[f"expert target {plan['target_speed'] * 3.6:5.1f} km/h"])
                title = ("KeiPilot (camera only)" if args.rig == "front" else f"KeiPilot Mc ({args.rig})") + "  green=expert  magenta=model"
            if env._guide is not None:          # --guide map: the map's line ahead (with its error), as the model sees it
                g = env._guide
                P = g.plan.path
                q = P.interp(np.linspace(g.u, min(P.length, g.u + 60.0), 30))
                if g.shift is not None:
                    q = q + g.shift(q)
                paths_cam.append((world_to_local(q, *e.pose), (255, 170, 60)))
            if agent is not None and agent.model.route_input:     # the route ahead a route-input model gets (yellow)
                paths_cam.append((obs["route_pts"], (0, 230, 255)))
            lines.append(f"t={env.elapsed:5.1f}s  RC={env.metrics()['RC'] * 100:4.1f}%")
            if env.nav is not None:
                lines.append(f"destination in {env.nav.remaining(env.s_ego):.0f} m"
                             + (f" (the model's: {obs['goal_d']:.0f} m)" if env.stop_at_goal and agent is not None
                                and agent.model.route_input else ""))
            bev = env.render_bev(paths=paths_cam)
            frame = compose_dashboard(obs["rgb"], bev, seg_panel, lines, cam=cam, pose=e.pose, paths=paths_cam, title=title)
            x = 640                                 # camera rigs: the main view is the first camera, the others small at its top right
            for img in obs.get("rgbs", [])[1:]:
                x -= 164
                frame[4:84, x:x + 160] = cv2.resize(img, (160, 80), interpolation=cv2.INTER_AREA)
            vw.write(frame)
            if args.show:
                cv2.imshow("KeiSim", frame)
                if cv2.waitKey(1) == 27:
                    break
            obs, r, done, info = env.step(action)
            step += 1
            if rt is not None:
                rt.wait(t_tick)
    finally:
        if rt is not None:
            rt.link.close()
    vw.close()
    info = env.metrics()
    print(f"{info['status']} RC={info['RC']:.2f} DS={info['DS']:.2f} infractions={[i['type'] for i in info['infractions']]}"
          f"  ({step} steps, {step / (time.time() - t0):.1f} it/s) -> {args.out}")
    if rt is not None:
        print("realtime:", json.dumps(rt.summary()))
    if args.agent == "remote":
        print("link (ms):", json.dumps(agent.timing_summary()))
        if args.shadow:
            print("shadow:", json.dumps(agent.summary()))
        agent.close()


if __name__ == "__main__":
    main()
