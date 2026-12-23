#!/usr/bin/env python3
"""Closed-loop benchmark (KeiBench).

Suites are fixed lists of (town_seed, episode_seed): a town seed fixes the map,
an episode seed fixes route, traffic, pedestrians, signal phase and weather.

  python scripts/evaluate.py --agent expert --suite test
  python scripts/evaluate.py --agent model --ckpt runs/keipilot_bc/best.pt --suite test --videos 3

The model as an ONNX file through ONNX Runtime, without torch (keipilot/onnx_agent.py; docs/raspi.md), give the rig:

  python scripts/evaluate.py --agent onnx --onnx runs/keipilot.onnx --rig front --brake_hold --red_hold

KeiPilot on a Raspberry Pi across the LAN (scripts/pi_server.py there; keipilot/remote.py), lockstep, one worker;
--shadow runs the same ONNX file on the PC too and compares every step (the Pi's action drives):

  python scripts/evaluate.py --agent remote --remote tcp://192.168.50.2:5555 --rig front --brake_hold --red_hold \
      --shadow --onnx runs/keipilot.onnx

A real town imported from OpenStreetMap (keisim/realworld.py, scripts/import_osm.py) replaces the suite's town seeds:

  python scripts/evaluate.py --agent model --ckpt runs/keipilot.pt --osm_town osm_sapporo --routes 20

The town is rebuilt from the Overpass cache data/osm/<name>.json, routes get the episode seeds 100.. (the same as
import_osm.py's expert drives) and the results go to runs/eval/<name>/ (never over the suites' JSON).
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from keisim.config import CAMERA_RIGS, TOWN_STYLES  # noqa: E402
from keisim.navmap import MapError  # noqa: E402

SUITES = {
    # seen town layouts (towns used for data collection), new routes/traffic
    "train": [(t, 9000 + e) for t in (3, 57, 121, 250, 333) for e in range(4)],
    # unseen towns
    "test": [(t, 9000 + e) for t in (1000, 1001, 1002, 1003, 1004) for e in range(4)],
    # unseen towns, second set (for final reporting)
    "test2": [(t, 9100 + e) for t in (1005, 1006, 1007, 1008, 1009) for e in range(4)],
    # hand-picked unseen-town routes with varied weather, used for demo videos
    "showcase": [(1000, 9001), (1004, 9002), (1001, 9002), (1003, 9001), (1007, 9102), (1009, 9100)],
    # unseen towns not used by any other suite, 2.5 km routes (~20 signalised stop lines each): rare failures
    "long": [(t, 9200 + e) for t in range(1010, 1020) for e in range(2)],
    # the same seeds as "varied" towns (block lengths 70-200 m), with the two jam fixes (box rule, hidden release)
    "long2": [(t, 9200 + e) for t in range(1010, 1020) for e in range(2)],
    # the same seeds again, now with two-phase signals: right turns wait inside the junction for oncoming gaps
    "long3": [(t, 9200 + e) for t in range(1010, 1020) for e in range(2)],
    # long3's towns with other episodes (new routes and traffic): twice the routes, as rare failures are noisy
    "long3b": [(t, 9300 + e) for t in range(1010, 1020) for e in range(2)],
    # confirmation sets: long3's towns with episodes no model was picked on (KeiPilot v0.7 was chosen as the best of
    # several runs on long3 + long3b, so its scores there are optimistic)
    "long3c": [(t, 9400 + e) for t in range(1010, 1020) for e in range(2)],
    "long3d": [(t, 9500 + e) for t in range(1010, 1020) for e in range(2)],
    # more confirmation sets (since KeiPilot v0.8 models are judged on long3c + long3d): v16 vs v17 differed there by
    # 3 vs 8 collisions in 160 routes, within the run-to-run noise of these chaotic long routes
    "long3e": [(t, 9600 + e) for t in range(1010, 1020) for e in range(2)],
    "long3f": [(t, 9700 + e) for t in range(1010, 1020) for e in range(2)],
    # suburban towns (片側2車線 main roads, longer blocks, two-phase signals): 2.5 km routes in unseen town seeds
    "suburban": [(t, 9800 + e) for t in range(2000, 2010) for e in range(2)],
    # the same towns with at-grade left-turn ramps (TownConfig.ramps)
    "ramps": [(t, 9800 + e) for t in range(2000, 2010) for e in range(2)],
    # every route takes an at-grade ramp (route.ramp_route): ramps towns that have ramps, 600 m routes starting on
    # the road before the ramp, on its approach lane or beside it
    "ramp_routes": [(t, 9900 + e) for t in (2000, 2001, 2002, 2003, 2005, 2008, 2010, 2011, 2012, 2014)
                    for e in range(3)],
    # crosswalks at signals (TrafficConfig.crosswalks): people cross on the zebras of two-phase signals with their
    # light, turning cars give way. long3's towns, 2.5 km routes, episodes no other suite uses
    "crosswalks": [(t, 9800 + e) for t in range(1010, 1020) for e in range(2)],
    # the same in the suburban towns (片側2車線 main roads: wider zebras)
    "crosswalks_sub": [(t, 9850 + e) for t in range(2000, 2010) for e in range(2)],
    # big junctions (bigjunction towns, seeds no other suite uses): main roads with a centre strip and right-turn
    # lanes, scramble crossings, people on the zebras (--crosswalks 0.7); 2.5 km routes
    "bigjunction": [(t, 9800 + e) for t in range(3000, 3010) for e in range(2)],
    # the zebra suites and the big junctions with bicycles (8 per km of road) on top, the expert counting only the
    # riders the first camera sees (--bike_visible 1: the labels of the bicycle data): the same towns and episodes
    "crosswalks_bk8": [(t, 9800 + e) for t in range(1010, 1020) for e in range(2)],
    "crosswalks_sub_bk8": [(t, 9850 + e) for t in range(2000, 2010) for e in range(2)],
    "bigjunction_bk8": [(t, 9800 + e) for t in range(3000, 3010) for e in range(2)],
    # parked cars (TrafficConfig.parked, 4 per km of kerb: 路上駐車) and children running out from in front of them
    # (dart_out 0.6: 飛び出し), in the road-types towns (residential roads and alleys), long3's town seeds with
    # episodes no other suite uses; 2.5 km routes
    "parked": [(t, 9950 + e) for t in range(1010, 1020) for e in range(2)],
    # fresh 片側2車線 routes (round 13 went after the right-turn standoffs of mc13 on suburban, ramps and ramp_routes,
    # so a model's gain there is partly the luck of those routes): their towns with episodes no suite uses
    "suburban2": [(t, 9820 + e) for t in range(2000, 2010) for e in range(2)],
    "ramps2": [(t, 9820 + e) for t in range(2000, 2010) for e in range(2)],
    # 見えにくい右折: every route starts before a signalised right turn across two or more oncoming lanes (route.
    # right_turn_route: an oncoming car waiting to turn right there hides the lanes beside it), 600 m, episodes no
    # other suite uses; the big-junction towns (right-turn lanes) and the suburban towns (片側2車線)
    "hidden_right": [(t, 9970 + e) for t in range(3000, 3010) for e in range(3)],
    "hidden_right_sub": [(t, 9970 + e) for t in range(2000, 2010) for e in range(3)],
    # 右折矢印: the "arrows" towns (bigjunction without scrambles, a right arrow wherever there are right-turn lanes),
    # every route starting before a signalised right turn across two or more oncoming lanes (as hidden_right; the
    # town seed without right-turn lanes, 3002, left out), 600 m, people on the zebras
    "arrows": [(t, 9970 + e) for t in (3000, 3001, 3003, 3004, 3005, 3006, 3007, 3008, 3009) for e in range(3)],
    "ramp_routes2": [(t, 9920 + e) for t in (2000, 2001, 2002, 2003, 2005, 2008, 2010, 2011, 2012, 2014)
                     for e in range(3)],
    # round 15: priority crossings without lights (TownConfig.unsignalized 0.35: 止まれ on the minor road) in twophase
    # and suburban towns of seeds no other suite uses; 2.5 km routes. junction_passes' "priority" rows: needless stops
    # where the ego has the right of way, and the give-way stops of the minor road
    "unsig": [(t, 9000 + e) for t in range(4000, 4010) for e in range(4)],
    "unsig_sub": [(t, 9000 + e) for t in range(4100, 4110) for e in range(4)],
    # their KeiView halves (the first two episodes of each town; KeiView runs 3 workers)
    "unsig_kv": [(t, 9000 + e) for t in range(4000, 4010) for e in range(2)],
    "unsig_sub_kv": [(t, 9000 + e) for t in range(4100, 4110) for e in range(2)],
    # routes to a destination (keisim/navigation.py, --via_nav 1): the fastest route from a random start to a random
    # destination about 1.2 km on, in long3's towns, episodes no other suite uses
    "nav": [(t, 9990 + e) for t in range(1010, 1020) for e in range(2)],
}
CAP_SCALE = {"classic": 1, "varied": 2, "twophase": 2, "roadtypes": 2, "suburban": 2, "ramps": 2, "bigjunction": 2,
             "arrows": 2, "unsig": 2, "unsig_sub": 2}      # NPC count caps per town style
# per-suite defaults for arguments left unset on the command line
SUITE_DEFAULTS = {
    "long": {"route_length": 2500.0, "max_steps": 20000},
    # long2: the jam fixes leave only congestion (exit queues crawling through several signal cycles), so a route
    # counts as blocked after 180 s without progress (about 4 cycles) instead of 90 s
    "long2": {"route_length": 2500.0, "max_steps": 20000, "town_style": "varied", "jam_fixes": True,
              "blocked_timeout": 180.0},
    "long3b": {"route_length": 2500.0, "max_steps": 20000, "town_style": "twophase", "jam_fixes": True,
               "blocked_timeout": 180.0},
    "long3": {"route_length": 2500.0, "max_steps": 20000, "town_style": "twophase", "jam_fixes": True,
              "blocked_timeout": 180.0},
}
SUITE_DEFAULTS["long3c"] = SUITE_DEFAULTS["long3d"] = SUITE_DEFAULTS["long3"]
SUITE_DEFAULTS["suburban"] = {**SUITE_DEFAULTS["long3"], "town_style": "suburban"}
SUITE_DEFAULTS["ramps"] = {**SUITE_DEFAULTS["long3"], "town_style": "ramps"}
SUITE_DEFAULTS["ramp_routes"] = {"route_length": 600.0, "max_steps": 6000, "town_style": "ramps", "jam_fixes": True,
                                 "blocked_timeout": 180.0, "via_ramp": 1}
SUITE_DEFAULTS["long3e"] = SUITE_DEFAULTS["long3f"] = SUITE_DEFAULTS["long3"]
SUITE_DEFAULTS["crosswalks"] = {**SUITE_DEFAULTS["long3"], "crosswalks": 0.7}
SUITE_DEFAULTS["crosswalks_sub"] = {**SUITE_DEFAULTS["long3"], "town_style": "suburban", "crosswalks": 0.7}
SUITE_DEFAULTS["bigjunction"] = {**SUITE_DEFAULTS["long3"], "town_style": "bigjunction", "crosswalks": 0.7}
# (the road-types towns' usual NPC caps, not twice them: CAP_SCALE 2 crowds the residential roads so that the queues
# waiting to pass parked cars and the oncoming queues standing beside them lock up a junction now and then)
SUITE_DEFAULTS["parked"] = {**SUITE_DEFAULTS["long3"], "town_style": "roadtypes", "parked": 4.0, "dart_out": 0.6,
                            "cap_scale": 1}
SUITE_DEFAULTS["hidden_right"] = {"route_length": 600.0, "max_steps": 6000, "town_style": "bigjunction",
                                  "jam_fixes": True, "blocked_timeout": 180.0, "via_right": 1, "crosswalks": 0.7}
SUITE_DEFAULTS["arrows"] = {**SUITE_DEFAULTS["hidden_right"], "town_style": "arrows"}
SUITE_DEFAULTS["nav"] = {**SUITE_DEFAULTS["long3"], "route_length": 1200.0, "max_steps": 12000, "via_nav": 1}
SUITE_DEFAULTS["hidden_right_sub"] = {**SUITE_DEFAULTS["hidden_right"], "town_style": "suburban", "crosswalks": 0.0}
SUITE_DEFAULTS["unsig"] = {**SUITE_DEFAULTS["long3"], "town_style": "unsig"}
SUITE_DEFAULTS["unsig_sub"] = {**SUITE_DEFAULTS["long3"], "town_style": "unsig_sub"}
SUITE_DEFAULTS["unsig_kv"], SUITE_DEFAULTS["unsig_sub_kv"] = SUITE_DEFAULTS["unsig"], SUITE_DEFAULTS["unsig_sub"]
for _s in ("suburban", "ramps", "ramp_routes"):
    SUITE_DEFAULTS[_s + "2"] = SUITE_DEFAULTS[_s]
for _k in ("crosswalks", "crosswalks_sub", "bigjunction"):
    SUITE_DEFAULTS[f"{_k}_bk8"] = {**SUITE_DEFAULTS[_k], "bicycles": 8.0, "bike_visible": 1, "npc_past_line": 2,
                                     "bike_sweep": 1}


_ENV = None


def _ground(args):
    """--local_map model: the seg and depth of the model with the depth head (--ground_ckpt, else --ckpt), loaded once
    per worker (keipilot.agent.KeiPilotAgent.ground); None otherwise."""
    if args.get("local_map", "oracle") != "model":
        return None
    global _GROUND
    if "_GROUND" not in globals():
        from keipilot.agent import KeiPilotAgent
        _GROUND = KeiPilotAgent(args.get("ground_ckpt") or args["ckpt"]).ground
    return _GROUND


VIEW_SLACK_S = 0.015      # --view --realtime: a snapshot only with this much time left before the next tick


def view_snapshot(env, obs, mp_, rt, agent, title):
    """--view: what the window shows at this tick (keisim/liveview.py), taken between two ticks: the camera, the
    expert's path (green) and the model's (magenta), the BEV, the speeds and lights, and what the link knows (the Pi's
    times and temperature, how late the action is). Nothing more is asked of the agent."""
    from keisim.viz import info_lines
    e, plan = env.world.ego, env.plan
    paths = [(np.array(plan["path"], copy=True), (80, 255, 80))]
    if mp_ is not None:
        paths.append((np.array(mp_["path"], copy=True), (255, 80, 255)))
        lines = info_lines(e.v, mp_["target_speed"], obs["command"], tl_pred=mp_["tl"], tl_gt=plan["tl_state"],
                           extra=[f"expert target {plan['target_speed'] * 3.6:5.1f} km/h"])
    else:
        lines = info_lines(e.v, plan["target_speed"], obs["command"], tl_gt=plan["tl_state"], reason=plan["reason"])
    last = getattr(agent, "last", None) if agent is not None else None
    if last:
        lines.append(f"Pi {last['pi']['total']:.0f} ms, round trip {last['rtt']:.0f} ms")
    h = getattr(agent, "health", None) if agent is not None else None
    if h:
        lines.append(f"Pi {h.get('temp_c')} C" + (f", Hailo {h['hailo_c']} C" if h.get("hailo_c") is not None else "")
                     + f", throttled {h.get('throttled')}")
    badge = f"t {env.elapsed:6.1f} s"
    if rt is not None:
        badge += ("  braking: no answer yet" if rt.late is None
                  else f"  action {rt.late} tick{'s' if rt.late != 1 else ''} late" + ("" if rt.fresh else " (held)"))
        if rt.misses:
            badge += f"  PC late {rt.misses}"
    rgbs = obs.get("rgbs")
    return {"rgb": np.array(obs["rgb"], copy=True), "pose": tuple(e.pose), "paths": paths,
            "bev": env.render_bev(paths=paths), "lines": lines, "title": title, "badge": badge,
            "side": np.array(rgbs[1], copy=True) if rgbs is not None and len(rgbs) > 1 else None,
            "tl_probs": None if mp_ is None else np.array(mp_["tl_probs"], copy=True)}


# --long_log: the columns of one control step (docs/longitudinal.md). The first three are --step_log's, with more
# digits: accelerations and jerks are differences of v at 10 Hz, and v to 0.01 m/s would leave them 0.7 m/s^3 of noise
LONG_KEYS = ["t", "s", "v", "action", "reason", "tl_gt", "target_expert", "gap", "lead_o", "lead_v",
             "target_model", "target_raw", "held", "speed_probs", "tl_probs", "yield_tta"]


def long_row(env, plan, mp_, action):
    """One row of --long_log, for the state the expert's plan `plan` (env.plan) and the agent's plan `mp_` (None:
    the expert drives) are of, before `action` (what reaches the car, after --act_delay) is applied.

    gap / lead_o: the plan's gap and what it is to (>= 0: a car of world.traffic, <= -2: a person or a rider, -1:
    nothing). lead_v: that car's speed along the ego's heading, as corridor_gaps has it (None unless a car).
    target_model / target_raw: the agent's target speed after / before the safety layers; held: which of the layers
    (brake, red, yield) asked for less than the model at this step."""
    from keisim.geometry import wrap
    e, tr = env.world.ego, env.world.traffic
    g, o = float(plan["gap"]), int(plan["lead_owner"])
    lead_v = None
    if 0 <= o < tr.n:
        lead_v = round(float(tr.v[o] * math.cos(wrap(tr.yaw[o] - e.yaw))), 3)
    row = [round(float(env.elapsed), 2), round(float(env.s_ego), 2), round(float(e.v), 4),
           [round(float(x), 3) for x in action], plan["reason"], int(plan["tl_state"]),
           round(float(plan["target_speed"]), 3), round(g, 2) if math.isfinite(g) else None, o, lead_v]
    if mp_ is None:
        return row + [None] * 6
    held = mp_.get("held") or {}
    probs = lambda k: [round(float(x), 3) for x in mp_[k]] if mp_.get(k) is not None else None
    return row + [round(float(mp_["target_speed"]), 3),
                  round(float(mp_.get("target_speed_raw", mp_["target_speed"])), 3),
                  [int(bool(held.get(k))) for k in ("brake", "red", "yield")], probs("speed_probs"), probs("tl_probs"),
                  round(float(mp_["yield_tta"]), 2) if mp_.get("yield_tta") is not None else None]


def run_route(job):
    global _ENV
    (town, ep), args, idx = job
    import cv2
    cv2.setNumThreads(1)
    from keisim.config import EnvConfig, set_camera_rig, town_config
    from keisim.env import KeiEnv
    cfg = set_camera_rig(EnvConfig(), args.get("rig", "front"))
    osm = None
    if isinstance(town, str):                        # a real town (keisim/realworld.py), built once per worker
        global _TOWN
        if "_TOWN" not in globals() or _TOWN.name != town:
            from keisim.realworld import osm_town
            _TOWN = osm_town(tuple(args["osm_bbox"]), cache=f"data/osm/{town}.json", name=town)
        osm = _TOWN
        cfg.town = osm.cfg
    else:
        cfg.town = town_config(args.get("town_style", "classic"))
    cfg.traffic.box_rule = cfg.traffic.release_hidden = bool(args.get("jam_fixes", False))
    cfg.blocked_timeout = float(args.get("blocked_timeout", 90.0))
    cfg.render_seg = False
    cfg.render_rgb = args["agent"] != "expert"         # a driving model (model, onnx) sees the camera images
    cfg.renderer = args.get("renderer", "keisim")
    cfg.signal_heads = args.get("signal_heads", "large")
    cfg.keiview_roads = args.get("keiview_roads", "plain")
    cfg.keiview_peds = args.get("keiview_peds", "plain")
    cfg.expert_yield_visible = bool(args.get("yield_visible", False))
    cfg.expert_hidden_cars = bool(args.get("hidden_cars", False))
    cfg.expert_bike_visible = bool(args.get("bike_visible", False))
    cfg.expert_bike_sweep = bool(args.get("bike_sweep", False))
    cfg.expert_wait_back = float(args.get("expert_wait_back", 0.0))
    cfg.expert_b_comf = float(args.get("expert_b_comf", 2.5))          # docs/longitudinal.md L2: all three off = as before
    cfg.ctrl_jerk = tuple(args["ctrl_jerk"]) if args.get("ctrl_jerk") else None
    cfg.ctrl_soft_stop = tuple(args["soft_stop"]) if args.get("soft_stop") else None
    cfg.traffic.ego_patience_s = float(args.get("ego_patience", 0.0))
    cfg.traffic.light_past_line = int(args.get("npc_past_line", 0)) >= 1
    cfg.traffic.past_line_light_only = int(args.get("npc_past_line", 0)) >= 2
    cfg.traffic.npc_sweep = bool(args.get("npc_sweep", False))
    cfg.traffic.npc_axles = bool(args.get("npc_axles", False))
    cfg.traffic.box_fix = bool(args.get("box_fix", False))
    cfg.traffic.bike_defer = bool(args.get("bike_defer", False))
    cfg.traffic.bike_hook = bool(args.get("bike_hook", False))
    cfg.traffic.bike_ego_sides = bool(args.get("bike_ego_sides", False))
    cfg.traffic.corridor_mid = bool(args.get("corridor_mid", False))
    cfg.traffic.ped_turn_back = bool(args.get("ped_turn_back", False))
    cfg.traffic.crosswalks = float(args.get("crosswalks", 0.0))
    cfg.traffic.bicycles = float(args.get("bicycles", 0.0))
    cfg.traffic.sidewalk_bikes = float(args.get("sidewalk_bikes", 0.0))
    cfg.traffic.bike_two_stage = float(args.get("bike_two_stage", 0.0))
    cfg.traffic.bike_overtake = bool(args.get("bike_overtake", False))
    cfg.traffic.parked = float(args.get("parked", 0.0))
    cfg.traffic.dart_out = float(args.get("dart_out", 0.0))
    if args.get("dense"):
        cfg.traffic.vehicle_spacing = (20.0, 28.0)
        cfg.traffic.ped_spacing = (14.0, 20.0)
        cfg.traffic.max_vehicles = 130
        cfg.traffic.max_peds = 110
        cfg.traffic.ego_cross_rate = 0.3
    # varied towns have ~1.75x the lane length: twice the caps keep the traffic density of the classic towns
    cap = args.get("cap_scale") or CAP_SCALE.get(args.get("town_style", "classic"), 1)
    cfg.traffic.max_vehicles *= cap
    cfg.traffic.max_peds *= cap
    if cfg.renderer == "keiview":
        if _ENV is None:                     # keep one headless Chrome per worker process
            _ENV = KeiEnv(cfg)
        env = _ENV
        env.cfg = cfg
        env.expert.env = env
    else:
        env = KeiEnv(cfg)
    agent = None
    if args["agent"] != "expert":
        global _AGENT
        if "_AGENT" not in globals():
            safety = dict(brake_hold=args.get("brake_hold", False), red_hold=args.get("red_hold", False),
                          start_hold=args.get("start_hold", False), yield_hold=args.get("yield_hold"))
            if args["agent"] == "onnx":
                from keipilot.onnx_agent import OnnxAgent
                _AGENT = OnnxAgent(args["onnx"], threads=args.get("onnx_threads") or None, **safety)
            elif args["agent"] == "remote":         # the Pi's act() across the LAN (its safety layers set from here)
                from keipilot.remote import RemoteAgent, ShadowAgent
                _AGENT = RemoteAgent(args["remote"], timeout=args.get("remote_timeout", 5.0), **safety)
                if args.get("shadow"):
                    _AGENT = ShadowAgent(_AGENT, args["onnx"], threads=args.get("onnx_threads") or None)
            else:
                from keipilot.agent import KeiPilotAgent
                _AGENT = KeiPilotAgent(args["ckpt"], **safety)
        agent = _AGENT
        if args["agent"] != "remote":     # --ctrl_jerk / --soft_stop: the agent's own controller, as the expert's
            agent.follower.sc.jerk, agent.follower.sc.soft_stop = cfg.ctrl_jerk, cfg.ctrl_soft_stop
            agent.speed_decode = args.get("speed_decode")       # --speed_decode (docs/longitudinal.md L4)
        if args["agent"] == "remote":
            agent.reset(f"{town}:{ep}")
        else:
            agent.reset()
    from keisim.navigation import NoRouteError
    try:
        obs = env.reset(town_seed=osm if osm is not None else town, episode_seed=ep, route_length=args["route_length"],
                        weather=args["weather"], via_ramp=bool(args.get("via_ramp", False)),
                        via_right=bool(args.get("via_right", False)), via_nav=bool(args.get("via_nav", False)),
                        nav_map=args.get("nav_map", "town"), reroute=bool(args.get("reroute", False)),
                        map_error=args.get("map_error") or None, map_seed=int(args.get("map_seed", 0)),
                        guide=args.get("guide", "route"), stop_at_goal=bool(args.get("stop_at_goal", False)),
                        map_memory=args.get("map_memory") or None, local_map=args.get("local_map", "oracle"),
                        local_ground=_ground(args),
                        local_see={"wide": args["wide_see"]} if args.get("wide_see") is not None else None)
    except NoRouteError as ex:        # --map_error: the map with errors has no route for this trip (a failure too)
        return {"town": town, "episode": ep, "status": "no_route", "RC": 0.0, "IS": 1.0, "DS": 0.0, "infractions": [],
                "time": 0.0, "distance": 0.0, "route_length": 0.0, "off_lane_ratio": 0.0, "steps": 0, "wall": 0.0,
                "avg_speed": 0.0, "why": str(ex),
                "nav": {"arrived": False, "no_route": True, "source": args.get("nav_map", "town")}}
    kv = env._keiview if cfg.renderer == "keiview" else None
    kv_ms = []                                  # KeiView: ego_server's render time per frame (ms)
    kv_town_ms = kv.town_ms if kv is not None else None
    video = None
    events = []
    if idx < args["videos"]:
        from keisim.viz import VideoWriter, colorize_seg, compose_dashboard, info_lines
        os.makedirs(args["video_dir"], exist_ok=True)
        video = VideoWriter(os.path.join(args["video_dir"], f"{args['tag']}_{town}_{ep}.mp4"), fps=10)
        if agent is None:
            env.cfg.render_rgb = env.cfg.render_seg = True
            obs = env._obs()
    dt = cfg.dt * cfg.action_repeat
    done = False
    steps = 0
    t0 = time.time()
    speeds = []
    log = []            # per-step decisions, saved around failures (runs/failures/)
    long_rows = [] if args.get("long_log") else None     # --long_log: the longitudinal log's rows (long_row)
    # --expert_delay: the expert's decisions reach the car this many control steps late, standing in for a driving
    # model's late decisions (a FIFO). Mode "speed": its target speed (0 until the first arrives; the controller
    # follows it and the expert's path live, as it does a model's plan). Mode "action": the whole action, steering
    # too (full brake until the first arrives)
    from keisim.control import Delay
    n_delay = round(float(args.get("expert_delay", 0.0)) / dt) if agent is None else 0
    delay_action = args.get("expert_delay_mode", "speed") == "action"
    delay = Delay(n_delay, np.array([0.0, 0.0, 1.0]) if delay_action else 0.0)
    # --act_delay N: a driving agent's action reaches the car N control steps late (the latency of a slow ECU,
    # docs/raspi.md M4); full brake until the first arrives. The agent itself runs on the current observation
    act_delay = Delay(int(args.get("act_delay", 0)) if agent is not None else 0, np.array([0.0, 0.0, 1.0]))
    # --realtime (docs/raspi.md M5): a tick every dt of wall time, the agent on a thread of its own
    # (keipilot/realtime.py): the car gets the newest action back by then, held if none is new, brake before the first
    rt = None
    if args.get("realtime") and agent is not None:
        from keipilot.realtime import RealtimeClock, RealtimeLink
        rt = RealtimeClock(RealtimeLink(agent, dt, with_seg=video is not None), dt)
    view = None
    if args.get("view"):              # --view: a window to watch the run (keisim/liveview.py)
        from keisim.liveview import LiveView
        view = LiveView(env.assets.camera, hz=args["view"], title=f"KeiSim live: {town}:{ep}")
        view_title = {"expert": "privileged expert", "remote": "KeiPilot on the Pi"}.get(args["agent"], "KeiPilot") +             (" (real time)" if rt is not None else "") + "  green=expert  magenta=model"
    try:
        while not done and steps < args["max_steps"]:
            t_tick = time.perf_counter()
            e = env.world.ego
            if agent is None:
                if n_delay and not delay_action:
                    plan = env.plan
                    action = env.follower(plan["path"], delay(plan["target_speed"]), e.v, dt)
                else:
                    action = delay(env.expert_action())
                mp_ = None
            elif rt is not None:          # the camera's shot of this tick to the link; the newest action back
                rt.link.submit(steps, obs.get("rgbs", obs["rgb"]), obs["command"], obs["target_point"], e.v,
                               route=obs["route_pts"], goal_d=obs["goal_d"])
                action, mp_ = rt.action(steps)
            else:
                action, mp_ = agent.act(obs.get("rgbs", obs["rgb"]), obs["command"], obs["target_point"], e.v, dt,
                                        with_seg=video is not None, route=obs["route_pts"], goal_d=obs["goal_d"])
                action = act_delay(action)
            plan = env.plan
            log.append((round(env.elapsed, 1), round(float(env.s_ego), 1), round(float(e.v), 2), plan["reason"],
                        int(plan["tl_state"]), None if mp_ is None else int(mp_["tl"]),
                        None if mp_ is None else round(float(mp_["target_speed"]), 2), round(float(plan["target_speed"]), 2)))
            if long_rows is not None:
                long_rows.append(long_row(env, plan, mp_, action))
            if video is not None:
                plan = env.plan
                paths = [(plan["path"], (80, 255, 80))]
                if mp_ is not None:
                    paths.append((mp_["path"], (255, 80, 255)))
                    seg_panel = colorize_seg(mp_["seg"])
                    lines = info_lines(e.v, mp_["target_speed"], obs["command"], tl_pred=mp_["tl"], tl_gt=plan["tl_state"],
                                       extra=[f"expert target {plan['target_speed'] * 3.6:5.1f} km/h"])
                    title = "KeiPilot (camera only)  green=expert  magenta=model"
                else:
                    seg_panel = colorize_seg(obs["seg"])
                    lines = info_lines(e.v, plan["target_speed"], obs["command"], tl_gt=plan["tl_state"], reason=plan["reason"])
                    title = "privileged expert"
                lines.append(f"t={env.elapsed:5.1f}s  RC={env.metrics()['RC'] * 100:4.1f}%")
                frame = compose_dashboard(obs["rgb"], env.render_bev(paths=paths), seg_panel, lines,
                                          cam=env.assets.camera, pose=e.pose, paths=paths, title=title)
                video.write(frame)
                events.append({"t": round(env.elapsed, 1), "v": round(e.v, 2), "reason": plan["reason"],
                               "tl_gt": plan["tl_state"], "tl_pred": None if mp_ is None else mp_["tl"],
                               "cmd": obs["command"], "target_model": None if mp_ is None else round(mp_["target_speed"], 2),
                               "target_expert": round(plan["target_speed"], 2)})
            obs, r, done, info = env.step(action)
            speeds.append(env.world.ego.v)
            steps += 1
            if kv is not None and cfg.render_rgb:
                kv_ms.append(kv.last_ms)
            # --view: the new state, in the time left before the next tick (--realtime: only when the snapshot fits,
            # ~7 ms, so the window never makes the PC late for a tick; else a later tick takes it)
            if view is not None and not done and view.due() and (rt is None or rt.slack() > VIEW_SLACK_S):
                t_v = time.perf_counter()
                view.offer(view_snapshot(env, obs, mp_, rt, agent, view_title))
                view.snap_ms.append((time.perf_counter() - t_v) * 1e3)
            if rt is not None:
                rt.wait(t_tick)
    finally:
        if rt is not None:
            rt.link.close()
        if view is not None:
            view.close()
    if video is not None:
        video.close()
        with open(video.path[:-4] + ".json", "w") as f:
            json.dump(events, f)
    m = env.metrics()
    if not done:
        m["status"] = "timeout"
    m.update({"town": town, "episode": ep, "steps": steps, "wall": time.time() - t0,
              "avg_speed": float(np.mean(speeds)) if speeds else 0.0, "weather": env.weather.name,
              "lights_passed": int(sum(1 for s_stop, _ in env.route.stops if s_stop < env.s_ego)),
              "lane_changes": int(sum(1 for c in env.route.changes if c["s_b"] < env.s_ego)),
              "ramps": int(sum(1 for j in env.route.junctions
                               if env.world.town.lanes[j["lane"]].kind == "ramp" and j["s_out"] < env.s_ego))})
    if env.nav is not None:       # a route to a destination (--via_nav): its planned travel time and instructions
        nv = env.nav0                 # (as planned at the start; env.nav is the last one after a reroute)
        goal_err = float(np.hypot(*(np.asarray(env.nav.goal_xy) - np.asarray(nv.goal, float))))
        m["nav"] = {"cost": round(nv.cost, 1), "turns": [x.kind for x in nv.maneuvers[:-1]],
                    "goal": [round(v, 1) for v in nv.goal_xy], "goal_err": round(goal_err, 1),
                    "arrived": m["status"] == "success" and goal_err <= ARRIVE_D}
        if nv.source != "town":   # --nav_map road / osm: where the world could not follow the map's route (replanned)
            m["nav"].update({"source": nv.source, "map_events": len(nv.events)})
            if env.trip is not None:          # the trip as planned on the town's own lanes: how much longer the map's
                m["nav"]["length_ratio"] = round(nv.length / max(env.trip.length, 1e-6), 3)
        if args.get("reroute"):   # --reroute 1: plans from where the car went off its route
            m["nav"]["reroutes"] = env.reroutes
        if args.get("map_memory"):   # the map with what was remembered put in (navigation P4b)
            lm = env._nav_map
            m["nav"]["memory"] = {"roads_added": getattr(lm, "roads_added", 0),
                                  "two_way_made": getattr(lm, "two_way_made", 0),
                                  "bans": len(getattr(lm, "memory_bans", ()))}
        if args.get("guide") == "fused":   # what the fusion found, the replans it made (navigation P4a)
            m["nav"]["fused"] = {"found": env._guide.st.found if env._guide is not None else [],
                                 "replans": env.fused_replans,
                                 "forgot": env._guide.st.forgot if env._guide is not None else []}
        if env.stop_at_goal:      # --stop_at_goal 1: where the car stood at the end, m past the destination (or the end)
            m["nav"]["stop_err"] = env.stop_err
    if env.guide_log:             # --guide map: how far the map's guidance was from the world route's, every step
        g = np.asarray(env.guide_log, float)
        m["guide"] = {"steps": len(g), "tp_err_mean": round(float(g[:, 0].mean()), 2),
                      "tp_err_p95": round(float(np.percentile(g[:, 0], 95)), 2),
                      "tp_err_max": round(float(g[:, 0].max()), 2),
                      "angle_p95": round(float(np.percentile(g[:, 1], 95)), 2),
                      "cmd_wrong": round(float(g[:, 2].mean()), 4)}
    # people crossing in the middle of a road held up by a car for CW_STALL s: [t (as the infractions' t), by the ego]
    # each, with or without --ped_turn_back (the first one is where the two settings part; by the ego: it stopped too
    # close to them)
    m["peds_held"] = [[round(float(t) - env.t0, 1), bool(ego)] for t, _, ego in env.world.peds.held_log]
    if env.world.peds.cw_on:      # crosswalks at signals: s the expert's plan gave way at a zebra (whoever drove)
        m["crosswalk_yield_s"] = round(sum(1 for x in log if x[3] == "crosswalk") * dt, 1)
    pk = env.world.parked
    if pk is not None:            # parked cars: the groups the route passed, s the expert's plan waited behind one
        passed = sum(1 for k, lid in enumerate(env.route.lanes) for g in pk.lane_groups.get(lid, ())
                     if env.route.offsets[k] - env.route.s0[k] + pk.groups[g]["s_hi"] < env.s_ego)
        m.update({"parked_passed": int(passed),
                  "parked_wait_s": round(sum(1 for x in log if x[3] == "parked" and x[2] < 0.1) * dt, 1),
                  "darts": int(sum(d[3] for d in env.world.darts))})
    if kv is not None:
        m["keiview_ms"] = {"town": kv_town_ms, "frames": len(kv_ms),
                           "mean": float(np.mean(kv_ms)) if kv_ms else None,
                           "p90": float(np.percentile(kv_ms, 90)) if kv_ms else None}
    if args["agent"] == "remote":       # the link's times per step (ms), and --shadow's comparison
        m["remote"] = agent.timing_summary()
        if kv is not None and kv_ms and m["remote"]:
            m["remote"]["render"] = {"median": round(float(np.median(kv_ms)), 2),
                                     "p95": round(float(np.percentile(kv_ms, 95)), 2)}
        if args.get("shadow"):
            m["shadow"] = agent.summary()
    if rt is not None:
        m["realtime"] = rt.summary()
    if view is not None:
        m["view"] = view.summary()
    m["junction_passes"] = junction_passes(env, log, dt)
    if m["status"] in ("blocked", "timeout") and log:
        m["blocked_by"] = blocked_cause(log[-int(cfg.blocked_timeout / dt):], dt)
        so = standoff(env)
        if so is not None:
            m["blocked_by"]["standoff"] = so
            if m["blocked_by"]["cause"] == "traffic" and so["in_junction"]:
                m["blocked_by"]["cause"] = "standoff"
    if args.get("step_log"):
        os.makedirs(args["step_log"], exist_ok=True)
        with open(os.path.join(args["step_log"], f"{town}_{ep}.json"), "w") as f:
            json.dump({"keys": ["t", "s", "v", "reason", "tl_gt", "tl_pred", "target_model", "target_expert"],
                       "rows": log, "stops": [[float(s), int(l)] for s, l in env.route.stops],
                       "s_start": float(env.route.s_start), "result": {k: v for k, v in m.items()}}, f)
    if long_rows is not None:
        os.makedirs(args["long_log"], exist_ok=True)
        with open(os.path.join(args["long_log"], f"{town}_{ep}.json"), "w") as f:
            json.dump({"keys": LONG_KEYS, "rows": long_rows, "stops": [[float(s), int(l)] for s, l in env.route.stops],
                       "s_start": float(env.route.s_start), "result": {k: v for k, v in m.items()}, "dt": dt,
                       "args": {k: v for k, v in args.items() if k not in ("video_dir", "fail_dir")}}, f)
    if (m["status"] != "success" or m["infractions"]) and args.get("fail_dir"):
        keys = ("t", "s", "v", "reason", "tl_gt", "tl_pred", "target_model", "target_expert")
        spans = [(i["t"] - 12.0, i["t"] + 3.0) for i in m["infractions"]]
        if m["status"] != "success":
            spans.append((log[-1][0] - cfg.blocked_timeout - 20.0, log[-1][0] + 1.0))
        windows = [[dict(zip(keys, r)) for r in log if a <= r[0] <= b] for a, b in spans]
        os.makedirs(args["fail_dir"], exist_ok=True)
        with open(os.path.join(args["fail_dir"], f"{town}_{ep}.json"), "w") as f:
            json.dump({"result": {k: v for k, v in m.items()}, "windows": windows}, f)
    return m


ARRIVE_D = 30.0      # m: a route to a destination arrived if it ended this close to the destination asked for (a map
#                      with errors may route to a road beside it)


def map_error_tag(spec):
    """'' (no error), or the tag of --map_error: 'shift=5,drop=0.1' -> 'shift5_drop0.1'."""
    err = MapError.parse(spec or None)
    return "" if err.none else str(err).replace("=", "").replace(",", "_")


def junction_passes(env, log, dt, approach=15.0):
    """What happened at each junction of the route: its kind (signalised / priority crossing / bend), the ego's turn,
    whether the expert wanted a stop there ("yield" at a priority crossing, a red light, ...), whether the ego actually
    stood (v < 0.1), for how long, and for how long of that the expert would have driven on (a needless stop).
    s is relative to the route start, like the infractions' s. Routes the ego never reached are listed with
    reached=False. (Before round 13 the windows were s_start too far back and s_first_stop was absolute.)"""
    s0 = env.route.s_start
    rows = [r for r in log]
    out = []
    for j in env.route.junctions:
        J = env.world.town.junctions[j["junction"]]
        a, b = j["s_in"] - approach, j["s_out"]
        win = [r for r in rows if a <= r[1] <= b]        # the log's s is env.s_ego: absolute, as the junctions' s
        kind = "signalised" if j["signalized"] else ("priority" if len(J.arms) >= 3 else "bend")
        rec = {"junction": int(j["junction"]), "kind": kind, "arms": len(J.arms), "turn": j["turn"],
               "s_in": round(j["s_in"] - s0, 1), "s_out": round(j["s_out"] - s0, 1),
               "reached": bool(win), "yields": bool(env.world.town.lanes[j["lane"]].yields)}
        if win:
            reasons = {}
            for r in win:
                reasons[r[3]] = reasons.get(r[3], 0) + 1
            stood = [r for r in win if r[2] < 0.1]
            rec.update({"expert_reasons": reasons, "expert_stop": any(r[-1] < 0.3 for r in win),
                        "v_min": round(min(r[2] for r in win), 2), "stood_s": round(len(stood) * dt, 1),
                        "needless_s": round(sum(1 for r in stood if r[-1] > 1.0) * dt, 1),
                        "s_first_stop": None if not stood else round(stood[0][1] - s0, 1)})
        out.append(rec)
    return out


def blocked_cause(win, dt, go_s=3.0):
    """Who kept the ego standing? "model" if, while it stood, the expert wanted to drive on (target > 1 m/s) for
    at least `go_s` seconds in a row - e.g. a green it did not take, even when the red around it was long -
    else "traffic" (the expert would have waited too). win: log rows (t, s, v, reason, ..., target_expert).
    run_route() turns "traffic" into "standoff" where the ego stood inside a junction in the way of a car that waited
    for it (standoff())."""
    run = best = 0
    reasons = {}
    for r in win:
        if r[2] < 0.1:
            reasons[r[3]] = reasons.get(r[3], 0) + 1
            run = run + 1 if r[-1] > 1.0 else 0
            best = max(best, run)
        else:
            run = 0
    return {"cause": "model" if best * dt >= go_s else "traffic", "expert_go_s": round(best * dt, 1),
            "expert_reasons": reasons}


def standoff(env, near=6.0):
    """Is the standing ego in the way of cars that wait for it? The ego and a car that wait for each other inside a
    junction (the ego stood too deep into a right turn, its nose in the oncoming lane, and the oncoming car stopped
    before it) stand for ever: the simulator breaks no standoff, and blocked_cause() calls it "traffic" (where the
    ego stands, the expert would wait too). run_route() then gives the cause "standoff" instead.
    The cars: standing (v < 0.1) with the ego as the first obstacle in their corridor within `near` m at the last
    step (Traffic.lead_gap / lead_owner), but not those behind the ego on its own lanes or heading within 45 degrees
    of it (they queue behind it). None if the ego moves or no car waits for it, else {"cars": [[car, lane, gap m,
    heading off the ego's (degrees)], ...], "in_junction": the ego's centre or front on a junction connector,
    "junction": the route's junction there or None, "mutual": the ego's own first obstacle (the expert's plan) is one
    of the cars, "reason": the expert's reason}."""
    w = env.world
    tr, e = w.traffic, w.ego
    g, o = getattr(tr, "lead_gap", None), getattr(tr, "lead_owner", None)
    if e.v >= 0.1 or tr.n == 0 or g is None or len(g) != tr.n or len(o) != tr.n:
        return None
    route, lanes = env.route, w.town.lanes
    k = route.lane_index_at(env.s_ego)
    mine = set(route.lanes[:k + 1])
    cars = []
    for i in np.nonzero(np.isfinite(g) & (o == -1) & (tr.v < 0.1) & (g < near))[0]:
        lid = int(tr.route[i][tr.ri[i]])
        dyaw = abs((math.degrees(float(tr.yaw[i]) - e.yaw) + 180.0) % 360.0 - 180.0)
        if lid in mine or dyaw < 45.0:
            continue
        cars.append([int(i), lid, round(float(g[i]), 1), int(round(dyaw))])
    if not cars:
        return None
    s_front = min(env.s_ego + e.LENGTH / 2, route.s_end)
    in_j = any(lanes[route.lanes[x]].kind == "conn" for x in {k, route.lane_index_at(s_front)})
    jn = next((int(j["junction"]) for j in route.junctions
               if j["s_in"] <= s_front and env.s_ego - e.LENGTH / 2 <= j["s_out"]), None)
    plan = env.plan or {}
    return {"cars": cars, "in_junction": bool(in_j), "junction": jn,
            "mutual": int(plan.get("lead_owner", -1)) in {c[0] for c in cars}, "reason": plan.get("reason")}


def remote_summary(results, info):
    """--agent remote: the Pi, the link's step times over the routes (ms: the mean of the routes' medians, the largest
    p95 and max) and --shadow's comparison over every step (the steps outside its marks, by route)."""
    out = {"remote": {k: info.get(k) for k in ("model", "sha256", "host", "threads", "onnxruntime", "code", "commit")}}
    # scripts/pi_server.py --hailo: the backend and the three files it was made of
    out["remote"].update({k: info[k] for k in ("backend", "hailort", "hef_sha256", "tail_sha256", "source_sha256")
                          if k in info})
    rs = [r["remote"] for r in results if r.get("remote")]
    if rs:
        t = {"steps": int(sum(r["steps"] for r in rs))}
        for k in ("prep", "rtt", "net", "pi_pre", "pi_infer", "pi_head", "pi_tail", "pi_post", "pi_total", "render"):
            v = [r[k] for r in rs if k in r]
            if v:
                t[k] = {"median": round(float(np.mean([x["median"] for x in v])), 2),
                        "p95": round(float(max(x["p95"] for x in v)), 2),
                        **({"max": round(float(max(x["max"] for x in v)), 2)} if "max" in v[0] else {})}
        t["health_last"] = rs[-1].get("health")
        out["remote"]["timing"] = t
    sh = [(r["town"], r["episode"], r["shadow"]) for r in results if r.get("shadow")]
    if sh:
        steps = sum(s["steps"] for _, _, s in sh)
        within = sum(s["within"] for _, _, s in sh)
        out["shadow"] = {"steps": steps, "within": within, "within_ratio": round(within / max(steps, 1), 5),
                         "path_max": max(s["path_max"] for _, _, s in sh), "raw_max": max(s["raw_max"] for _, _, s in sh),
                         "target_speed_max": max(s["target_speed_max"] for _, _, s in sh),
                         "action_max": max(s["action_max"] for _, _, s in sh),
                         "outside": {f"{t}:{e}": s["outside"] for t, e, s in sh if s["outside"]}}
        if all("path_dist" in s for _, _, s in sh):     # the distributions (over the routes: the mean of their
            for k in ("path_dist", "raw", "target_speed"):  # medians, the largest p95 and max)
                out["shadow"][k] = {"median": round(float(np.mean([s[k]["median"] for _, _, s in sh])), 5),
                                    "p95": round(float(max(s[k]["p95"] for _, _, s in sh)), 5),
                                    "max": round(float(max(s[k]["max"] for _, _, s in sh)), 5)}
            out["shadow"]["tl_agree_ratio"] = round(sum(s["tl_agree"] for _, _, s in sh) / max(steps, 1), 5)
            out["shadow"]["tol"] = sh[0][2]["tol"]
    return out


def realtime_summary(results):
    """--realtime: over the routes, how many ticks late the actions came (their counts), the held, braked and overrun
    ticks, the dropped observations, and the latency (ms: the mean of the routes' medians, the largest p95 and max)."""
    rs = [r["realtime"] for r in results if r.get("realtime")]
    if not rs:
        return {}
    lat = {}
    for r in rs:
        for k, c in r["latency_steps"].items():
            lat[int(k)] = lat.get(int(k), 0) + c
    out = {k: int(sum(r[k] for r in rs)) for k in ("ticks", "answers", "held", "braked", "submitted", "sent",
                                                     "dropped", "render_miss")}
    out["latency_steps"] = dict(sorted(lat.items()))
    out["sim_over_wall"] = round(float(np.mean([r["sim_over_wall"] for r in rs])), 3)
    for k in ("latency_ms", "act_ms", "step_ms", "over_ms"):
        v = [r[k] for r in rs if r.get(k)]
        if v:
            out[k] = {"median": round(float(np.mean([x["median"] for x in v])), 2),
                      "p95": round(float(max(x["p95"] for x in v)), 2), "max": round(float(max(x["max"] for x in v)), 2)}
    return {"realtime": out}


def summarize(results):
    n = len(results)
    km = sum(r["distance"] for r in results) / 1000.0
    s = {
        "routes": n,
        "DS": float(np.mean([r["DS"] for r in results])),
        "RC": float(np.mean([r["RC"] for r in results])),
        "IS": float(np.mean([r["IS"] for r in results])),
        "success_rate": float(np.mean([r["status"] == "success" for r in results])),
        "km": km,
        "avg_speed_kmh": float(np.mean([r["avg_speed"] for r in results]) * 3.6),
        "lights_passed": int(sum(r.get("lights_passed", 0) for r in results)),
        **({"lane_changes": int(sum(r.get("lane_changes", 0) for r in results))}
           if any(r.get("lane_changes") for r in results) else {}),
        **({"ramps": int(sum(r.get("ramps", 0) for r in results))} if any(r.get("ramps") for r in results) else {}),
        **({"crosswalk_yield_s": round(sum(r.get("crosswalk_yield_s", 0.0) for r in results), 1),
            "routes_with_crosswalk_yield": int(sum(r.get("crosswalk_yield_s", 0.0) > 0 for r in results))}
           if any("crosswalk_yield_s" in r for r in results) else {}),
        **({"parked_passed": int(sum(r.get("parked_passed", 0) for r in results)),
            "parked_wait_s": round(sum(r.get("parked_wait_s", 0.0) for r in results), 1),
            "darts": int(sum(r.get("darts", 0) for r in results))}
           if any("parked_passed" in r for r in results) else {}),
    }
    if any("peds_held" in r for r in results):    # people held up in the middle of a road (run_route)
        held = [r.get("peds_held", ()) for r in results]
        s["peds_held"] = {"people": int(sum(len(h) for h in held)), "by_ego": int(sum(e for h in held for _, e in h)),
                          "routes": int(sum(bool(h) for h in held)),
                          "routes_by_ego": int(sum(any(e for _, e in h) for h in held))}
    nav = [r["nav"] for r in results if "nav" in r]
    if nav:                       # routes to a destination: how many got there, the map's mismatches, the reroutes
        lr = [x["length_ratio"] for x in nav if "length_ratio" in x]
        s["nav"] = {"arrived": int(sum(x["arrived"] for x in nav)), "routes": len(nav),
                    **({"no_route": int(sum(x.get("no_route", False) for x in nav))}
                       if any(x.get("no_route") for x in nav) else {}),
                    **({"length_ratio_mean": round(float(np.mean(lr)), 3), "length_ratio_max": round(float(max(lr)), 3)}
                       if lr else {}),
                    **({"map_events": int(sum(x.get("map_events", 0) for x in nav)),
                        "routes_with_map_events": int(sum(x.get("map_events", 0) > 0 for x in nav))}
                       if any("map_events" in x for x in nav) else {}),
                    **({"reroutes": int(sum(len(x["reroutes"]) for x in nav)),
                        "routes_rerouted": int(sum(bool(x["reroutes"]) for x in nav))}
                       if any("reroutes" in x for x in nav) else {}),
                    **({"fused_replans": int(sum(len(x["fused"]["replans"]) for x in nav if "fused" in x)),
                        "fused_found": int(sum(len(x["fused"]["found"]) for x in nav if "fused" in x))}
                       if any("fused" in x for x in nav) else {})}
        se = [abs(x["stop_err"]) for x in nav if x.get("stop_err") is not None]
        if any("stop_err" in x for x in nav):        # --stop_at_goal 1: how far from the destination the cars stood
            s["nav"].update({"stop_err_mean": round(float(np.mean(se)), 2) if se else None,
                             "stop_err_max": round(float(max(se)), 2) if se else None,
                             "overshoot": int(sum(r["status"] == "overshoot" for r in results))})
    gd = [r["guide"] for r in results if "guide" in r]
    if gd:                        # --guide map: the map's guidance against the world route's (means over the routes)
        s["guide"] = {k: round(float(np.mean([x[k] for x in gd])), 4)
                      for k in ("tp_err_mean", "tp_err_p95", "tp_err_max", "angle_p95", "cmd_wrong")}
    kinds = {}
    for r in results:
        for inf in r["infractions"]:
            kinds[inf["type"]] = kinds.get(inf["type"], 0) + 1
    s["infractions_per_km"] = {k: v / max(km, 1e-6) for k, v in kinds.items()}
    s["infraction_counts"] = kinds
    st = {}
    for r in results:
        st[r["status"]] = st.get(r["status"], 0) + 1
    s["status"] = st
    causes = {}
    for r in results:
        if "blocked_by" in r:
            causes[r["blocked_by"]["cause"]] = causes.get(r["blocked_by"]["cause"], 0) + 1
    if causes:
        s["blocked_by"] = causes
    so = [r["blocked_by"]["standoff"] for r in results if "standoff" in r.get("blocked_by", {})]
    if so:       # the routes whose ego stood in the way of a car waiting for it (standoff())
        s["standoffs"] = {"routes": len(so), "in_junction": int(sum(x["in_junction"] for x in so)),
                          "mutual": int(sum(x["mutual"] for x in so))}
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", default="expert", choices=["expert", "model", "onnx", "remote"],
                    help="onnx: the model as an ONNX file (--onnx) through ONNX Runtime on the CPU (keipilot/onnx_agent.py); "
                         "give --rig; tag suffix _onnx. remote: scripts/pi_server.py's model at --remote (a Raspberry "
                         "Pi, keipilot/remote.py), lockstep; give --rig; one worker; tag suffix _pi (a Pi on "
                         "the Hailo-8L, pi_server.py --hailo: <source>_hailo_pi)")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--onnx", default=None, metavar="PATH",
                    help="--agent onnx: a file of scripts/export_onnx.py; --agent remote --shadow: the Pi's file")
    ap.add_argument("--onnx_threads", type=int, default=0,
                    help="--agent onnx (and --shadow): ONNX Runtime's intra-op threads per worker (0: its default, every core)")
    ap.add_argument("--remote", default=None, metavar="tcp://HOST:5555", help="--agent remote: the Pi's pi_server.py")
    ap.add_argument("--remote_timeout", type=float, default=5.0,
                    help="--agent remote: s to wait for each answer before stopping (lockstep)")
    ap.add_argument("--shadow", action="store_true",
                    help="--agent remote: run --onnx (the same file: sha256 checked) on the PC every step and compare "
                         "with the Pi's answers (path, target_speed_raw); the Pi's action drives")
    ap.add_argument("--act_delay", type=int, default=0, metavar="N",
                    help="model / onnx / remote: the agent's action reaches the car N control steps late (full brake "
                         "until the first arrives; keisim.control.Delay); tag suffix _ad<N>")
    ap.add_argument("--realtime", action="store_true",
                    help="model / onnx / remote: a tick every dt of wall time, the agent on a thread of its own; the car "
                         "gets the newest action back by then (held if none is new, brake before the first; "
                         "keipilot/realtime.py, docs/raspi.md M5). One worker; tag suffix _rt")
    ap.add_argument("--view", type=float, nargs="?", const=5.0, default=None, metavar="HZ",
                    help="watch the run in a window on the PC, HZ frames a second at most (default 5), drawn on a "
                         "thread of its own (keisim/liveview.py); one worker")
    ap.add_argument("--suite", default="test", choices=list(SUITES))
    ap.add_argument("--workers", type=int, default=None, help="default 5 (--agent remote: 1, the only choice)")
    ap.add_argument("--route_length", type=float, default=None, help="default 600 m (long suite: 2500 m)")
    ap.add_argument("--weather", default="random")
    ap.add_argument("--max_steps", type=int, default=None, help="default 4000 (long suite: 20000)")
    ap.add_argument("--videos", type=int, default=0)
    ap.add_argument("--video_dir", default="runs/videos")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--dense", action="store_true", help="stress test: dense traffic and many crossing pedestrians")
    ap.add_argument("--renderer", default="keisim", choices=["keisim", "keiview"], help="camera renderer")
    ap.add_argument("--keiview_roads", default="plain", choices=["plain", "detail"],
                    help="KeiView road surface: plain (as trained) or detail (markings, signs, ...)")
    ap.add_argument("--keiview_peds", default="plain", choices=["plain", "detail"],
                    help="KeiView pedestrians: plain (as trained) or detail (types, clothes, gait)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--yield_visible", type=int, default=0, choices=[0, 1],
                    help="the expert gives way only to cars the camera sees (EnvConfig.expert_yield_visible): "
                         "--agent expert, and the expert's reasons in the logs; tag suffix _yv")
    ap.add_argument("--hidden_cars", type=int, default=0, choices=[0, 1],
                    help="見えにくい右折: a right turn at a two-phase signal waits while the oncoming lanes it gives way "
                         "to are hidden behind other cars (EnvConfig.expert_hidden_cars): --agent expert, and the "
                         "expert's reasons in the logs; tag suffix _hc")
    ap.add_argument("--brake_hold", action="store_true", help="safety layer: no throttle burst right after firm braking")
    ap.add_argument("--red_hold", action="store_true", help="safety layer: no creeping while the model sees red/yellow")
    ap.add_argument("--start_hold", action="store_true",
                    help="the red hold also holds starts from a stand while the model sees red/yellow (red with a "
                         "right arrow: unless turning right; implies --red_hold)")
    ap.add_argument("--yield_hold", type=float, nargs="*", default=None, metavar="X",
                    help="safety layer: stand until a car with priority the model's yield_tta head saw coming has passed "
                         "(keipilot.agent.YieldHold), held only from a yield the model itself began; no values: its defaults, "
                         "or ON MARGIN V STAND [BRAKE [NONE_P AFTER_M]] (BRAKE < 0: also without the model's own yield, "
                         "as first evaluated; NONE_P AFTER_M: only where the light head sees no light with this "
                         "probability, within AFTER_M m of the last stand); tag suffix _yh")
    ap.add_argument("--town_style", default=None, choices=list(TOWN_STYLES),
                    help="default: classic (long2: varied, long3: twophase)")
    ap.add_argument("--blocked_timeout", type=float, default=None, help="s without progress (default 90, long2 180)")
    ap.add_argument("--jam_fixes", type=int, default=None, choices=[0, 1],
                    help="box rule + release of NPCs stuck out of the ego camera's view (default: 0, long2: 1)")
    ap.add_argument("--osm_town", default=None,
                    help="a real town (keisim.realworld.osm_town, cached at data/osm/<name>.json) instead of --suite")
    ap.add_argument("--osm_bbox", type=float, nargs=4, metavar=("S", "W", "N", "E"),
                    default=None, help="--osm_town\'s box (default: the town\'s entry in keisim.realworld.OSM_BOXES)")
    ap.add_argument("--routes", type=int, default=20, help="--osm_town: number of routes (episode seeds 100..)")
    ap.add_argument("--episode0", type=int, default=100, help="--osm_town: first episode seed")
    ap.add_argument("--via_ramp", type=int, default=None, choices=[0, 1],
                    help="routes that take a ramp (route.ramp_route; ramps towns; default 0, ramp_routes: 1)")
    ap.add_argument("--via_right", type=int, default=None, choices=[0, 1],
                    help="routes that start before a signalised right turn across two or more oncoming lanes "
                         "(route.right_turn_route; default 0, hidden_right suites: 1)")
    ap.add_argument("--via_nav", type=int, default=None, choices=[0, 1],
                    help="routes to a destination: the fastest route to a random destination about --route_length "
                         "m on (keisim/navigation.py) instead of a random walk (default 0, nav: 1); suffix _nav")
    ap.add_argument("--nav_map", default="town", choices=["town", "road", "osm"],
                    help="the map routes to a destination are planned on: the town's own lanes, its roads as a "
                         "road-level map (keisim/navmap.py WorldRoadMap), or (--osm_town) its OpenStreetMap data "
                         "(keisim/osm_navmap.py); the last two: the route then matched onto the town's lanes; suffix "
                         "_navroad, _navosm")
    ap.add_argument("--map_error", default="",
                    help="errors put into the road-level map (navigation P2, keisim/navmap.py MapError): e.g. "
                         "'shift=5' (m, its geometry), 'drop=0.1' (roads missing), 'oneway=0.1' (wrong one-ways), "
                         "combined with commas; suffix _me<...>")
    ap.add_argument("--map_seed", type=int, default=0, help="--map_error: which map with those errors; suffix _ms<n>")
    ap.add_argument("--guide", default="route", choices=["route", "map", "fused"],
                    help="the model's command and target point: from the world's route, or from the map's route "
                         "(keisim/guidance.py; the results get 'guide': how far that was from the world's), or "
                         "(fused) from the map's route fitted onto the ground the car sees (keisim/fusion.py, "
                         "navigation P4a; the results' nav get 'fused': what it found, the replans); "
                         "suffix _guidemap / _guidefused")
    ap.add_argument("--local_map", default="oracle", choices=["oracle", "truth", "model"],
                    help="--guide fused: what the car sees of the ground, the town's truth where the cameras would see "
                         "it (P4a), the rig's cameras' true labels (KeiView: and depth), or a model's seg and depth "
                         "(--ground_ckpt; keisim/localmap.py, navigation P4c); suffix _lm<truth|model>")
    ap.add_argument("--ground_ckpt", default="",
                    help="--local_map model: the checkpoint with the depth head (default --ckpt), e.g. mc14d")
    ap.add_argument("--wide_see", type=float, default=None, metavar="M",
                    help="--local_map truth | model: the wide camera's labels only up to M m by their depth "
                         "(localmap.cut_far: a model's far ground is poor, docs/learned_map.md 4.1); suffix _wide<M>")
    ap.add_argument("--map_memory", default="",
                    help="routes to a destination on a road-level map: plan on the map with this MapMemory put in "
                         "(keisim/memory.py, navigation P4b; '{town}' in the path: the town's name, e.g. from "
                         "scripts/guide_walk.py --memory); suffix _memory")
    ap.add_argument("--reroute", type=int, default=0, choices=[0, 1],
                    help="routes to a destination: a car off its route gets a new route from the road it is on "
                         "instead of the episode ending (route_deviation); suffix _reroute")
    ap.add_argument("--stop_at_goal", type=int, default=0, choices=[0, 1],
                    help="routes to a destination: the car stops there, and a route is a success once it stands "
                         "within 3 m of it (KeiEnv.reset stop_at_goal; navigation P3; models with the route input "
                         "learn it from collect.py --nav_prob); the results get nav.stop_err; suffix _stop")
    ap.add_argument("--rig", default=None, choices=list(CAMERA_RIGS),
                    help="camera rig (keisim CAMERA_RIGS); default: the model's (front for the expert)")
    ap.add_argument("--ego_patience", type=float, default=0.0,
                    help="s the ego may stand before the NPCs that give way to it stop waiting for it "
                         "(TrafficConfig.ego_patience_s; 0: they wait for ever); suffix _pat<S>")
    ap.add_argument("--npc_past_line", type=int, nargs="?", const=1, default=None, choices=[0, 1, 2],
                    help="1: NPCs standing a little past their stop line still obey its light "
                         "(TrafficConfig.light_past_line); 2: and only its light (past_line_light_only; the _bk8 "
                         "suites). Suffix _npcline / _npcline2 where it differs from the suite's")
    ap.add_argument("--npc_sweep", type=int, default=None, choices=[0, 1],
                    help="1: NPCs also place their body (a box) along their path, so the corners of a long car on a "
                         "turn see the cars there (TrafficConfig.npc_sweep); suffix _nsw")
    ap.add_argument("--npc_axles", type=int, default=None, choices=[0, 1],
                    help="1: NPC bodies sit with both axles on their path, so a turning car's tail does not swing "
                         "out (TrafficConfig.npc_axles); suffix _nax")
    ap.add_argument("--box_fix", type=int, default=None, choices=[0, 1],
                    help="1: the box rule also counts an NPC standing deep past its stop line, checks when an "
                         "NPC's route ends at its connector, and an NPC standing just over its line lets the cars "
                         "of the other signal groups clear the junction at its green (TrafficConfig.box_fix); "
                         "suffix _boxfix")
    ap.add_argument("--bike_defer", type=int, default=None, choices=[0, 1],
                    help="1: an NPC in a junction does not stop for where a bicycle braking for it will be "
                         "(TrafficConfig.bike_defer); suffix _bdf")
    ap.add_argument("--bike_hook", type=int, default=None, choices=[0, 1],
                    help="1: bicycles see the sides and corners of the cars, drop back when closer than their standing "
                         "distance, start clear of the cars and pass people waiting at a zebra's kerb closely "
                         "(TrafficConfig.bike_hook); suffix _hook")
    ap.add_argument("--bike_ego_sides", type=int, default=0, choices=[0, 1],
                    help="1: bicycles see the sides and corners of the ego too (TrafficConfig.bike_ego_sides); "
                         "suffix _egs")
    ap.add_argument("--corridor_mid", type=int, default=0, choices=[0, 1],
                    help="1: the NPCs' corridor check narrows the obstacles round the middle of the part of the path "
                         "it checks, so a slow NPC does not lose a car beside the start of its turn "
                         "(TrafficConfig.corridor_mid); suffix _cmid")
    ap.add_argument("--ped_turn_back", type=int, default=0, choices=[0, 1],
                    help="1: someone crossing in the middle of a road who is held up for 3 s by a car standing in front "
                         "of them walks back (TrafficConfig.ped_turn_back); suffix _ptb")
    ap.add_argument("--crosswalks", type=float, default=None,
                    help="crosswalks at signals: the chance that a person at a two-phase signal's road end crosses on "
                         "the zebra with the pedestrian light; turning cars give way (TrafficConfig.crosswalks; "
                         "default: the suite's, 0 for the existing ones); suffix _cw<P> when it differs")
    ap.add_argument("--bicycles", type=float, default=None,
                    help="bicycles per km of road (TrafficConfig.bicycles; 0: none, as in every evaluation before "
                         "them); suffix _bk<N>")
    ap.add_argument("--sidewalk_bikes", type=float, default=None,
                    help="bicycles per km of sidewalk (TrafficConfig.sidewalk_bikes, keisim/sidewalk_bikes.py; 0: none, "
                         "as in every evaluation before them); suffix _sw<N>")
    ap.add_argument("--bike_two_stage", type=float, default=0.0,
                    help="二段階右折: the weight of a two-stage right turn among the riders' choices at two-phase "
                         "signals (TrafficConfig.bike_two_stage; 0: none); suffix _ts<W>")
    ap.add_argument("--bike_overtake", type=int, default=0, choices=[0, 1],
                    help="cars and the expert pass bicycles over the centre line when the oncoming lane is clear "
                         "(TrafficConfig.bike_overtake); suffix _ot")
    ap.add_argument("--bike_visible", type=int, default=None, choices=[0, 1],
                    help="the expert counts only the riders the camera sees for its 巻き込み確認 and give-way "
                         "(EnvConfig.expert_bike_visible); suffix _bv")
    ap.add_argument("--bike_sweep", type=int, default=None, choices=[0, 1],
                    help="the expert's room beside a rider ahead counts its front corner off the path "
                         "(EnvConfig.expert_bike_sweep; default 0, the _bk8 suites 1); suffix _bs / _nobs")
    ap.add_argument("--cap_scale", type=int, default=None,
                    help="NPC count caps times this (default: CAP_SCALE of the town style; the parked suite 1); "
                         "suffix _cap<N>")
    ap.add_argument("--parked", type=float, default=None,
                    help="parked cars per km of kerb (TrafficConfig.parked, keisim/parked.py; 0: none, as in every "
                         "evaluation before them); suffix _pk<N>")
    ap.add_argument("--dart_out", type=float, default=None,
                    help="the chance that a parked car the route passes hides a child who runs out "
                         "(TrafficConfig.dart_out); suffix _do<P>")
    ap.add_argument("--expert_wait_back", type=float, default=0.0, metavar="M",
                    help="the expert waits M m short of each yielding connector's wait point (EnvConfig."
                         "expert_wait_back; NPCs unchanged); suffix _wb<M>")
    ap.add_argument("--expert_delay", type=float, default=0.0, metavar="S",
                    help="--agent expert only: its decisions reach the car S s late (a FIFO, for a model's late "
                         "decisions; evaluation only; see --expert_delay_mode); suffix _delay<S>")
    ap.add_argument("--expert_delay_mode", default="speed", choices=["speed", "action"],
                    help="--expert_delay: delay the expert's target speed (its path and the controller live, as for a "
                         "model) or its whole action, steering too (suffix _act)")
    ap.add_argument("--expert_b_comf", type=float, default=None, metavar="B",
                    help="the deceleration of the expert's stopping profiles, m/s^2 (EnvConfig.expert_b_comf; default "
                         "2.5; docs/longitudinal.md L2, evaluation only); suffix _bc<B>")
    ap.add_argument("--ctrl_jerk", type=float, nargs="+", default=None, metavar="X",
                    help="a jerk limit in the speed controller of the expert and of --agent model / onnx: J_UP J_DN "
                         "A_PASS [J_REL] - the wanted acceleration moves at most +J_UP / -J_DN m/s^3 while it is above "
                         "-A_PASS m/s^2 (harder braking passes); with J_REL braking is let go at J_REL m/s^3 instead "
                         "of J_UP (keisim/control.py SpeedController; default: none); suffix "
                         "_jerk<J_UP>-<J_DN>-<A_PASS>[-<J_REL>]")
    ap.add_argument("--soft_stop", type=float, nargs="*", default=None, metavar="X",
                    help="a softer end of a stop in the same controllers: V_SOFT A_SOFT V_HOLD (no values: 1.0 1.0 0.3) - "
                         "with a target of zero the car brakes at max(A_SOFT, 2 v) m/s^2 below V_SOFT m/s instead of "
                         "max(4, 2 v), and the full brake that holds it comes below V_HOLD m/s (default: 4 m/s^2 down "
                         "to 0.3 m/s); suffix _soft[<V_SOFT>-<A_SOFT>-<V_HOLD>]")
    ap.add_argument("--speed_decode", default=None, metavar="mean|qNN",
                    help="--agent model / onnx: how the target speed is read from the speed head's distribution, before "
                         "the safety layers - mean (default: as before) or a quantile of it, q10 .. q50 (q30: the "
                         "speed with 30 %% of the probability below; lower where the head is of two minds; a stop "
                         "probability over 0.5 still reads as 0; keipilot/safety.py, docs/longitudinal.md L4); "
                         "suffix _sd<qNN>")
    ap.add_argument("--signal_heads", default="large", choices=["large", "real", "none"],
                    help="KeiSim renderer: how the signal heads are drawn (none: not at all; the lights still work)")
    ap.add_argument("--step_log", default=None, metavar="DIR",
                    help="save every route's per-step log (t, s, v, reason, tl_gt, tl_pred, ...) to DIR/TOWN_EP.json")
    ap.add_argument("--long_log", default=None, metavar="DIR",
                    help="save every route's longitudinal log to DIR/TOWN_EP.json: per control step the action, the "
                         "expert's plan, its gap and the lead car's speed, the agent's target before and after the "
                         "safety layers and its speed distribution (LONG_KEYS; tools/long_report.py reads it). The "
                         "driving and --step_log are as without it")
    ap.add_argument("--only", nargs="+", default=None, metavar="TOWN:EP",
                    help="only these routes of the suite (e.g. 1018:9400), for checks on picked routes; give --out")
    args = ap.parse_args()
    if args.expert_delay and args.agent != "expert":
        ap.error("--expert_delay is for --agent expert only")
    if args.ctrl_jerk is not None and (len(args.ctrl_jerk) not in (3, 4) or min(args.ctrl_jerk) <= 0):
        ap.error("--ctrl_jerk takes J_UP J_DN A_PASS [J_REL], all above zero")
    if args.soft_stop is not None:
        if len(args.soft_stop) not in (0, 3):
            ap.error("--soft_stop takes no values or V_SOFT A_SOFT V_HOLD")
        args.soft_stop = list(args.soft_stop) or [1.0, 1.0, 0.3]
    if (args.ctrl_jerk or args.soft_stop) and args.agent == "remote":
        ap.error("--ctrl_jerk and --soft_stop are for the expert and --agent model / onnx (a remote agent has its own "
                 "controller)")
    if args.expert_b_comf is not None and args.expert_b_comf <= 0:
        ap.error("--expert_b_comf is above 0")
    if args.speed_decode == "mean":
        args.speed_decode = None
    if args.speed_decode is not None:
        from keipilot.safety import speed_decode_q
        try:
            speed_decode_q(args.speed_decode)
        except ValueError as e:
            ap.error(f"--speed_decode: {e}")
        if args.agent not in ("model", "onnx"):
            ap.error("--speed_decode is for --agent model / onnx (the expert has no speed head; a remote agent reads "
                     "its own)")
    try:
        MapError.parse(args.map_error or None)
    except ValueError as ex:
        ap.error(f"--map_error: {ex}")
    if args.local_map != "oracle" and args.guide != "fused":
        ap.error("--local_map is the fused guidance's: add --guide fused")
    if args.local_map == "model" and not (args.ground_ckpt or (args.agent == "model" and args.ckpt)):
        ap.error("--local_map model needs a model with the depth head: --ground_ckpt (or --agent model --ckpt)")
    if args.wide_see is not None and args.local_map == "oracle":
        ap.error("--wide_see is for the cameras' ground: add --local_map truth or model")
    if (map_error_tag(args.map_error) or args.guide != "route" or args.map_memory) and args.nav_map == "town":
        ap.error("--map_error and --guide map are for the road-level maps: add --nav_map road (or osm)")
    if args.agent == "onnx":            # an ONNX file does not say its rig: the caller gives it, the cameras must match
        if not args.onnx:
            ap.error("--agent onnx needs --onnx PATH")
        if args.rig is None:
            ap.error("--agent onnx needs --rig (the camera rig the model was trained on)")
        from keipilot.onnx_agent import onnx_n_cams
        from keisim.config import EnvConfig, set_camera_rig
        k, n = onnx_n_cams(args.onnx), len(set_camera_rig(EnvConfig(), args.rig).cameras)
        if k != n:
            ap.error(f"--onnx {args.onnx} takes {k} camera image(s), --rig {args.rig} has {n}")
    if args.act_delay < 0:
        ap.error("--act_delay is 0 or more control steps")
    if args.act_delay and args.agent == "expert":
        ap.error("--act_delay is for a driving agent (the expert's own: --expert_delay)")
    if args.realtime:
        if args.agent == "expert":
            ap.error("--realtime is for a driving agent")
        if args.act_delay or args.shadow or args.videos:
            ap.error("--realtime takes no --act_delay (its delay is the real one), --shadow or --videos")
        if args.workers is not None and args.workers != 1:
            ap.error("--realtime runs one worker (the wall clock is the PC's)")
        args.workers = 1
    if args.view is not None:
        if args.view <= 0:
            ap.error("--view HZ is more than 0")
        if args.workers is not None and args.workers != 1:
            ap.error("--view shows one run at a time: one worker")
        args.workers = 1
    remote_info = None
    if args.agent == "remote":          # the Pi's model: its rig from the caller, checked against its camera count
        if not args.remote or args.rig is None:
            ap.error("--agent remote needs --remote tcp://HOST:5555 and --rig (the camera rig the model was trained on)")
        if args.workers is not None and args.workers != 1:
            ap.error("--agent remote runs one worker (the Pi serves one PC and one episode at a time)")
        args.workers = 1
        if args.shadow and not args.onnx:
            ap.error("--shadow needs --onnx PATH (the Pi's ONNX file, on the PC)")
        from keipilot.remote import RemoteError, hello
        try:
            remote_info = hello(args.remote, timeout=args.remote_timeout)
        except RemoteError as ex:
            ap.error(str(ex))
        from keisim.config import EnvConfig, set_camera_rig
        k, n = remote_info["n_cams"], len(set_camera_rig(EnvConfig(), args.rig).cameras)
        if k != n:
            ap.error(f"the Pi's {remote_info['model']} takes {k} camera image(s), --rig {args.rig} has {n}")
        if args.shadow:
            from keipilot.onnx_agent import file_sha256
            # a Pi on the Hailo (pi_server.py --hailo): the file is the source its head and tail were cut from
            key = "source_sha256" if "source_sha256" in remote_info else "sha256"
            if file_sha256(args.onnx) != remote_info[key]:
                ap.error(f"--shadow: {args.onnx} is not the Pi's model ({remote_info['model']}"
                         + (f", cut from {remote_info['source']}" if key == "source_sha256" else "") + ")")
        print(f"remote {args.remote}: {remote_info['model']} on {remote_info['host']} ({remote_info['threads']} "
              f"threads, onnxruntime {remote_info['onnxruntime']}, code {remote_info['code']})", flush=True)
    elif args.shadow:
        ap.error("--shadow is for --agent remote")
    if args.workers is None:
        args.workers = 5
    if args.rig is None:
        from keipilot.agent import checkpoint_rig
        args.rig = checkpoint_rig(args.ckpt) if args.agent == "model" else "front"
    if args.osm_town and args.osm_bbox is None:
        from keisim.realworld import OSM_BOXES
        if args.osm_town not in OSM_BOXES:
            ap.error(f"--osm_town {args.osm_town}: not in keisim.realworld.OSM_BOXES, give --osm_bbox S W N E")
        args.osm_bbox = list(OSM_BOXES[args.osm_town])
    if args.osm_town:                   # real towns: mixed road kinds, two-phase signals, the long3 traffic rules
        SUITE_DEFAULTS["osm"] = {"town_style": "twophase", "jam_fixes": True, "blocked_timeout": 180.0}
        args.suite = "osm"
    dflt = {"route_length": 600.0, "max_steps": 4000, "town_style": "classic", "jam_fixes": 0, "blocked_timeout": 90.0,
            "via_ramp": 0, "via_right": 0, "via_nav": 0,
            "crosswalks": 0.0, "bicycles": 0.0, "sidewalk_bikes": 0.0, "bike_visible": 0, "npc_past_line": 0, "bike_sweep": 0,
            "npc_sweep": 0, "npc_axles": 0, "box_fix": 0, "bike_defer": 0, "bike_hook": 0,
            "parked": 0.0, "dart_out": 0.0, "cap_scale": 0, **SUITE_DEFAULTS.get(args.suite, {})}
    suite_style, suite_fixes, suite_timeout = dflt["town_style"], int(dflt["jam_fixes"]), dflt["blocked_timeout"]
    suite_cw, suite_bk, suite_bv = float(dflt["crosswalks"]), float(dflt["bicycles"]), int(dflt["bike_visible"])
    suite_sw = float(dflt["sidewalk_bikes"])
    suite_npc, suite_bs, suite_nsw = int(dflt["npc_past_line"]), int(dflt["bike_sweep"]), int(dflt["npc_sweep"])
    suite_nax, suite_bf, suite_bdf = int(dflt["npc_axles"]), int(dflt["box_fix"]), int(dflt["bike_defer"])
    suite_hook = int(dflt["bike_hook"])
    suite_pk, suite_do, suite_cap = float(dflt["parked"]), float(dflt["dart_out"]), int(dflt["cap_scale"])
    suite_len = float(dflt["route_length"])
    suite_nav = int(dflt["via_nav"])
    for k, v in dflt.items():
        if getattr(args, k) is None:
            setattr(args, k, v)
    if (map_error_tag(args.map_error) or args.guide != "route" or args.map_memory) and not args.via_nav:
        ap.error("--map_error and --guide map are for routes to a destination: add --via_nav 1 (or --suite nav)")
    if args.stop_at_goal and not args.via_nav:
        ap.error("--stop_at_goal is for routes to a destination: add --via_nav 1 (or --suite nav)")
    if args.tag:
        tag = args.tag
    elif args.agent == "expert":
        tag = "expert"
    elif args.agent == "onnx":
        tag = os.path.splitext(os.path.basename(args.onnx))[0] + "_onnx"     # runs/keipilot.onnx -> keipilot_onnx
    elif args.agent == "remote" and "source" in remote_info:     # the Hailo: keipilot_mc_drive.onnx's head and tail
        tag = os.path.splitext(remote_info["source"])[0] + "_hailo_pi"     # -> keipilot_mc_drive_hailo_pi
    elif args.agent == "remote":
        tag = os.path.splitext(remote_info["model"])[0] + "_pi"            # the Pi's keipilot.onnx -> keipilot_pi
    elif os.path.basename(args.ckpt) in ("last.pt", "best.pt"):
        tag = os.path.basename(os.path.dirname(args.ckpt))      # runs/keipilot_dagger/last.pt -> keipilot_dagger
    else:
        tag = os.path.splitext(os.path.basename(args.ckpt))[0]  # runs/keipilot.pt -> keipilot
    if args.brake_hold:
        tag += "_hold"
    if args.red_hold:
        tag += "_red"
    if args.start_hold:
        tag += "_start"
    if args.yield_hold is not None:
        tag += "_yh" + "".join(f"_{x:g}" for x in args.yield_hold)
    if args.yield_visible:
        tag += "_yv"
    if args.hidden_cars:
        tag += "_hc"
    if args.osm_town:
        jobs = [(args.osm_town, args.episode0 + e) for e in range(args.routes)]
    else:
        jobs = SUITES[args.suite]
    if args.only:
        if not args.out:
            ap.error("--only needs --out (a part of the suite must not take the suite's file name)")
        keep = {tuple(int(x) for x in r.split(":")) for r in args.only}
        jobs = [j for j in jobs if tuple(j) in keep]
    suffix = ("_dense" if args.dense else "") + ("" if args.weather == "random" else f"_{args.weather}") + \
        ("_keiview" if args.renderer == "keiview" else "") + \
        ("_kvdetail" if args.renderer == "keiview" and args.keiview_roads == "detail" else "") + \
        ("_kvpeds" if args.renderer == "keiview" and args.keiview_peds == "detail" else "") + \
        ("" if args.town_style == suite_style else f"_{args.town_style}") + \
        ("" if int(args.jam_fixes) == suite_fixes else ("_jamfix" if args.jam_fixes else "_nojamfix")) + \
        ("" if args.blocked_timeout == suite_timeout else f"_wait{args.blocked_timeout:.0f}") + \
        (f"_pat{args.ego_patience:g}" if args.ego_patience else "") + \
        ("" if int(args.npc_past_line) == suite_npc else ({0: "_nonpcline", 1: "_npcline", 2: "_npcline2"}[int(args.npc_past_line)])) + \
        ("" if int(args.npc_sweep) == suite_nsw else ("_nsw" if args.npc_sweep else "_nonsw")) + \
        ("" if int(args.npc_axles) == suite_nax else ("_nax" if args.npc_axles else "_nonax")) + \
        ("" if int(args.box_fix) == suite_bf else ("_boxfix" if args.box_fix else "_noboxfix")) + \
        ("" if int(args.bike_defer) == suite_bdf else ("_bdf" if args.bike_defer else "_nobdf")) + \
        ("" if int(args.bike_hook) == suite_hook else ("_hook" if args.bike_hook else "_nohook")) + \
        ("_egs" if args.bike_ego_sides else "") + ("_cmid" if args.corridor_mid else "") + \
        ("_ptb" if args.ped_turn_back else "") + \
        ("" if args.crosswalks == suite_cw else f"_cw{args.crosswalks:g}") + \
        ("" if args.bicycles == suite_bk else f"_bk{args.bicycles:g}") + \
        ("" if args.sidewalk_bikes == suite_sw else f"_sw{args.sidewalk_bikes:g}") + \
        (f"_ts{args.bike_two_stage:g}" if args.bike_two_stage else "") + ("_ot" if args.bike_overtake else "") + \
        ("" if int(args.bike_visible) == suite_bv else ("_bv" if args.bike_visible else "_nobv")) + \
        ("" if int(args.bike_sweep) == suite_bs else ("_bs" if args.bike_sweep else "_nobs")) + \
        ("" if args.parked == suite_pk else f"_pk{args.parked:g}") + \
        ("" if args.dart_out == suite_do else f"_do{args.dart_out:g}") + \
        ("" if int(args.cap_scale) == suite_cap else f"_cap{args.cap_scale}") + \
        (f"_wb{args.expert_wait_back:g}" if args.expert_wait_back else "") + \
        (f"_bc{args.expert_b_comf:g}" if args.expert_b_comf is not None else "") + \
        ("_jerk" + "-".join(f"{x:g}" for x in args.ctrl_jerk) if args.ctrl_jerk else "") + \
        (("_soft" + ("" if args.soft_stop == [1.0, 1.0, 0.3] else "-".join(f"{x:g}" for x in args.soft_stop)))
         if args.soft_stop else "") + \
        (f"_sd{args.speed_decode}" if args.speed_decode else "") + \
        ("" if int(args.via_nav) == suite_nav else ("_nav" if args.via_nav else "_nonav")) + \
        ("" if args.nav_map == "town" else f"_nav{args.nav_map}") + ("_reroute" if args.reroute else "") + \
        (f"_me{map_error_tag(args.map_error)}" if map_error_tag(args.map_error) else "") + \
        (f"_ms{args.map_seed}" if args.map_seed else "") + ("" if args.guide == "route" else f"_guide{args.guide}") + \
        ("_memory" if args.map_memory else "") + ("" if args.local_map == "oracle" else f"_lm{args.local_map}") + \
        ("" if args.wide_see is None else f"_wide{args.wide_see:g}") + ("_stop" if args.stop_at_goal else "") + \
        (f"_delay{args.expert_delay:g}" if args.expert_delay else "") + \
        ("_act" if args.expert_delay and args.expert_delay_mode == "action" else "") + \
        (f"_ad{args.act_delay}" if args.act_delay else "") + ("_rt" if args.realtime else "") + \
        ("" if args.signal_heads == "large" else f"_sig{args.signal_heads}")
    # the failure logs of a run at another route length go to a folder of their own: the routes keep their town and
    # episode, so (round 13) parked at 600 m wrote over the 2.5 km logs of the same routes; the output file's name
    # (--out) stays the caller's choice, as before
    flen = "" if args.route_length == suite_len else f"_{args.route_length:g}m"
    if args.osm_town:
        suffix = suffix.replace("_twophase", "")
        fail_dir = os.path.join("runs", "failures", args.osm_town, f"{tag}{suffix}{flen}")
    else:
        fail_dir = os.path.join("runs", "failures", f"{tag}_{args.suite}{suffix}{flen}")
    a = {"agent": args.agent, "ckpt": args.ckpt,
         **({"onnx": args.onnx, "onnx_threads": args.onnx_threads} if args.agent == "onnx" else {}),
         **({"remote": args.remote, "remote_timeout": args.remote_timeout, "shadow": bool(args.shadow),
             **({"onnx": args.onnx, "onnx_threads": args.onnx_threads} if args.shadow else {})}
            if args.agent == "remote" else {}),
         "route_length": args.route_length, "weather": args.weather,
         "max_steps": args.max_steps, "videos": args.videos, "video_dir": args.video_dir, "tag": tag,
         "dense": args.dense, "renderer": args.renderer, "keiview_roads": args.keiview_roads, "keiview_peds": args.keiview_peds,
         "fail_dir": fail_dir, "signal_heads": args.signal_heads, "step_log": args.step_log,
         "brake_hold": args.brake_hold,
         "yield_hold": None if args.yield_hold is None else (tuple(args.yield_hold) or True),
         "red_hold": args.red_hold, "start_hold": args.start_hold, "town_style": args.town_style,
         "jam_fixes": bool(args.jam_fixes),
         "blocked_timeout": args.blocked_timeout, "osm_bbox": args.osm_bbox, "yield_visible": bool(args.yield_visible),
         "rig": args.rig, "ego_patience": args.ego_patience, "via_ramp": bool(args.via_ramp),
         **({"via_right": True} if args.via_right else {}),
         **({"via_nav": True} if args.via_nav else {}),
         **({"nav_map": args.nav_map} if args.nav_map != "town" else {}),
         **({"reroute": True} if args.reroute else {}),
         **({"map_error": str(MapError.parse(args.map_error))} if map_error_tag(args.map_error) else {}),
         **({"map_seed": args.map_seed} if args.map_seed else {}),
         **({"guide": args.guide} if args.guide != "route" else {}),
         **({"map_memory": args.map_memory} if args.map_memory else {}),
         **({"local_map": args.local_map} if args.local_map != "oracle" else {}),
         **({"ground_ckpt": args.ground_ckpt} if args.local_map == "model" and args.ground_ckpt else {}),
         **({"wide_see": args.wide_see} if args.wide_see is not None else {}),
         **({"stop_at_goal": True} if args.stop_at_goal else {}),
         "npc_past_line": int(args.npc_past_line), "npc_sweep": bool(args.npc_sweep), "npc_axles": bool(args.npc_axles),
         "box_fix": bool(args.box_fix), "bike_defer": bool(args.bike_defer), "bike_hook": bool(args.bike_hook),
         **({"bike_ego_sides": True} if args.bike_ego_sides else {}),
         **({"corridor_mid": True} if args.corridor_mid else {}),
         **({"ped_turn_back": True} if args.ped_turn_back else {}),
         "crosswalks": args.crosswalks,
         "bicycles": args.bicycles,
         **({"sidewalk_bikes": args.sidewalk_bikes} if args.sidewalk_bikes else {}),
         **({"bike_two_stage": args.bike_two_stage} if args.bike_two_stage else {}),
         **({"bike_overtake": True} if args.bike_overtake else {}),
         "bike_visible": bool(args.bike_visible), "bike_sweep": bool(args.bike_sweep), "parked": args.parked,
         "dart_out": args.dart_out, "cap_scale": int(args.cap_scale),
         **({"expert_wait_back": args.expert_wait_back} if args.expert_wait_back else {}),
         **({"hidden_cars": True} if args.hidden_cars else {}),
         **({"expert_delay": args.expert_delay, "expert_delay_mode": args.expert_delay_mode}
            if args.expert_delay else {}),
         **({"act_delay": args.act_delay} if args.act_delay else {}),
         **({"realtime": True} if args.realtime else {}),
         **({"view": args.view} if args.view else {}),
         **({"long_log": args.long_log} if args.long_log else {}),
         **({"expert_b_comf": args.expert_b_comf} if args.expert_b_comf is not None else {}),
         **({"ctrl_jerk": list(args.ctrl_jerk)} if args.ctrl_jerk else {}),
         **({"soft_stop": list(args.soft_stop)} if args.soft_stop else {}),
         **({"speed_decode": args.speed_decode} if args.speed_decode else {})}
    t0 = time.time()
    ctx = mp.get_context("spawn")
    with ctx.Pool(args.workers) as pool:
        results = []
        for m in pool.imap(run_route, [(j, a, i) for i, j in enumerate(jobs)]):
            results.append(m)
            print(f"town {m['town']} ep {m['episode']}: {m['status']:>20} DS={m['DS']:.2f} RC={m['RC']:.2f} "
                  f"inf={[i['type'] for i in m['infractions']]} ({m['wall']:.0f}s)", flush=True)
    s = summarize(results)
    if args.agent == "remote":
        s.update(remote_summary(results, remote_info))
    if args.realtime:
        s.update(realtime_summary(results))
    print(json.dumps(s, indent=1))
    out = args.out or (f"runs/eval/{args.osm_town}/{tag}{suffix}.json" if args.osm_town
                       else f"runs/eval/{tag}_{args.suite}{suffix}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump({"summary": s, "results": results, "args": vars(args), "time": time.time() - t0}, f, indent=1)
    print("saved", out, f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
