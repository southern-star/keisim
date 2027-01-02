#!/usr/bin/env python3
"""Collect training data in KeiSim.

mode=expert : the privileged expert drives, with DART-style steering/throttle
              noise injection (labels stay the expert's corrective plan) and
              virtual camera-rig perturbations (render from a displaced rig,
              re-express labels in that frame).
mode=dagger : a trained KeiPilot drives (on-policy states), the expert labels.

--curve_scenes P: a town is, with probability P, a random winding road with guardrails and (mostly) no paint
(keisim/curve_course.py scene_town: where KeiPilot is pulled towards a guardrail in tight curves). Its episodes drive
a random stretch either way with no other traffic, the target point 50 m ahead; every frame there is in focus.

--renderer next --training_towns FROM TO: the training town as KeiSim Next draws it (web/next/README.md, 教材集め).
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import multiprocessing as mp
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dataclasses import asdict  # noqa: E402

from keisim.config import CAMERA_RIGS, CMD_LEFT, TL_NONE, TL_RED, EnvConfig, set_camera_rig  # noqa: E402
from keisim.env import KeiEnv  # noqa: E402
from keipilot.data import STAND_CAP, ShardWriter, stand_update, write_meta  # noqa: E402
from keisim.config import TOWN_STYLES, town_config  # noqa: E402
from keisim.expert import LABEL_VERSION  # noqa: E402
from keisim.navigation import NoRouteError  # noqa: E402
from keisim.render.next import MOODS, mood_name  # noqa: E402
from keisim.realworld import OSM_BOXES  # real towns: name -> box (south, west, north, east)  # noqa: E402
from keisim.traffic import YIELD_GAP  # noqa: E402

REASONS = {"cruise": 0, "curve": 1, "vehicle": 2, "pedestrian": 3, "red_light": 4, "junction_blocked": 5, "yield": 6,
           "crossing": 7, "stop_sign": 8, "crosswalk": 9, "bicycle": 10, "parked": 11, "goal": 12}
WEATHERS = {"noon": 0, "cloudy": 1, "sunset": 2, "fog": 3,
            **{mood_name(k): 10 + k for k in range(len(MOODS))}}          # 10 ...: the hours and weathers of KeiSim Next


class Perturbation:
    """Occasional smooth steering bumps and throttle/brake glitches."""

    def __init__(self, rng, steer_rate=1 / 5.0, lon_rate=1 / 14.0):
        self.rng = rng
        self.steer_rate, self.lon_rate = steer_rate, lon_rate
        self.s_t = self.s_T = self.s_A = 0.0
        self.s_on = False
        self.l_t = self.l_T = 0.0
        self.l_on = False
        self.l_mode = 0

    def __call__(self, a, dt):
        a = np.array(a, float)
        rng = self.rng
        if not self.s_on and rng.random() < self.steer_rate * dt:
            self.s_on, self.s_t = True, 0.0
            self.s_T = rng.uniform(0.6, 1.8)
            self.s_A = rng.uniform(0.08, 0.38) * rng.choice([-1, 1])
        if self.s_on:
            a[0] = np.clip(a[0] + self.s_A * math.sin(math.pi * self.s_t / self.s_T), -1, 1)
            self.s_t += dt
            self.s_on = self.s_t < self.s_T
        if not self.l_on and rng.random() < self.lon_rate * dt:
            self.l_on, self.l_t = True, 0.0
            self.l_T = rng.uniform(0.5, 1.5)
            self.l_mode = int(rng.integers(2))
        if self.l_on:
            if self.l_mode == 0:     # coast
                a[1], a[2] = 0.0, 0.0
            else:                    # extra throttle
                a[1], a[2] = max(a[1], 0.5), 0.0
            self.l_t += dt
            self.l_on = self.l_t < self.l_T
        return a


class StandPert:
    """--stand_pert: at that share of the route's priority junctions the car brakes to a stand somewhere from
    `before` m ahead of the junction to `after` m past it, where the expert drives on slowly (a reason in REASONS,
    under v_max) and no car with priority is near, stands for --stand_hold s and is then handed back. In the data a
    car standing at a junction was nearly always waiting for a car with priority, so the standing inputs (speed 0,
    stand_m 0) themselves said "wait": KeiView's phantom stands never ended. These frames carry the expert's "go"."""

    REASONS = ("crossing", "cruise", "curve")

    def __init__(self, env, rng, p, hold, before=12.0, after=5.0, v_max=5.0):
        self.rng, self.hold, self.v_max = rng, hold, v_max
        town = env.world.town
        self.at = sorted(float(rng.uniform(j["s_in"] - before, j["s_out"] + after)) for j in env.route.junctions
                         if not j["signalized"] and len(town.junctions[j["junction"]].arms) >= 3 and rng.random() < p)
        self.on = self.tail = False
        self.left = 0.0                                     # s of standing still left

    def __call__(self, env, a, dt):
        """The action to apply instead of the driver's `a`, and whether this step belongs to a stand (the brake,
        the stand, and the start until the car is moving again)."""
        e, plan = env.world.ego, env.plan
        if not (self.on or self.tail) and self.at and env.s_ego >= self.at[0]:
            while self.at and env.s_ego >= self.at[0]:
                self.at.pop(0)
            tta = plan.get("yield_tta", np.nan)
            if plan["reason"] in self.REASONS and plan["target_speed"] > 2.0 and e.v < self.v_max and \
                    not (np.isfinite(tta) and tta < 6.0):
                self.on, self.left = True, float(self.rng.uniform(*self.hold))
                return self(env, a, dt)
        if self.on:
            a = np.array(a, float)
            a[1], a[2] = 0.0, (0.6 if e.v > 0.05 else 1.0)
            if e.v <= 0.05:
                self.left -= dt
                self.on = self.left > 0
                self.tail = not self.on
            return a, True
        if self.tail:
            self.left -= dt
            self.tail = e.v < 1.0 and self.left > -3.0
            return a, True
        return a, False


class ParkedStand(StandPert):
    """--stand_parked: behind that share of the parked cars the expert is about to pass (Expert.parked_scan: set off to
    pass them), the car brakes to a stand with its front bumper `near` m before them, stands for --stand_hold s and is
    then handed back. The expert waits behind parked cars for the oncoming lane, but moves off the moment it is clear:
    a car standing behind them was nearly always waiting (round 17's sets: 360 frames against 71), and mc22p stood
    there for good, nobody coming (docs/roadmap.md 2r). These frames carry the expert's "go" and its way out.
    out (--stand_parked_out): that share of the stands is made on the way out round them instead, where mc26p stood in
    KeiView (roadmap 2s): two in three part of the way over to the right (PART of what the pass needs) with the parked
    car still ahead, the others beside it, the front bumper up to BESIDE m past its rear."""

    PART = (0.05, 0.3)                                      # (it goes on moving over while it brakes)
    BESIDE = 6.0

    def __init__(self, env, rng, p, hold, near=(2.5, 12.0), brake=3.0, out=0.0):
        self.rng, self.p, self.hold, self.near, self.brake, self.out = rng, p, hold, near, brake, out
        self.want = {}                                      # group -> where to stand behind it (m; None: not there)
        self.want_out = {}                                  # group -> ("part", share of `need`) or ("beside", m)
        self.at = []
        self.on = self.tail = False
        self.left = 0.0

    def __call__(self, env, a, dt):
        e, plan = env.world.ego, env.plan
        if not (self.on or self.tail) and self.want_out:
            for o in env.expert.last_parked or ():
                w = self.want_out.get(o["g"])
                if w is None or not o["go"] or plan["target_speed"] <= 2.0:
                    continue
                if w[0] == "part":
                    hit = o["ahead"] > 0.0 and -env.lat >= w[1] * o["need"]
                else:
                    hit = o["ahead"] - e.v ** 2 / (2 * self.brake) <= -w[1]
                if hit:
                    del self.want_out[o["g"]]
                    self.on, self.left = True, float(self.rng.uniform(*self.hold))
                    break
        if not (self.on or self.tail):
            o = min((o for o in env.expert.last_parked or () if o["ahead"] > 0.0), key=lambda o: o["ahead"], default=None)
            if o is not None and o["go"] and plan["target_speed"] > 2.0:
                if o["g"] not in self.want:
                    self.want[o["g"]] = float(self.rng.uniform(*self.near)) if self.rng.random() < self.p else None
                    if self.want[o["g"]] is not None and self.out > 0 and self.rng.random() < self.out:
                        self.want[o["g"]] = None
                        self.want_out[o["g"]] = ("part", float(self.rng.uniform(*self.PART))) \
                            if self.rng.random() < 2 / 3 else ("beside", float(self.rng.uniform(0.5, self.BESIDE)))
                d = self.want[o["g"]]
                if d is not None and o["ahead"] - e.v ** 2 / (2 * self.brake) <= d:
                    self.want[o["g"]] = None
                    self.on, self.left = True, float(self.rng.uniform(*self.hold))
        return super().__call__(env, a, dt)


def lead_past(env, o):
    """m the rear of the nearest car ahead in the ego's lane is past the group of parked cars `o` (an entry of
    Expert.last_parked; < 0: still behind or beside them); None: no car ahead in that lane."""
    tr, G = env.world.traffic, o["G"]
    s_me = G["s_lo"] - (o["ahead"] + env.world.ego.LENGTH / 2)
    rear = [float(tr.s[j]) - float(tr.dims[j, 0]) / 2 - G["s_hi"] for j in tr.cars_by_lane().get(o["lane"].id, ())
            if float(tr.s[j]) > s_me]
    return min(rear) if rear else None


def wait_cause(env, o):
    """Why the expert does not pass the parked cars `o` yet (Expert.parked_scan's checks): "car", the car ahead is still
    behind or beside them; "after", it is past them but not PK_OUT + PK_EXIT = 28 m yet, the oncoming cars set off again
    once it is 8 m past; "oncoming", no car ahead there, so the oncoming lane. None: the expert passes them."""
    from keisim.parked import PK_EXIT, PK_OUT
    if o["go"]:
        return None
    d = lead_past(env, o)
    return "oncoming" if d is None or d >= PK_OUT[1] + PK_EXIT else "after" if d >= 0.0 else "car"


def next_parked(env):
    """The nearest group of parked cars ahead of the front bumper (an entry of Expert.last_parked) or None."""
    return min((o for o in env.expert.last_parked or () if o["ahead"] > 0.0), key=lambda o: o["ahead"], default=None)


class ParkedLate:
    """--parked_late: a driver who follows the car ahead out round parked cars although it is not their turn. Where the
    expert waits because that car has only just passed them (wait_cause "after"), with probability p the car goes the
    way the expert would pass them for HOLD s, until it is OUT m out to the right, 2.5 m behind them or the expert goes,
    then the expert has it back and stops. The expert never moves out before it may go, so round 25's frames show no
    moving car part of the way out that must stop, which is where mc26p and mc27p end up nose to nose with the oncoming
    car (roadmap 2u). The labels stay the expert's: wait, in the lane. One draw per group, from a random stream of its
    own (the episode's seed): the other streams are the same with and without it."""

    HOLD, OUT = (1.0, 2.5), (0.3, 1.1)
    FROM, V_MIN = (6.0, 16.0), 2.0                          # m behind the parked cars, m/s, where it begins
    STUCK = 8.0                                             # s standing out there after which the drive is given up

    def __init__(self, env, p):
        self.rng, self.p = np.random.default_rng([int(env.episode_seed) % (1 << 63), 28]), p
        self.seen, self.now, self.n, self.stood = set(), None, 0, 0.0

    @property
    def stuck(self):
        """The car has stood out there too long: often nose to nose with an oncoming car, for good."""
        return self.stood > self.STUCK

    def __call__(self, env, a, dt):
        e, o = env.world.ego, next_parked(env)
        self.stood = self.stood + dt if self.n and o is not None and e.v < 0.1 and -env.lat > self.OUT[0] else 0.0
        if self.now is None and o is not None and not o["go"] and o["g"] not in self.seen and e.v > self.V_MIN and \
                self.FROM[0] < o["ahead"] <= self.FROM[1] and wait_cause(env, o) == "after":
            self.seen.add(o["g"])
            if self.rng.random() < self.p:
                self.now, self.n = [o["g"], float(self.rng.uniform(*self.OUT)), float(self.rng.uniform(*self.HOLD))], self.n + 1
        if self.now is None:
            return a
        g, out, left = self.now
        if o is None or o["g"] != g or o["go"] or o["ahead"] < 2.5 or -env.lat >= out or left <= 0.0:
            self.now = None
            return a
        self.now[2] -= dt
        way = [dict(q, go=True) if q["g"] == g else q for q in env.expert.last_parked]
        path = env.expert.path_local(env.route, env.s_ego, e.pose, env.expert.last_bikes, way)
        return env.follower(path, min(max(e.v, 3.0), 5.5), e.v, dt)


class ParkedWaits:
    """--parked_wait_keep: whether a frame belongs to parked cars the ego has had to wait for although no car is behind or
    beside them any more: from the first moment the expert waits there (within PK_DECIDE of them, wait_cause "after" or
    "oncoming") until it is past them, setting off again included. Waiting for the car ahead to pass them is no such
    moment: the models do that (roadmap 2u). Called once per control step."""

    def __init__(self):
        self.at = set()

    def __call__(self, env):
        from keisim.parked import PK_DECIDE
        L = env.expert.last_parked or ()
        self.at = {g for g in self.at if any(o["g"] == g for o in L)} | {
            o["g"] for o in L if 0.0 < o["ahead"] <= PK_DECIDE and wait_cause(env, o) in ("after", "oncoming")}
        return any(o["g"] in self.at and o["behind"] < 1.0 for o in L)


def random_offset(rng, virtual_prob):
    """Virtual camera displacement (lateral m, yaw rad, pitch) or None."""
    if rng.random() < virtual_prob:
        return (float(rng.uniform(-1.2, 1.2)), float(np.radians(rng.uniform(-9, 9))), 0.0)
    return None


LEAD_TURN_DEG = 30.0          # --focus_lead_edge: a route turning this much over the next 15 m is a curve


def route_turn_deg(path, ahead=15.0):
    """Heading change of the expert's path (local waypoints every 2 m from 2 m) over the next `ahead` m, measured as
    in tools/fov_log.py; the repeated last waypoint at the end of a route is skipped."""
    seg = np.diff(np.asarray(path, float)[:, :2], axis=0)
    ln = np.hypot(seg[:, 0], seg[:, 1])
    seg, ln = seg[ln > 0.1], ln[ln > 0.1]
    if not len(seg):
        return 0.0
    hd = np.unwrap(np.arctan2(seg[:, 1], seg[:, 0]))
    cum = np.concatenate([[0.0], np.cumsum(ln)])[:-1]
    return float(np.degrees(hd[min(int(np.searchsorted(cum, ahead)), len(hd) - 1)] - hd[0]))


def corners_outside_fov(cam, ego_pose, lead_xy, lead_yaw, half_l, half_w, height=0.7):
    """True when a corner of a vehicle's footprint, at `height` (tail lights), projects outside the camera's
    horizontal FOV or lies beside or behind the camera. Pinhole at the camera mount (cam.x, cam.y, cam.z), pitched
    down by cam.pitch_deg, as in tools/fov_log.py (it matches KeiSim's segmentation of the vehicle to about a pixel)."""
    x, y, yaw = ego_pose
    c, s = math.cos(yaw), math.sin(yaw)
    cx, cy = x + cam.x * c - cam.y * s, y + cam.x * s + cam.y * c
    sp, cp = math.sin(math.radians(cam.pitch_deg)), math.cos(math.radians(cam.pitch_deg))
    lim = math.tan(math.radians(cam.fov_deg) / 2)
    oc, os_ = math.cos(lead_yaw), math.sin(lead_yaw)
    for a, b in ((half_l, half_w), (half_l, -half_w), (-half_l, half_w), (-half_l, -half_w)):
        dx = lead_xy[0] + a * oc - b * os_ - cx
        dy = lead_xy[1] + a * os_ + b * oc - cy
        fwd, left = dx * c + dy * s, -dx * s + dy * c
        depth = fwd * cp - (height - cam.z) * sp
        if depth <= 0.05 or abs(left / depth) > lim:
            return True
    return False


def lead_at_edge(env, plan, max_gap):
    """--focus_lead_edge: a vehicle leads the expert within max_gap m, and it is partly outside the camera's view or
    the route turns LEAD_TURN_DEG or more over the next 15 m (where KeiPilot v0.7 followed too closely)."""
    o = plan.get("lead_owner", -1)
    if o < 0 or not plan["gap"] < max_gap:
        return False
    tr, e = env.world.traffic, env.world.ego
    if corners_outside_fov(env.cfg.camera, (e.x, e.y, e.yaw), tr.xy[o], tr.yaw[o], tr.dims[o, 0] / 2, tr.dims[o, 1] / 2):
        return True
    return abs(route_turn_deg(plan["path"])) >= LEAD_TURN_DEG


RAMP_LEAD = 40.0              # --focus_ramp / --ramp_early_drop: m before the route's change into a ramp
RAMP_EARLY = 0.5              # --ramp_early_drop: m toward the ramp ahead of the route's path into it


CW_FOCUS_BEHIND = 2.0         # --focus_crosswalk: m the ego's front may be past a zebra's start and still count
CW_FOCUS_REACH = 8.0          # --focus_crosswalk: s within which someone on the zebra (or setting off) reaches the ego's
#                               stretch of it (Pedestrians.crosswalk_blocked with this horizon instead of CW_REACH)


def crosswalk_near(env, ahead):
    """--focus_crosswalk: a zebra at the exit of a junction the route goes through (Route.zebras), from `ahead` m
    ahead of the ego's front to just past its start, where someone on it or setting off from its kerb gets to the
    ego's stretch of it within CW_FOCUS_REACH s: slowing down for them, waiting and setting off again (crosswalks at
    signals). Not the zebra before a junction, which people mostly cross while the ego waits at its red light."""
    pd, t, rt = env.world.peds, env.world.t, env.route
    if not pd.cw_on:
        return False
    if getattr(rt, "_zebra_kinds", None) is None:
        rt._zebra_kinds = [kind for _, kind, _ in rt.zebras(env.world.town)]
    s_front = env.s_ego + env.world.ego.LENGTH / 2
    for (s0c, _, ci, u0, u1, _), kind in zip(rt.crossings, rt._zebra_kinds):
        d = s0c - s_front
        if d > ahead:
            break
        if kind == "exit" and d >= -CW_FOCUS_BEHIND and pd.crosswalk_blocked(ci, u0, u1, t, CW_FOCUS_REACH):
            return True
    return False


PP_AHEAD = 30.0               # people_kind: m the zebra past the turn may be ahead of the ego's front
PP_BEFORE = 15.0              # --people_plain_keep: m before the zebra from which the way up to the people is kept
PP_AFTER = 1.5                # --people_plain_keep: s after such a frame that are kept too


def turn_zebra(env):
    """The turn ("left", "right") whose exit zebra (Route.zebras) is the next zebra from PP_AHEAD m ahead of the ego's
    front to CW_FOCUS_BEHIND m behind it; None: there is none, or it is another kind (straight on, before a
    junction)."""
    rt, s_front = env.route, env.s_ego + env.world.ego.LENGTH / 2
    if getattr(rt, "_zebra_turns", None) is None:
        rt._zebra_turns = [turn if kind == "exit" else None for _, kind, turn in rt.zebras(env.world.town)]
    for c, turn in zip(rt.crossings, rt._zebra_turns):
        d = c[0] - s_front
        if d > PP_AHEAD:
            return None
        if d >= -CW_FOCUS_BEHIND and turn is not None:
            return turn if turn in ("left", "right") else None
    return None


def people_kind(env, plan):
    """People past a turn: (what the frame shows, the turn) where the expert slows or stands for people (its reason
    crosswalk or pedestrian) with the zebra at the exit of a left or right turn ahead (turn_zebra). "stop": the car moves
    (1 m/s or more) and is told to stand (< 0.5 m/s); "slow": it moves and is told less than its speed; "wait": it
    stands (< 1 m/s) and is to stay. None: none of these."""
    if plan["reason"] not in ("crosswalk", "pedestrian"):
        return None
    v, vt = env.world.ego.v, plan["target_speed"]
    kind = ("stop" if vt < 0.5 else "slow" if vt < v - 0.5 else None) if v >= 1.0 else "wait" if vt < 0.5 else None
    turn = turn_zebra(env) if kind else None
    return (kind, turn) if turn else None


class PeopleLate:
    """--people_late: a driver who sees people past a turn late. The first time the expert slows for them at a turn
    (people_kind, at 2 m/s or more), with probability p the car keeps its speed for HOLD s, then the expert has it
    back. The expert slows in good time, so its frames hardly ever show a moving car that must stop at once, which is
    where KeiPilot runs on (roadmap 2s)."""

    HOLD = (0.5, 1.2)

    def __init__(self, rng, p):
        self.rng, self.p = rng, p
        self.near, self.left, self.n = False, 0.0, 0

    def __call__(self, env, a, dt):
        if turn_zebra(env) is None:
            self.near = False
        elif not self.near and env.world.ego.v >= 2.0 and people_kind(env, env.plan):
            self.near = True                                # (one draw per turn)
            if self.rng.random() < self.p:
                self.left, self.n = float(self.rng.uniform(*self.HOLD)), self.n + 1
        if self.left <= 0.0:
            return a
        self.left -= dt
        a = np.array(a, float)
        a[1], a[2] = 0.25, 0.0
        return a


class PeopleKeep:
    """--people_plain_keep: which frames show people past a turn. Called once per control step: (people_kind, whether
    the frame belongs to such a scene). A scene is people_kind's frames, those up to PP_AFTER s after one (setting off
    again) and, while the car moves or is to move, the way up to people who get to the ego's stretch of the zebra
    within CW_FOCUS_REACH s (crosswalk_near); left and right turns only."""

    def __init__(self):
        self.t = self.t_stop = -1e9

    def __call__(self, env, plan):
        t = env.world.t
        k = people_kind(env, plan)
        if k:
            self.t = t
        return k, bool(k) or t - self.t <= PP_AFTER or (
            (env.world.ego.v > 0.5 or plan["target_speed"] > 0.5) and turn_zebra(env) is not None
            and crosswalk_near(env, PP_BEFORE))

    def new_stop(self, t):
        """Whether a kept "stop" frame at time t begins a moment of its own (3 s after the last one)."""
        new, self.t_stop = t - self.t_stop > 3.0, t
        return new


BK_FOCUS_AHEAD = 20.0         # m: bicycle_near for the report without --focus_bicycle
PK_FOCUS_AHEAD = 30.0         # m: parked_near for the report without --focus_parked
BK_FOCUS_BEHIND = 3.0         # --focus_bicycle: m a rider riding along may be behind the ego's rear and still count


def bicycle_near(env, plan, ahead):
    """--focus_bicycle: the expert's reason is "bicycle" (following one, passing one slowly, the 巻き込み確認 before a
    left turn), or a rider rides along the route (Expert.bike_scan) from BK_FOCUS_BEHIND m behind the ego's rear to
    `ahead` m ahead of its front: with expert_bike_visible one the camera sees (the riders the expert's rules count),
    without it any rider."""
    if plan["reason"] == "bicycle":
        return True
    bk = env.world.bikes
    scan = env.expert.last_bikes
    if bk is None or not bk.n or scan is None or len(scan["along"]) != bk.n:
        return False
    hl = env.world.ego.LENGTH / 2
    ds = scan["s"] - env.s_ego
    m = scan["along"] & scan["visible"] & (ds > -(hl + BK_FOCUS_BEHIND)) & (ds < hl + ahead)
    return bool(m.any())


def parked_near(env, plan, ahead):
    """--focus_parked: the expert's reason is "parked" (waiting behind a parked car, passing one slowly), a group of
    parked cars on the route is within `ahead` m of the front bumper (or beside the ego), or a child is running out
    (TrafficConfig.dart_out) within 30 m."""
    if plan["reason"] == "parked":
        return True
    w = env.world
    scan = env.expert.last_parked
    if scan and any(o["ahead"] < ahead and o["behind"] < 1.0 for o in scan):
        return True
    pd = w.peds
    for d in w.darts:
        if d[3] and pd.mode[d[0]] == pd.CROSS and np.hypot(*(pd.xy[d[0]] - w.ego.xy)) < 30.0:
            return True
    return False


def parked_kind(env, plan, reach=0.0):
    """What a frame by parked cars shows, for the report: pk_wait / pk_go, the car stands (< 0.3 m/s) behind parked
    cars and the expert waits there / drives on; pk_give, the expert slows or stands for an oncoming car that is out round
    parked cars on its side (Expert.parked_rules: reason parked, their passing stretch within 40 m); pk_narrow, on the way out round them (16-3 m before) in an alley (a lane under 2.9 m); None: none.
    reach (--parked_wait_reach; 0: such frames are None, as in rounds 25 to 27): pk_brake, the car moves, is within
    that many m behind them and the expert waits: --parked_plain_keep took them for plain driving."""
    from keisim.parked import PK_GIVE_REACH
    v = env.world.ego.v
    o = min((o for o in env.expert.last_parked or () if o["ahead"] > 0.0), key=lambda o: o["ahead"], default=None)
    if o is not None and o["ahead"] < 13.0 and v < 0.3:
        if plan["target_speed"] <= 0.5 and not o["go"]:
            return "pk_wait"
        return "pk_go" if o["go"] and plan["target_speed"] > 2.0 else None
    if o is not None and not o["go"] and v >= 0.3 and o["ahead"] <= reach:
        return "pk_brake"
    active = set(env.world.traffic.pk_go.values())
    if active and plan["reason"] == "parked" and (o is None or o["go"]):
        r, front = env.route, env.s_ego + env.world.ego.LENGTH / 2
        for k in range(r.lane_index_at(env.s_ego), r.lane_index_at(env.s_ego + 45.0) + 1):
            for g in env.world.parked.opp_groups.get(r.lanes[k], ()):
                d = float(r.offsets[k] - r.s0[k]) + env.world.parked.groups[g]["opp_zone"][0] - front
                if g in active and 0.0 < d < PK_GIVE_REACH and plan["target_speed"] < math.sqrt(2.0 * 2.5 * d):
                    return "pk_give"
    if o is not None and o["go"] and 3.0 < o["ahead"] < 16.0 and o["lane"].width < 2.9:
        return "pk_narrow"
    return None


def priority_near(env, ahead):
    """--focus_priority: the ego's front is within `ahead` m before a priority crossing without lights on its route
    (a 3+-arm junction that is not signalised: TownConfig.unsignalized, Sapporo), or in it."""
    w, r = env.world, env.route
    s_front = env.s_ego + w.ego.LENGTH / 2
    for j in r.junctions:
        if j["signalized"] or len(w.town.junctions[j["junction"]].arms) < 3:
            continue
        if j["s_in"] - ahead <= s_front and env.s_ego <= j["s_out"]:
            return True
    return False


def left_empty(env, plan):
    """--left_empty_keep: the ego drives up to or through a left turn that gives way, with nobody due within
    YIELD_GAP s."""
    return env.command() == CMD_LEFT and env.world.ego.v > 1.0 and plan.get("yield_tta", np.nan) >= YIELD_GAP


def arrow_near(env, plan, ahead):
    """--focus_arrow: the ego's lane has a lit right arrow (plan["arrow"]), or its next stop line within `ahead` m (or
    up to 3 m behind) is on a lane under a right arrow (Lane.arrow: the right-turn lanes of TownConfig.right_arrow)."""
    if plan.get("arrow"):
        return True
    s_front = env.s_ego + env.world.ego.LENGTH / 2
    for s_stop, lid in env.route.stops:
        d = s_stop - s_front
        if d < -3.0:
            continue
        return d <= ahead and bool(env.world.town.lanes[lid].arrow)
    return False


def ramp_state(env):
    """(near, early) of the ego against the ramps its route takes: near, from RAMP_LEAD m before the change into a
    ramp to the end of the ramp's junction (the acceleration lane's merge included); early, ahead of the route's path
    into the ramp (RAMP_EARLY m or more toward the ramp before or during that change). The expert changes over where
    the deceleration lane runs beside the lane, after its taper: a model that moves over in the taper gets a label
    back out of the ramp it is meant to take, and mc9 learned from those to stay out of it (11-05)."""
    T, rt, s = env.world.town, env.route, env.s_ego
    near = early = False
    for c in rt.changes:
        if T.lanes[c["to"]].kind == "ramp" and c["s_a"] - RAMP_LEAD <= s <= c["s_b"]:
            side = next(rp["side"] for rp in T.ramps if rp["lane"] == c["to"])
            near, early = True, early or env.lat * side >= RAMP_EARLY
    for j in rt.junctions:
        if T.lanes[j["lane"]].kind == "ramp" and j["s_in"] - RAMP_LEAD <= s <= j["s_out"]:
            near = True
    return near, early


def osm_spec(spec):
    """--osm_towns entry: NAME (a box of OSM_BOXES) or NAME:S,W,N,E."""
    name, _, box = spec.partition(":")
    return name, (tuple(float(x) for x in box.split(",")) if box else OSM_BOXES[name])


# per-worker counts (stats_wNN.json, saved with every shard so a resumed run keeps them): every recording step
# (steps_*) and the kept frames
PK_KINDS = ("pk_wait", "pk_go", "pk_give", "pk_narrow", "pk_brake")         # parked_kind
PK_AFTER = ("pk_after", "pk_after_moments", "pk_after_out", "parked_late", "parked_late_ended")     # wait_cause, ParkedLate
PP_KEYS = tuple(f"pp_{k}_{t}" for t in ("left", "right") for k in ("stop", "slow", "wait")) + \
    ("pp_stop_left_moments", "pp_stop_right_moments", "people_late")     # people_kind, PeopleLate
STAT_KEYS = ("steps", "steps_focus", "steps_lead_edge", "frames", "focus", "lead_edge", "lead_edge_vehicle",
             "lead_edge_tl_none", "lead_edge_tl_none_red", "steps_freeze", "freeze", "freezes", "stand_perts",
             "stand_pert", "steps_ramp", "ramp", "ramp_early_dropped",
             "scene", "crosswalk", "crosswalk_near", "bicycle", "bicycle_near", "parked", "parked_near",
             "priority_near", "left_empty_dropped", "arrow", "nav_episodes", "nav_map_episodes", "nav_no_route", "nav_arrived", "goal",
             "stand_parked", "plain_dropped", "turn_scenes") + tuple(k + s for k in PK_KINDS for s in ("", "_moments")) + PP_KEYS + PK_AFTER
FREEZE_REASONS = ("curve", "cruise")    # --freeze_reasons: the expert drives on along the road, no one to wait for


def record(env, writer, rng, v_prob, weather_id, virtual_prob, offset=False, rgb=None, seg=None, prev=None,
           stand_m=np.nan, depth=False, route_input=False):
    """offset=False: draw a random virtual camera for this frame; else use the given one (None = real camera).
    rgb/seg: an already rendered frame for that camera; prev: its frame `--history` s earlier.
    stand_m: metres the ego has driven since it last stood (keipilot.data.stand_update).
    Camera rigs: every camera of the rig is rendered on the same (displaced) rig and stored.
    depth (--depth, KeiView): every camera's depth image is rendered with the frame and stored.
    route_input (--route_input): the route ahead and the distance to the destination (KeiEnv.route_input), in the
    frame of the frame's camera, are stored too."""
    plan = env.plan
    e = env.world.ego
    if offset is False:
        offset = random_offset(rng, virtual_prob)
    extra, dep = (), None
    if rgb is None:
        if depth:
            views, dep = env.render_cameras_depth(offset=offset)
        else:
            views = env.render_cameras(offset=offset)
        (rgb, seg), extra = views[0], views[1:]
    if offset is None:
        path, tp = plan["path"], env.target_point()
        vp = None
    else:
        vp = env.virtual_pose(offset)
        path = env.expert.path_local(env.route, env.s_ego, vp)
        tp = env.target_point(vp)
    route = {}
    if route_input:
        pts, goal_d = env.route_input(vp)
        route = {"route": pts, "goal_d": goal_d}
    writer.add(rgb, seg, prev=prev, extra=extra, **({"dep": dep} if depth else {}),
               cmd=np.int8(env.command()), tp=np.asarray(tp, np.float32),
               path=np.asarray(path, np.float32), speed=np.float32(plan["target_speed"]),
               tl=np.int8(plan["tl_state"]), v=np.float32(e.v), reason=np.int8(REASONS.get(plan["reason"], 0)),
               town=np.int32(env.town_seed), episode=np.int64(env.episode_seed), step=np.int32(env._step),
               weather=np.int8(weather_id), virtual=np.bool_(offset is not None),
               # inputs of the expert's traffic-light decision -> labels for counterfactual ego speeds
               target_nolight=np.float32(plan["target_nolight"]), lt_over=np.bool_(plan["lt_over"]),
               lt_d=np.float32(plan["lt_d"]), lt_st=np.int8(plan["lt_st"]), lt_trem=np.float32(plan["lt_trem"]),
               lt_blocked=np.bool_(plan["lt_blocked"]), lt_in=np.float32(plan.get("lt_in", np.nan)),
               # auxiliary label: earliest arrival of a car with priority at the next right turn that gives way
               yield_tta=np.float32(plan.get("yield_tta", np.nan)),
               # the ego's lane has a lit right arrow (round 15's light labels: keipilot.data.visible_tl)
               arrow=np.bool_(plan.get("arrow", False)),
               # 止まれ: the pending stop line ahead and the target without it (counterfactual standing frames)
               ss_d=np.float32(plan.get("ss_d", np.nan)), ss_go=np.float32(plan.get("ss_go", np.nan)),
               # the ego's memory of its last stop (memory-input models)
               stand_m=np.float32(stand_m), **route)


def worker(wid, args, quota, out_dir, counter):
    import cv2
    cv2.setNumThreads(1)
    # resumable: a worker continues after the shards it already wrote (an interrupted shard is lost), on a fresh
    # random stream so it does not replay the episodes it has recorded
    prefix = f"{args.mode}_w{wid:02d}"
    have = sorted(glob.glob(os.path.join(out_dir, f"{prefix}_*.npz")))
    rng = np.random.default_rng([args.seed, wid, len(have)] if have else args.seed * 1000 + wid)
    n0 = sum(len(np.load(f)["jpg_off"]) - 1 for f in have)
    if n0 >= quota:                                     # this worker's share is complete
        return n0
    if args.res_edge:                                   # before any town is built: its paint is laid out then
        from keisim.config import ROAD_KINDS
        ROAD_KINDS["residential"]["edge"] = args.res_edge
    cfg = set_camera_rig(EnvConfig(), args.rig)
    cfg.town = town_config(args.town_style)
    cfg.traffic.box_rule = cfg.traffic.release_hidden = bool(args.jam_fixes)
    if args.town_style != "classic" or args.osm_towns or args.training_towns:   # varied / real towns: twice the caps keep the classic density
        cfg.traffic.max_vehicles *= 2
        cfg.traffic.max_peds *= 2
    # real towns: each worker builds its own variant of every box once (seed: signal timings, trees, building colours),
    # named apart so KeiView's town files (web/.towns/town_<name>.json) never collide
    osm = {}

    def osm_town_of(k):
        if k not in osm:
            from keisim.realworld import osm_town
            name, box = osm_spec(args.osm_towns[k])
            seed = args.osm_seed0 + 100 * k + wid
            osm[k] = osm_town(box, cache=f"data/osm/{name}.json", name=f"{name}_s{seed}", seed=seed)
        return osm[k]
    cfg.route_length = (args.route_min, args.route_max)
    cfg.route_deviation = 4.0 if args.mode == "dagger" else cfg.route_deviation
    cfg.render_rgb = cfg.render_seg = False
    cfg.renderer = args.renderer
    cfg.keiview_roads = args.keiview_roads
    cfg.keiview_peds = args.keiview_peds
    cfg.expert_yield_visible = bool(args.yield_visible)
    cfg.expert_hidden_cars = bool(args.hidden_cars)
    cfg.expert_bike_visible = bool(args.bike_visible)
    cfg.expert_bike_sweep = bool(args.bike_sweep)
    cfg.expert_wait_back = float(args.expert_wait_back)
    if args.ego_cross_rate is not None:
        cfg.traffic.ego_cross_rate = args.ego_cross_rate
    if args.ped_spacing is not None:
        cfg.traffic.ped_spacing = tuple(args.ped_spacing)
    if args.vehicle_spacing is not None:
        cfg.traffic.vehicle_spacing = tuple(args.vehicle_spacing)
    cfg.traffic.near_route = args.near_route
    cfg.traffic.ego_patience_s = args.ego_patience
    cfg.traffic.light_past_line = args.npc_past_line >= 1
    cfg.traffic.past_line_light_only = args.npc_past_line >= 2
    cfg.traffic.npc_sweep = bool(args.npc_sweep)
    cfg.traffic.npc_axles = bool(args.npc_axles)
    cfg.traffic.box_fix = bool(args.box_fix)
    cfg.traffic.bike_defer = bool(args.bike_defer)
    cfg.traffic.bike_hook = bool(args.bike_hook)
    cfg.traffic.bike_ego_sides = bool(args.bike_ego_sides)
    cfg.traffic.corridor_mid = bool(args.corridor_mid)
    cfg.traffic.ped_turn_back = bool(args.ped_turn_back)
    cfg.traffic.crosswalks = args.crosswalks
    if args.crosswalk_spawn is not None:
        cfg.traffic.crosswalk_spawn = args.crosswalk_spawn
    cfg.traffic.bicycles = args.bicycles
    cfg.traffic.sidewalk_bikes = args.sidewalk_bikes
    cfg.traffic.bike_two_stage = args.bike_two_stage
    cfg.traffic.bike_overtake = bool(args.bike_overtake)
    cfg.traffic.parked, cfg.traffic.dart_out = args.parked, args.dart_out
    if args.mode == "dagger":
        cfg.blocked_timeout = 40.0 if args.turn_end is None else 90.0     # (a scene may begin with a whole red light)
    env = KeiEnv(cfg)
    base_town_cfg, base_vehicles = cfg.town, cfg.traffic.max_vehicles
    agent = None
    if args.mode == "dagger":
        from keipilot.agent import KeiPilotAgent
        agent = KeiPilotAgent(args.ckpt, device=args.device)
    writer = ShardWriter(out_dir, prefix, frames_per_shard=args.shard, start=len(have))
    if args.training_towns:                             # 4 s before a contact of the expert's own are not recorded
        from keisim.training_town import Held
        writer = Held(writer, round(4.0 / (cfg.dt * cfg.action_repeat)))
    n = n0
    stats_path = os.path.join(out_dir, f"stats_w{wid:02d}.json")
    stats = dict.fromkeys(STAT_KEYS, 0)
    if have and os.path.exists(stats_path):
        stats.update(json.load(open(stats_path)))

    def save_stats():
        with open(stats_path + ".tmp", "w") as f:
            json.dump(stats, f)
        os.replace(stats_path + ".tmp", stats_path)

    shards_saved = writer.k
    t0 = time.time()
    town, left, in_scene = None, 0, False
    while n < quota:
        if left <= 0:
            in_scene = args.curve_scenes > 0 and rng.random() < args.curve_scenes
            if in_scene:
                from keisim.curve_course import scene_town
                town = scene_town(int(rng.integers(1 << 30)))
                env.cfg.town = town.cfg
            elif args.osm_towns:
                town = osm_town_of(int(rng.integers(len(args.osm_towns))))
                env.cfg.town = town.cfg
            elif args.training_towns:
                from keisim.training_town import numbered_town
                town = numbered_town(rng.integers(args.training_towns[0], args.training_towns[1] + 1))
                env.cfg.town = town.cfg
            else:
                town = int(rng.integers(args.town_lo, args.town_hi))
                env.cfg.town = base_town_cfg
            left = args.episodes_per_town
        left -= 1
        ep_seed = int(rng.integers(1 << 40))
        via = args.via_ramp > 0 and bool(rng.random() < args.via_ramp)     # (no draw at 0: the old random streams)
        via_r = args.via_right > 0 and bool(rng.random() < args.via_right)  # (likewise)
        via_l = args.via_left > 0 and bool(rng.random() < args.via_left)
        via_s = None
        if args.via_signal > 0 and rng.random() < args.via_signal:
            via_s = "left" if rng.random() < args.via_signal_left else "right"
        route = None
        env.cfg.traffic.max_vehicles = 0 if in_scene else base_vehicles     # one road between dead ends: no traffic
        if in_scene:
            from keisim.curve_course import scene_route
            route = scene_route(town, rng, rng.uniform(args.route_min, args.route_max))
        elif args.training_towns and rng.random() < args.round_prob:
            from keisim.training_town import round_route
            route = round_route(town, rng, rng.uniform(args.route_min, args.route_max))
        # --nav_prob: to a random destination on the town's lanes, stopping there (navigation P3); --map_guide of
        # those guided by the town's road map with --map_error's errors (one of --map_seeds maps per town)
        nav = {}
        if args.nav_prob > 0 and not in_scene and bool(rng.random() < args.nav_prob):
            nav = {"via_nav": True, "stop_at_goal": True, "via_ramp": False, "via_right": False, "via_left": False,
                   "via_signal": None}
            if args.map_guide > 0 and bool(rng.random() < args.map_guide):
                nav.update(nav_map="road", guide="map", map_error=args.map_error or None,
                           map_seed=int(rng.integers(args.map_seeds)))
        try:
            env.reset(town_seed=town, episode_seed=ep_seed, render=False,
                      **{"via_ramp": via, "route": route, "via_right": via_r, "via_left": via_l,
                         "via_signal": via_s, **({} if args.turn_end is None else {"turn_end": args.turn_end}), **nav})
        except NoRouteError:
            stats["nav_no_route"] += 1
            continue
        stats["turn_scenes"] += int(args.turn_end is not None)
        stats["nav_episodes"] += int(bool(nav))
        stats["nav_map_episodes"] += int("guide" in nav)
        env._step = 0
        weather_id = WEATHERS.get(env.weather.name, 0)
        pert = Perturbation(rng) if args.mode == "expert" else None
        beta_on = False
        beta_t = 0.0
        frozen_t = 0.0                                      # --freeze_takeover: s the model has stood against the expert
        stand_pert = StandPert(env, rng, args.stand_pert, args.stand_hold) if args.stand_pert > 0 else None
        stand_pk = ParkedStand(env, rng, args.stand_parked, args.stand_hold, out=args.stand_parked_out) \
            if args.stand_parked > 0 else None
        people = PeopleKeep() if args.people_plain_keep < 1.0 else None
        late = PeopleLate(rng, args.people_late) if args.people_late > 0 and args.mode == "expert" else None
        pk_late = ParkedLate(env, args.parked_late) if args.parked_late > 0 else None
        waits = ParkedWaits() if args.parked_wait_keep < 1.0 else None
        pk_was = pk_after = None
        quarters = []                                       # --training_towns: of the frames of this drive
        if agent is not None:
            agent.reset()
        done = False
        dt = cfg.dt * cfg.action_repeat
        # multi-frame data: every eligible step is rendered (same virtual camera for `--segment` s) and kept,
        # so a recorded frame can carry the frame `--history` s before it from the same camera
        hist = int(round(args.history / dt))
        assert hist % args.every == 0, "--history must be a multiple of the recording interval"
        frames, seg_off, seg_left = {}, None, 0
        stand = STAND_CAP                                   # as KeiPilotAgent counts it (reset, then every step)
        while not done and n < quota:
            stand = stand_update(stand, env.world.ego.v, dt)
            a_exp = env.expert_action()
            v_model = None                                  # the driving model's target speed this step (dagger)
            tl_model = None                                 # and its traffic-light class
            if agent is None:
                a = pert(a_exp, dt)
            else:
                views = env.render_cameras(want_seg=False)
                rgb = [v[0] for v in views] if len(views) > 1 else views[0][0]
                pts, goal_d = env.route_input()
                a, p_model = agent.act(rgb, env.command(), env.target_point(), env.world.ego.v, dt, route=pts,
                                       goal_d=goal_d)
                v_model, tl_model = p_model["target_speed"], p_model["tl"]
                # beta-mixture: short expert takeovers keep episodes progressing
                if not beta_on and rng.random() < args.beta_rate * dt:
                    beta_on, beta_t = True, rng.uniform(1.0, 3.0)
                if beta_on:
                    a = a_exp
                    v_model = None
                    beta_t -= dt
                    beta_on = beta_t > 0
                # --freeze_takeover: the model asks to stand while the expert drives on (the look-based freezes in
                # curves and left turns, which never end by themselves). After that many s the expert drives for a
                # while: a freeze adds a few frames of the standing car with the expert's "go", not blocked_timeout's
                # worth of the same picture, and the episode goes on
                if args.freeze_takeover > 0:
                    frozen = v_model is not None and v_model < 0.5 and env.plan["target_speed"] > 2.0 and \
                        env.plan["reason"] in args.freeze_reasons
                    frozen_t = frozen_t + dt if frozen else 0.0
                    if frozen_t >= args.freeze_takeover:
                        beta_on, beta_t, frozen_t = True, rng.uniform(3.0, 5.0), 0.0
                        stats["freezes"] += 1
            if late is not None:
                was = late.n
                a = late(env, a, dt)
                stats["people_late"] += late.n - was
            if pk_late is not None:
                was = pk_late.n
                a = pk_late(env, a, dt)
                stats["parked_late"] += pk_late.n - was
                if pk_late.stuck:
                    stats["parked_late_ended"] += 1
                    break
            standing = False                                # --stand_pert: braking to, holding or leaving a stand
            if stand_pert is not None:
                was = stand_pert.on
                a, standing = stand_pert(env, a, dt)
                stats["stand_perts"] += int(stand_pert.on and not was)
            if stand_pk is not None:
                was = stand_pk.on
                a, on_pk = stand_pk(env, a, dt)
                standing = standing or on_pk
                stats["stand_parked"] += int(stand_pk.on and not was)
            waited = waits(env) if waits is not None else False
            pp, pp_scene = people(env, env.plan) if people is not None else (None, False)
            if env._step % args.every == 0:
                plan = env.plan
                stopped = env.world.ego.v < 0.2 and plan["target_speed"] == 0.0
                keep = standing or not stopped or rng.random() < args.stopped_keep
                edge = args.focus_lead_edge > 0 and lead_at_edge(env, plan, args.focus_lead_edge)
                near_ramp, early = ramp_state(env) if (args.focus_ramp or args.ramp_early_drop) and \
                    env.world.town.ramps else (False, False)
                focus = in_scene                    # the guardrail scenes are all in focus
                cw_near = args.focus_crosswalk > 0 and crosswalk_near(env, args.focus_crosswalk)
                bk_near = args.focus_bicycle > 0 and bicycle_near(env, plan, args.focus_bicycle)
                pk_near = args.focus_parked > 0 and parked_near(env, plan, args.focus_parked)
                pr_near = args.focus_priority > 0 and priority_near(env, args.focus_priority)
                ar_near = args.focus_arrow > 0 and arrow_near(env, plan, args.focus_arrow)
                if args.focus_yield < 1.0 and not focus:   # mostly frames around junction decisions, model mistakes
                    focus = np.isfinite(plan.get("yield_tta", np.nan)) or plan["reason"] in args.focus_reasons or \
                        (v_model is not None and abs(v_model - plan["target_speed"]) > args.focus_disagree) or edge \
                        or (args.focus_ramp and near_ramp) or cw_near or bk_near or pk_near or pr_near or ar_near \
                        or pp_scene
                    keep = keep and (focus or standing or rng.random() < args.focus_yield)
                if args.parked_plain_keep < 1.0 and keep and not standing and \
                        parked_kind(env, plan, args.parked_wait_reach) is None and plan["reason"] != "pedestrian" and \
                        not (v_model is not None and abs(v_model - plan["target_speed"]) > args.focus_disagree) and \
                        rng.random() >= args.parked_plain_keep:
                    keep = False
                    stats["plain_dropped"] += 1
                if waits is not None and keep and not standing and not waited and plan["reason"] != "pedestrian" and \
                        not (v_model is not None and abs(v_model - plan["target_speed"]) > args.focus_disagree) and \
                        rng.random() >= args.parked_wait_keep:
                    keep = False
                    stats["plain_dropped"] += 1
                if people is not None and keep and not standing and not pp_scene and \
                        not (v_model is not None and abs(v_model - plan["target_speed"]) > args.focus_disagree) and \
                        rng.random() >= args.people_plain_keep:
                    keep = False
                    stats["plain_dropped"] += 1
                if args.left_empty_keep < 1.0 and keep and left_empty(env, plan) and rng.random() >= args.left_empty_keep:
                    keep = False
                    stats["left_empty_dropped"] += 1
                if args.ramp_early_drop and early and keep:
                    keep = False
                    stats["ramp_early_dropped"] += 1
                stats["steps"] += 1
                stats["steps_ramp"] += int(near_ramp)
                stats["steps_focus"] += int(focus)
                stats["steps_lead_edge"] += int(edge)
                stats["steps_freeze"] += int(frozen_t > 0)
                if keep:
                    stats["frames"] += 1
                    if args.training_towns:
                        from keisim.training_town import quarter
                        q = "quarter_" + quarter(env.world.town, *env.world.ego.pose[:2], env.route.lane_at(env.s_ego))
                        stats[q] = stats.get(q, 0) + 1
                        quarters.append(q)
                    stats["focus"] += int(focus)
                    stats["freeze"] += int(frozen_t > 0)
                    stats["stand_pert"] += int(standing)
                    stats["ramp"] += int(near_ramp)
                    stats["scene"] += int(in_scene)
                    stats["crosswalk_near"] += int(cw_near)
                    stats["crosswalk"] += int(plan["reason"] == "crosswalk")
                    stats["bicycle"] += int(plan["reason"] == "bicycle")
                    stats["bicycle_near"] += int(bk_near if args.focus_bicycle > 0 else
                                                 env.world.bikes is not None and bicycle_near(env, plan, BK_FOCUS_AHEAD))
                    stats["parked"] += int(plan["reason"] == "parked")
                    if env.world.parked is not None:
                        pk_kind = parked_kind(env, plan, args.parked_wait_reach)
                        if pk_kind:
                            stats[pk_kind] += 1
                            stats[pk_kind + "_moments"] += int(pk_kind != pk_was)
                        pk_was = pk_kind
                        o = next_parked(env)
                        after = o["g"] if o is not None and o["ahead"] <= 22.0 and plan["target_speed"] < 1.0 and \
                            wait_cause(env, o) == "after" else None
                        if after is not None:
                            stats["pk_after"] += 1
                            stats["pk_after_moments"] += int(after != pk_after)
                            stats["pk_after_out"] += int(env.world.ego.v >= 0.5 and -env.lat > 0.3)
                        pk_after = after
                    if pp:
                        stats["pp_" + "_".join(pp)] += 1
                        if pp[0] == "stop" and people.new_stop(env.world.t):
                            stats[f"pp_stop_{pp[1]}_moments"] += 1
                    stats["priority_near"] += int(pr_near)
                    stats["arrow"] += int(bool(plan.get("arrow", False)))
                    stats["goal"] += int(plan["reason"] == "goal")
                    stats["parked_near"] += int(pk_near if args.focus_parked > 0 else
                                                env.world.parked is not None and parked_near(env, plan, PK_FOCUS_AHEAD))
                    if edge:
                        stats["lead_edge"] += 1
                        stats["lead_edge_vehicle"] += int(plan["reason"] == "vehicle")
                        if plan["tl_state"] == TL_NONE:
                            stats["lead_edge_tl_none"] += 1
                            stats["lead_edge_tl_none_red"] += int(tl_model == TL_RED)
                if hist:
                    if seg_left <= 0:                               # new camera segment: history restarts
                        seg_off, seg_left, frames = random_offset(rng, args.virtual_prob), int(args.segment / dt), {}
                    seg_left -= args.every
                    rgb, seg = env.render_camera(offset=seg_off, want_seg=keep)
                    frames[env._step] = rgb
                    frames.pop(env._step - hist - args.every, None)
                    if keep:
                        record(env, writer, rng, None, weather_id, args.virtual_prob, offset=seg_off, rgb=rgb, seg=seg,
                               prev=frames.get(env._step - hist), stand_m=stand, route_input=bool(args.route_input))
                        n += 1
                elif keep:
                    record(env, writer, rng, None, weather_id, args.virtual_prob, stand_m=stand, depth=bool(args.depth),
                           route_input=bool(args.route_input))
                    n += 1
                if writer.k != shards_saved:                        # a shard was written: its counts with it
                    shards_saved = writer.k
                    save_stats()
            _, _, done, info = env.step(a)
            env._step += 1
        if args.training_towns:
            dropped = writer.drop() if env.status.startswith("collision") else 0
            for q in quarters[len(quarters) - dropped:]:
                stats[q] -= 1
            n -= dropped
            stats["frames"] -= dropped
            stats["contacts"] = stats.get("contacts", 0) + int(env.status.startswith("collision"))
            stats["contact_dropped"] = stats.get("contact_dropped", 0) + dropped
            stats["km"] = stats.get("km", 0.0) + env.distance / 1e3
            writer.release()
        stats["nav_arrived"] += int(bool(nav) and env.status == "success")
        with counter.get_lock():
            counter.value += 0
        if wid == 0:
            el = time.time() - t0
            share = f"  focus {stats['focus'] / max(stats['frames'], 1):.0%}" + (
                f"  lead at the edge {stats['lead_edge'] / max(stats['frames'], 1):.0%}" if args.focus_lead_edge > 0 else "") + (
                f"  freezes {stats['freezes']}" if args.freeze_takeover > 0 else "") + (
                f"  stands {stats['stand_perts']}" if args.stand_pert > 0 else "")
            print(f"[w0] {n}/{quota} frames  {(n - n0) / max(el, 1e-6):.1f} fps{share}  last={info['status']}", flush=True)
    writer.flush()
    save_stats()
    env.close()
    return n


def report(out_dir):
    """Kept-frame counts of every worker (stats_wNN.json): focus shares and, for --focus_lead_edge, what those
    frames are (expert reason, true light none, the driving model's red there)."""
    tot = dict.fromkeys(STAT_KEYS, 0)
    for f in glob.glob(os.path.join(out_dir, "stats_w*.json")):
        for k, v in json.load(open(f)).items():
            tot[k] = tot.get(k, 0) + v
    st, fr, le = max(tot["steps"], 1), max(tot["frames"], 1), max(tot["lead_edge"], 1)
    print(f"{tot['steps']} recording steps: focus {tot['steps_focus'] / st:.1%}, lead at the edge / on a curve"
          f" {tot['steps_lead_edge'] / st:.1%}")
    print(f"{tot['frames']} frames kept: focus {tot['focus'] / fr:.1%}, lead at the edge / on a curve {tot['lead_edge'] / fr:.1%}"
          f" (reason vehicle {tot['lead_edge_vehicle'] / le:.0%}, true light none {tot['lead_edge_tl_none'] / le:.0%},"
          f" model red with no light {tot['lead_edge_tl_none_red'] / le:.1%} of them)")
    if tot["freezes"] or tot["steps_freeze"]:
        print(f"freezes handed to the expert: {tot['freezes']}; frames kept while the model stood against the expert:"
              f" {tot['freeze']} ({tot['freeze'] / fr:.1%})")
    if tot["stand_perts"]:
        print(f"stands made (--stand_pert): {tot['stand_perts']}; frames kept from them: {tot['stand_pert']}"
              f" ({tot['stand_pert'] / fr:.1%})")
    if tot.get("steps_ramp") or tot.get("ramp_early_dropped"):
        print(f"recording steps by a ramp the route takes: {tot['steps_ramp']}; frames kept there: {tot['ramp']}"
              f" ({tot['ramp'] / fr:.1%}); dropped ahead of the route's path into a ramp: {tot['ramp_early_dropped']}")
    if tot.get("scene"):
        print(f"{tot['scene']} frames ({tot['scene'] / fr:.1%}) on the guardrail scenes (--curve_scenes)")
    if tot.get("crosswalk") or tot.get("crosswalk_near"):
        print(f"crosswalks: {tot['crosswalk']} frames ({tot['crosswalk'] / fr:.1%}) where the expert gives way at a zebra, "
              f"{tot['crosswalk_near']} ({tot['crosswalk_near'] / fr:.1%}) by a zebra with people in the way (--focus_crosswalk)")
    if tot["turn_scenes"]:
        print(f"{tot['turn_scenes']} turns driven to just past their zebra (--turn_end)")
    if any(k.startswith("pp_") and v for k, v in tot.items()):
        print("people past a turn (people_kind): " + "; ".join(
            f"{t}: told to stop while moving {tot[f'pp_stop_{t}']} frames, {tot[f'pp_stop_{t}_moments']} moments, "
            f"slowing {tot[f'pp_slow_{t}']}, waiting {tot[f'pp_wait_{t}']}" for t in ("left", "right"))
            + (f"; late on purpose (--people_late) {tot['people_late']} times" if tot["people_late"] else ""))
    if tot.get("bicycle") or tot.get("bicycle_near"):
        print(f"bicycles: {tot['bicycle']} frames ({tot['bicycle'] / fr:.1%}) with the expert's reason bicycle, "
              f"{tot['bicycle_near']} ({tot['bicycle_near'] / fr:.1%}) with a rider about (bicycle_near: the reason, or "
              f"one riding along within --focus_bicycle m, {BK_FOCUS_AHEAD:g} m without it)")
    if tot.get("parked") or tot.get("parked_near"):
        print(f"parked cars: {tot['parked']} frames ({tot['parked'] / fr:.1%}) with the expert's reason parked, "
              f"{tot['parked_near']} ({tot['parked_near'] / fr:.1%}) by parked cars or a child running out "
              f"(parked_near: within --focus_parked m, {PK_FOCUS_AHEAD:g} m without it)")
        print("  " + "; ".join(f"{what} {tot.get(k, 0)} frames, {tot.get(k + '_moments', 0)} moments" for k, what in (
            ("pk_wait", "standing behind them and waiting"), ("pk_go", "standing and to go"),
            ("pk_give", "slowing for an oncoming car out round its own"), ("pk_narrow", "moving out in an alley"))
            + ((("pk_brake", "moving up and to wait"),) if tot.get("pk_brake") else ()))
              + f"; stands made (--stand_parked) {tot.get('stand_parked', 0)}")
        print(f"  told to wait, the car ahead just past them: {tot.get('pk_after', 0)} frames, {tot.get('pk_after_moments', 0)} "
              f"moments, {tot.get('pk_after_out', 0)} of the frames moving and out of the lane's middle; led out on purpose "
              f"(--parked_late) {tot.get('parked_late', 0)} times, {tot.get('parked_late_ended', 0)} drives given up")
    if tot.get("priority_near"):
        print(f"priority crossings: {tot['priority_near']} frames ({tot['priority_near'] / fr:.1%}) before or in a "
              f"crossing without lights (--focus_priority)")
    if tot.get("left_empty_dropped"):
        print(f"frames dropped before left turns with nobody coming (--left_empty_keep): {tot['left_empty_dropped']}")
    if any(k.startswith("quarter_") for k in tot):
        print("the training town's quarters: " + ", ".join(f"{k[8:]} {v} frames ({v / fr:.0%})" for k, v in sorted(tot.items())
                                                           if k.startswith("quarter_")))
        print(f"{tot.get('km', 0):.1f} km with {tot.get('contacts', 0)} contacts; frames dropped before them: "
              f"{tot.get('contact_dropped', 0)}")
    if tot.get("arrow"):
        print(f"right arrows: {tot['arrow']} frames ({tot['arrow'] / fr:.1%}) under a lit arrow of the ego's lane")
    if tot.get("nav_episodes") or tot.get("nav_no_route"):
        print(f"to a destination (--nav_prob): {tot['nav_episodes']} episodes ({tot['nav_map_episodes']} guided by the "
              f"road map), {tot['nav_arrived']} stood at it, {tot['nav_no_route']} drawn without a route; "
              f"{tot['goal']} frames ({tot['goal'] / fr:.1%}) slowing for it (the expert's reason goal)")
    return tot


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/expert")
    ap.add_argument("--mode", default="expert", choices=["expert", "dagger"])
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--frames", type=int, default=120000)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--town_lo", type=int, default=0)
    ap.add_argument("--town_hi", type=int, default=400)
    ap.add_argument("--route_min", type=float, default=300.0)
    ap.add_argument("--route_max", type=float, default=600.0)
    ap.add_argument("--every", type=int, default=2, help="record every N control steps (10 Hz / N)")
    ap.add_argument("--virtual_prob", type=float, default=0.3)
    ap.add_argument("--stopped_keep", type=float, default=0.25)
    ap.add_argument("--beta_rate", type=float, default=1 / 25.0)
    ap.add_argument("--shard", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ego_cross_rate", type=float, default=None, help="pedestrian crossing trigger rate ahead of ego")
    ap.add_argument("--ped_spacing", type=float, nargs=2, default=None)
    ap.add_argument("--vehicle_spacing", type=float, nargs=2, default=None, help="m of lane per NPC vehicle (default 32 75)")
    ap.add_argument("--focus_yield", type=float, default=1.0,
                    help="keep only this fraction of the frames that are not in focus: before a right turn that gives "
                         "way, an expert reason in --focus_reasons, (dagger mode) the driving model's target speed "
                         "more than --focus_disagree m/s off the expert's, or --focus_lead_edge")
    ap.add_argument("--focus_reasons", nargs="*", default=["yield", "junction_blocked"])
    ap.add_argument("--focus_disagree", type=float, default=1.5)
    ap.add_argument("--focus_lead_edge", type=float, default=0.0,
                    help="with --focus_yield < 1, frames are also in focus when a vehicle leads within this many m and "
                         "is partly outside the camera's view or the route turns 30 deg or more over the next 15 m")
    ap.add_argument("--freeze_takeover", type=float, default=0.0,
                    help="dagger: once the driving model has asked to stand (target < 0.5 m/s) for this many s while the "
                         "expert drives on (> 2 m/s, a reason in --freeze_reasons), the expert drives for 3-5 s (0: off)")
    ap.add_argument("--freeze_reasons", nargs="*", default=list(FREEZE_REASONS),
                    help="--freeze_takeover's expert reasons; add crossing for the stands after a 止まれ, at the "
                         "give-way crossing nobody comes to")
    ap.add_argument("--stand_pert", type=float, default=0.0,
                    help="share of the priority junctions where the car is made to stand a while although the expert "
                         "drives on (StandPert; 0: off)")
    ap.add_argument("--stand_parked", type=float, default=0.0,
                    help="share of the parked cars the expert is about to pass where the car is made to stand a while "
                         "behind them (ParkedStand; 0: off)")
    ap.add_argument("--stand_parked_out", type=float, default=0.0,
                    help="share of --stand_parked's stands made on the way out round the parked cars: part of the way "
                         "over to the right, or beside them (ParkedStand; 0: all behind them)")
    ap.add_argument("--stand_hold", type=float, nargs=2, default=[1.0, 4.0], help="--stand_pert, --stand_parked: s standing (range)")
    ap.add_argument("--ego_patience", type=float, default=0.0,
                    help="s the ego may stand before the NPCs that give way to it stop waiting for it "
                         "(TrafficConfig.ego_patience_s; 0: they wait for ever), at parked cars too")
    ap.add_argument("--npc_past_line", type=int, default=0, choices=[0, 1, 2],
                    help="1: NPCs standing a little past their stop line still obey its light "
                         "(TrafficConfig.light_past_line); 2: and only its light (past_line_light_only)")
    ap.add_argument("--npc_sweep", type=int, default=0, choices=[0, 1],
                    help="1: NPCs also place their body (a box) along their path, so the corners of a long car on a "
                         "turn see the cars there (TrafficConfig.npc_sweep)")
    ap.add_argument("--npc_axles", type=int, default=0, choices=[0, 1],
                    help="1: NPC bodies sit with both axles on their path (TrafficConfig.npc_axles)")
    ap.add_argument("--box_fix", type=int, default=0, choices=[0, 1],
                    help="1: the box rule's three fixes (TrafficConfig.box_fix)")
    ap.add_argument("--bike_defer", type=int, default=0, choices=[0, 1],
                    help="1: NPCs in a junction do not stop for where a bicycle braking for them will be "
                         "(TrafficConfig.bike_defer)")
    ap.add_argument("--bike_hook", type=int, default=0, choices=[0, 1],
                    help="1: bicycles see the sides and corners of the cars, drop back when too close and start clear "
                         "of the cars, and pass people waiting at a zebra's kerb closely (TrafficConfig.bike_hook)")
    ap.add_argument("--bike_ego_sides", type=int, default=0, choices=[0, 1],
                    help="1: bicycles see the sides and corners of the ego too (TrafficConfig.bike_ego_sides)")
    ap.add_argument("--corridor_mid", type=int, default=0, choices=[0, 1],
                    help="1: the NPCs' corridor check narrows the obstacles round the middle of the part of the path "
                         "it checks (TrafficConfig.corridor_mid)")
    ap.add_argument("--ped_turn_back", type=int, default=0, choices=[0, 1],
                    help="1: someone crossing in the middle of a road who is held up for 3 s by a car standing in front "
                         "of them walks back (TrafficConfig.ped_turn_back)")
    ap.add_argument("--crosswalks", type=float, default=0.0,
                    help="crosswalks at signals (TrafficConfig.crosswalks): the chance that a person at a two-phase "
                         "signal's road end crosses on the zebra with the pedestrian light; turning cars give way")
    ap.add_argument("--crosswalk_spawn", type=float, default=None,
                    help="with --crosswalks: corner people per zebra on average (TrafficConfig.crosswalk_spawn, 1)")
    ap.add_argument("--focus_crosswalk", type=float, default=0.0,
                    help="with --focus_yield < 1, frames are also in focus while the zebra at the exit of a junction "
                         "the route goes through, within this many m ahead, has someone on it or setting off who gets "
                         "to the ego's stretch of it within CW_FOCUS_REACH s (crosswalk_near)")
    ap.add_argument("--bicycles", type=float, default=0.0,
                    help="bicycles per km of road (TrafficConfig.bicycles; 0: none)")
    ap.add_argument("--sidewalk_bikes", type=float, default=0.0,
                    help="bicycles per km of sidewalk (TrafficConfig.sidewalk_bikes; 0: none)")
    ap.add_argument("--bike_two_stage", type=float, default=0.0,
                    help="二段階右折 weight at two-phase signals (TrafficConfig.bike_two_stage; 0: none)")
    ap.add_argument("--bike_overtake", type=int, default=0, choices=[0, 1],
                    help="pass bicycles over the centre line (TrafficConfig.bike_overtake)")
    ap.add_argument("--bike_visible", type=int, default=0, choices=[0, 1],
                    help="the expert's 巻き込み確認 and give-way counts only the riders the camera sees, and riders "
                         "coming unseen from behind do not move its path (EnvConfig.expert_bike_visible)")
    ap.add_argument("--expert_wait_back", type=float, default=0.0, metavar="M",
                    help="the expert waits M m short of each yielding connector's wait point "
                         "(EnvConfig.expert_wait_back; NPCs unchanged)")
    ap.add_argument("--bike_sweep", type=int, default=0, choices=[0, 1],
                    help="the expert's room beside a rider ahead counts its front corner off the path when it points "
                         "off it (EnvConfig.expert_bike_sweep)")
    ap.add_argument("--focus_bicycle", type=float, default=0.0,
                    help="with --focus_yield < 1, frames are also in focus where the expert's reason is bicycle or a "
                         "rider rides along the route within this many m ahead (bicycle_near): with --bike_visible 1 "
                         "only the riders the camera sees, without it every rider")
    ap.add_argument("--parked", type=float, default=0.0,
                    help="parked cars per km of kerb (TrafficConfig.parked, keisim/parked.py; 0: none)")
    ap.add_argument("--dart_out", type=float, default=0.0,
                    help="the chance that a parked car the route passes hides a child who runs out when the ego "
                         "comes near (TrafficConfig.dart_out)")
    ap.add_argument("--focus_priority", type=float, default=0.0,
                    help="with --focus_yield < 1, frames are also in focus from this many m before a priority crossing "
                         "without lights on the route (TownConfig.unsignalized) to its end (priority_near)")
    ap.add_argument("--focus_parked", type=float, default=0.0,
                    help="with --focus_yield < 1, frames are also in focus where the expert's reason is parked, a "
                         "group of parked cars on the route is within this many m ahead, or a child runs out "
                         "(parked_near)")
    ap.add_argument("--renderer", default="keisim", choices=["keisim", "keiview", "next"],
                    help="camera renderer (next: KeiSim Next, web/next, for --training_towns with --rig wide_narrow)")
    ap.add_argument("--depth", type=int, default=0, choices=[0, 1],
                    help="1: also store every camera's depth image (dep, dep_c1: 16 bit codes at the labels' resolution, "
                         "keisim/render/rays.py; ReconView's depth head, docs/recon_view.md). KeiView only, no --history")
    ap.add_argument("--keiview_roads", default="plain", choices=["plain", "detail"],
                    help="KeiView road surface: plain (every KeiView dataset so far) or detail (markings, signs, ...)")
    ap.add_argument("--keiview_peds", default="plain", choices=["plain", "detail"],
                    help="KeiView pedestrians: plain (every KeiView dataset so far) or detail (types, clothes, gait)")
    ap.add_argument("--training_towns", type=int, nargs=2, default=None, metavar=("FROM", "TO"),
                    help="drive in KeiSim Next's training town (keisim/training_town.py) with the numbers FROM to TO: other "
                         "houses, trees, signs and lights on the same streets, another hour and weather for every episode")
    ap.add_argument("--round_prob", type=float, default=0.9,
                    help="--training_towns: share of the episodes that begin in one of its quarters, each as likely "
                         "(keisim.training_town.round_route); the others take random routes")
    ap.add_argument("--episodes_per_town", type=int, default=1, help="episodes before switching town")
    ap.add_argument("--town_style", default="classic", choices=list(TOWN_STYLES),
                    help="town style (keisim/config.py); twophase: right turns wait for gaps in the oncoming traffic; "
                         "roadtypes: twophase with main roads, residential roads without sidewalks and alleys")
    ap.add_argument("--jam_fixes", type=int, default=0, choices=[0, 1], help="box rule + hidden jam release (long2/3)")
    ap.add_argument("--yield_visible", type=int, default=0, choices=[0, 1],
                    help="the expert gives way only to cars the camera sees (EnvConfig.expert_yield_visible)")
    ap.add_argument("--hidden_cars", type=int, default=0, choices=[0, 1],
                    help="見えにくい右折: right turns at two-phase signals wait while the oncoming lanes they give way to "
                         "are hidden behind other cars (EnvConfig.expert_hidden_cars)")
    ap.add_argument("--osm_towns", nargs="*", default=[], metavar="NAME[:S,W,N,E]",
                    help="drive real towns (keisim/realworld.py; boxes of OSM_BOXES or given) instead of procedural "
                         "ones; a town is picked per --episodes_per_town episodes. Use --jam_fixes 1 as evaluate.py does")
    ap.add_argument("--via_ramp", type=float, default=0.0,
                    help="share of the episodes whose route takes one of the town's ramps (route.ramp_route, "
                         "evaluate.py --via_ramp; ramps towns: the random routes rarely do)")
    ap.add_argument("--via_right", type=float, default=0.0,
                    help="share of the episodes whose route starts before a signalised right turn across two or more "
                         "oncoming lanes (route.right_turn_route, evaluate.py --via_right; in the arrows towns these "
                         "have the right arrows)")
    ap.add_argument("--via_left", type=float, default=0.0,
                    help="share of the episodes whose route starts before a left turn that gives way at a crossing "
                         "without lights (route.give_way_left_route)")
    ap.add_argument("--via_signal", type=float, default=0.0,
                    help="share of the episodes whose route starts before a turn at a signal with a zebra across its "
                         "exit (route.signal_turn_route)")
    ap.add_argument("--via_signal_left", type=float, default=0.5,
                    help="--via_signal: share of those turns that are left turns (people stop the car more often there)")
    ap.add_argument("--turn_end", type=float, default=None, metavar="M",
                    help="with --via_signal 1: an episode ends M m past the zebra of its turn, then the next one starts "
                         "(the scenes evaluate.py --suite turns counts violations in; roadmap 2aa)")
    ap.add_argument("--people_late", type=float, default=0.0,
                    help="expert mode: at that share of the turns with people past them, the car keeps its speed for "
                         "0.5-1.2 s after the expert starts to slow for them (PeopleLate; 0: off)")
    ap.add_argument("--people_plain_keep", type=float, default=1.0,
                    help="keep only this fraction of the frames (left after --focus_yield) that show no people past a "
                         "left or right turn (PeopleKeep) and no speed the driving model gets wrong (--focus_disagree)")
    ap.add_argument("--parked_plain_keep", type=float, default=1.0,
                    help="keep only this fraction of the frames (left after --focus_yield) that show none of "
                         "parked_kind's four (waiting, to go, giving way, moving out in an alley), no pedestrian to "
                         "slow for and no speed the driving model gets wrong (--focus_disagree)")
    ap.add_argument("--parked_wait_reach", type=float, default=0.0,
                    help="m: a moving car within this far behind parked cars the expert waits for is one of the kinds "
                         "--parked_plain_keep keeps (parked_kind's pk_brake; 0: it is not, as in rounds 25 to 27)")
    ap.add_argument("--parked_wait_keep", type=float, default=1.0,
                    help="keep only this fraction of the frames left that do not belong to parked cars the ego has had "
                         "to wait for with no car behind or beside them any more (ParkedWaits), show no pedestrian to slow for, no stand (--stand_parked) and no "
                         "speed the driving model gets wrong")
    ap.add_argument("--parked_late", type=float, default=0.0,
                    help="expert mode: share of the parked cars where the car goes out after the car ahead for a moment "
                         "although the expert waits, then the expert stops it (ParkedLate; 0: off)")
    ap.add_argument("--left_empty_keep", type=float, default=1.0,
                    help="keep only this fraction of the frames before and in a left turn that gives way while nobody "
                         "is due within 5 s (left_empty)")
    ap.add_argument("--near_route", type=float, default=0.0,
                    help="m: the NPC vehicles start within this far of the ego's route only, --vehicle_spacing apart "
                         "(TrafficConfig.near_route; 0: all over the town. In the real towns the spacing alone changes "
                         "nothing: the cap, twice TrafficConfig.max_vehicles, is reached at one car per 130-210 m)")
    ap.add_argument("--focus_arrow", type=float, default=0.0,
                    help="with --focus_yield < 1, frames are also in focus under a lit right arrow of the ego's lane or "
                         "within this many m before a stop line of a lane under a right arrow (arrow_near)")
    ap.add_argument("--focus_ramp", type=int, default=0, choices=[0, 1],
                    help="with --focus_yield < 1, frames by a ramp the route takes are in focus (ramp_state: from "
                         "RAMP_LEAD m before the change into it to the end of its junction)")
    ap.add_argument("--ramp_early_drop", type=int, default=0, choices=[0, 1],
                    help="drop the frames where the ego is ahead of the route's path into a ramp (moved over in the "
                         "taper): their label leads back out of the ramp (ramp_state)")
    ap.add_argument("--nav_prob", type=float, default=0.0,
                    help="share of the episodes that drive to a random destination on the town's lanes and stop there "
                         "(KeiEnv.reset via_nav, stop_at_goal; navigation P3). The expert's reason there is 'goal'")
    ap.add_argument("--map_guide", type=float, default=0.0,
                    help="share of the --nav_prob episodes whose command, target point and route input come from the "
                         "town's road map (nav_map 'road', guide 'map', keisim/guidance.py); the expert still drives "
                         "the town's lanes")
    ap.add_argument("--map_error", default="",
                    help="errors put into that map (keisim.navmap.MapError, e.g. 'shift=3,drop=0.1'; '' none)")
    ap.add_argument("--map_seeds", type=int, default=4, help="--map_error: one of this many maps of a town per episode")
    ap.add_argument("--route_input", type=int, default=0, choices=[0, 1],
                    help="store the route ahead and the distance to the destination with every frame (KeiEnv."
                         "route_input; route-input models, train.py --route_input)")
    ap.add_argument("--osm_seed0", type=int, default=1000, help="seeds of the real towns' variants (per worker)")
    ap.add_argument("--res_edge", default=None, choices=["none", "lane", "classic"],
                    help="edge paint of the residential roads (config.ROAD_KINDS['residential'], set before any town "
                         "is built; default: as it is, 'lane'). none: no white edge lines, as tools/lat_offset.py's "
                         "--res_edge (Mc v0.13.0 drives lineless one-way roads as the left half of a two-way road)")
    ap.add_argument("--allow_eval_town", action="store_true", help="let --osm_towns include osm_sapporo (tests only)")
    ap.add_argument("--history", type=float, default=0.0, help="also store the frame this many s earlier (multi-frame)")
    ap.add_argument("--segment", type=float, default=3.0, help="with --history: seconds a virtual camera is kept")
    ap.add_argument("--rig", default="front", choices=list(CAMERA_RIGS),
                    help="camera rig (keisim CAMERA_RIGS): every camera's image is stored (jpg_c1, ...)")
    ap.add_argument("--curve_scenes", type=float, default=0.0,
                    help="probability that a town is a random winding road with guardrails and (mostly) no paint "
                         "(keisim/curve_course.py scene_town; 1: only those)")
    args = ap.parse_args(argv)
    if any(osm_spec(t)[0] == "osm_sapporo" for t in args.osm_towns) and not args.allow_eval_town:
        ap.error("osm_sapporo is the evaluation town (evaluate.py --osm_town): collect in other boxes")
    if (args.renderer == "next") != bool(args.training_towns):
        ap.error("--renderer next and --training_towns belong together")
    if args.renderer == "next" and args.rig != "wide_narrow":
        ap.error("--renderer next has the cameras of --rig wide_narrow only")
    if args.training_towns and not 1 <= args.training_towns[0] <= args.training_towns[1]:
        ap.error("--training_towns: FROM and TO, 1 <= FROM <= TO")
    if args.rig != "front" and args.history:
        ap.error("camera rigs: no --history")
    if args.mode == "dagger":
        from keipilot.agent import checkpoint_rig
        if checkpoint_rig(args.ckpt) != args.rig:
            ap.error(f"--ckpt drives with the camera rig {checkpoint_rig(args.ckpt)}: pass it as --rig")
    if not 0.0 <= args.curve_scenes <= 1.0:
        ap.error("--curve_scenes is a probability")
    if args.depth and (args.renderer != "keiview" or args.history > 0):
        ap.error("--depth needs --renderer keiview (KeiSim's own renderer draws no depth) and no --history")
    if not (0.0 <= args.nav_prob <= 1.0 and 0.0 <= args.map_guide <= 1.0):
        ap.error("--nav_prob and --map_guide are probabilities")
    if (args.map_guide > 0 or args.map_error) and args.nav_prob <= 0:
        ap.error("--map_guide and --map_error are for the --nav_prob episodes")
    if args.turn_end is not None and (args.via_signal < 1 or args.nav_prob > 0 or args.curve_scenes > 0 or args.training_towns
                                      or args.turn_end < 0):
        ap.error("--turn_end (0 or more) is for routes that all start before a turn at a signal (--via_signal 1)")
    if args.parked_late > 0 and (args.mode != "expert" or args.parked <= 0):
        ap.error("--parked_late is for the expert's drives (--mode expert) with parked cars (--parked)")
    if args.map_error and args.map_guide <= 0:
        ap.error("--map_error needs --map_guide (the episodes guided by the map)")
    if args.map_error:
        from keisim.navmap import MapError
        MapError.parse(args.map_error)
    if args.mode == "dagger":
        from keipilot.agent import load_model
        if getattr(load_model(args.ckpt, "cpu"), "route_input", False) and not args.route_input:
            ap.error("--ckpt has the route input: record it too (--route_input 1)")
    return args


def main():
    args = parse_args()
    quota = [args.frames // args.workers + (1 if i < args.frames % args.workers else 0) for i in range(args.workers)]
    write_meta(args.out, label_version=LABEL_VERSION, mode=args.mode, ckpt=args.ckpt, frames=args.frames, history=args.history,
               renderer=args.renderer, town_style=args.town_style, jam_fixes=args.jam_fixes, late_yield=True,
               **({"osm_towns": args.osm_towns, "osm_seed0": args.osm_seed0} if args.osm_towns else {}),
               **({"res_edge": args.res_edge} if args.res_edge else {}),
               **({"keiview_roads": args.keiview_roads} if args.keiview_roads != "plain" else {}),
               **({"keiview_peds": args.keiview_peds} if args.keiview_peds != "plain" else {}),
               **({"yield_visible": 1} if args.yield_visible else {}),
               **({"hidden_cars": 1} if args.hidden_cars else {}),
               **({"expert_wait_back": args.expert_wait_back} if args.expert_wait_back else {}),
               **({"ego_patience": args.ego_patience} if args.ego_patience else {}),
               **({"npc_past_line": args.npc_past_line} if args.npc_past_line else {}),
               **({"npc_sweep": 1} if args.npc_sweep else {}),
               **({"npc_axles": 1} if args.npc_axles else {}),
               **({"box_fix": 1} if args.box_fix else {}),
               **({"bike_defer": 1} if args.bike_defer else {}),
               **({"bike_hook": 1} if args.bike_hook else {}),
               **({"bike_ego_sides": 1} if args.bike_ego_sides else {}),
               **({"corridor_mid": 1} if args.corridor_mid else {}),
               **({"ped_turn_back": 1} if args.ped_turn_back else {}),
               **({"crosswalks": args.crosswalks} if args.crosswalks > 0 else {}),
               **({"crosswalk_spawn": args.crosswalk_spawn} if args.crosswalk_spawn is not None else {}),
               **({"focus_crosswalk": args.focus_crosswalk} if args.focus_crosswalk > 0 else {}),
               **({"bicycles": args.bicycles} if args.bicycles > 0 else {}),
               **({"sidewalk_bikes": args.sidewalk_bikes} if args.sidewalk_bikes > 0 else {}),
               **({"bike_two_stage": args.bike_two_stage} if args.bike_two_stage > 0 else {}),
               **({"bike_overtake": 1} if args.bike_overtake else {}),
               **({"bike_visible": 1} if args.bike_visible else {}),
               **({"bike_sweep": 1} if args.bike_sweep else {}),
               **({"focus_bicycle": args.focus_bicycle} if args.focus_bicycle > 0 else {}),
               **({"parked": args.parked} if args.parked > 0 else {}),
               **({"dart_out": args.dart_out} if args.dart_out > 0 else {}),
               **({"focus_parked": args.focus_parked} if args.focus_parked > 0 else {}),
               **({"focus_priority": args.focus_priority} if args.focus_priority > 0 else {}),
               **({"via_right": args.via_right} if args.via_right > 0 else {}),
               **({"via_left": args.via_left} if args.via_left > 0 else {}),
               **({"via_signal": args.via_signal, "via_signal_left": args.via_signal_left} if args.via_signal > 0 else {}),
               **({"turn_end": args.turn_end} if args.turn_end is not None else {}),
               **({"people_late": args.people_late} if args.people_late > 0 else {}),
               **({"people_plain_keep": args.people_plain_keep} if args.people_plain_keep < 1 else {}),
               **({"stand_parked_out": args.stand_parked_out} if args.stand_parked_out > 0 else {}),
               **({"parked_plain_keep": args.parked_plain_keep} if args.parked_plain_keep < 1 else {}),
               **({"parked_wait_reach": args.parked_wait_reach} if args.parked_wait_reach > 0 else {}),
               **({"parked_wait_keep": args.parked_wait_keep} if args.parked_wait_keep < 1 else {}),
               **({"parked_late": args.parked_late} if args.parked_late > 0 else {}),
               **({"left_empty_keep": args.left_empty_keep} if args.left_empty_keep < 1 else {}),
               **({"near_route": args.near_route, "vehicle_spacing": args.vehicle_spacing} if args.near_route > 0 else {}),
               **({"focus_arrow": args.focus_arrow} if args.focus_arrow > 0 else {}),
               **({"freeze_reasons": args.freeze_reasons} if args.freeze_takeover > 0 else {}),
               **({"stand_pert": args.stand_pert, "stand_hold": args.stand_hold} if args.stand_pert > 0 else {}),
               **({"stand_parked": args.stand_parked, "stand_hold": args.stand_hold} if args.stand_parked > 0 else {}),
               **({"via_ramp": args.via_ramp} if args.via_ramp > 0 else {}),
               **({"focus_ramp": 1} if args.focus_ramp else {}),
               **({"ramp_early_drop": 1} if args.ramp_early_drop else {}),
               **({"rig": args.rig, "cameras": [asdict(c) for c in set_camera_rig(EnvConfig(), args.rig).cameras]}
                  if args.rig != "front" else {}),
               **({"curve_scenes": args.curve_scenes} if args.curve_scenes else {}),
               **({"training_towns": args.training_towns, "round_prob": args.round_prob} if args.training_towns else {}),
               **({"nav_prob": args.nav_prob} if args.nav_prob > 0 else {}),
               **({"map_guide": args.map_guide, "map_error": args.map_error, "map_seeds": args.map_seeds}
                  if args.map_guide > 0 else {}),
               **({"route_input": 1} if args.route_input else {}),
               **({"depth": 1} if args.depth else {}))
    ctx = mp.get_context("spawn" if args.mode == "dagger" else "fork")
    counter = ctx.Value("i", 0)
    t0 = time.time()
    procs = [ctx.Process(target=worker, args=(i, args, quota[i], args.out, counter)) for i in range(args.workers)]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    print(f"done in {time.time() - t0:.0f}s -> {args.out}")
    report(args.out)
    failed = [i for i, p in enumerate(procs) if p.exitcode != 0]
    if failed:                  # e.g. KeiView without node on PATH: the workers die, the run must not look complete
        sys.exit(f"workers {failed} failed (exit codes {[procs[i].exitcode for i in failed]})")


if __name__ == "__main__":
    main()
