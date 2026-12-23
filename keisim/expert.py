"""Privileged rule-based expert.

The expert's plan is intentionally *observable*: the path is the route centre
line ahead, and the target speed depends only on distances to things the camera
can see (lead vehicle, pedestrians, stop line of a red light, road curvature).
That keeps the imitation targets learnable from a single camera frame.
"""
from __future__ import annotations

import math

import numpy as np

from .config import TL_GREEN, TL_NONE, TL_RED, TL_YELLOW
from .bicycles import BIKE_LEN, BIKE_R, BIKE_W, NCB
from .geometry import world_to_local, wrap
from .parked import (PARKED_OWNER, PK_CLEAR, PK_DECIDE, PK_GAP0, PK_GIVE_ROOM, PK_IN, PK_KEEP, PK_MARGIN, PK_OUT,
                     PK_PASS_V, PK_SLOW_AT, PK_SLOW_B, PK_WAIT, PK_ZONE)
from .route import LC_CHECK, LC_PUSH, LC_PUSH_TO, change_room, link_map
from .traffic import (BIKE_END, BIKE_FREE, BIKE_IN, BIKE_KEEP, BIKE_LEFT, BIKE_LEFT_WAIT, BIKE_MIN, BIKE_OUT,
                      BIKE_PASS_DV, BIKE_PASS_V, CW_MARGIN, CW_REACH, ENTRY_PAST, HIDE_DIMS, OVERTAKE_AHEAD, PASS_SPEED,
                      YIELD_GAP, Traffic, corridor_gaps, sweep_gaps, vehicle_circles)

def _seg_cross(a, b, c, d):
    """Where segment ab crosses segment cd: the fraction along ab, or None."""
    r, q = b - a, d - c
    den = r[0] * q[1] - r[1] * q[0]
    if abs(den) < 1e-9:
        return None
    t = ((c - a)[0] * q[1] - (c - a)[1] * q[0]) / den
    u = ((c - a)[0] * r[1] - (c - a)[1] * r[0]) / den
    return t if 0.0 <= t <= 1.0 and 0.0 <= u <= 1.0 else None


def _seg_frac(c, d, a, b):
    """The fraction along cd where it crosses ab (0 when they do not)."""
    t = _seg_cross(c, d, a, b)
    return 0.0 if t is None else t


RIDER_SIDE = 0.5                         # m beside the body: Expert.rider_crossings gives way where a rider's line comes
PATH_S = np.arange(1, 11) * 2.0          # label waypoints every 2 m up to 20 m
LABEL_VERSION = 9                        # 3: yellow per traffic law; 4: at yellow, stop whenever the ego still can;
                                         # 5: and always when creeping (< 1 m/s) with the bumper at the line;
                                         # 6: 止まれ: 徐行 (CROSSING_V) from the stop line to the wait point;
                                         # 7: past a turn's wait point every crossing ahead counts (not only the
                                         # first); a slow car that cannot stop at the line for a full exit or a busy
                                         # box stops short of the junction's entry;
                                         # 8: priority crossings too: past the wait point each real crossing ahead
                                         # counts, up to LATE_COMMIT before the first one (in towns from a graph the
                                         # check ended at a right turn's entry, 5-9 m before it);
                                         # 9: a right turn off the priority road no longer waits for a left turn that
                                         # still stands at its 止まれ line: that one waits (TownConfig.side_left_waits)
YELLOW_VERSION = 5                       # the last label version that changed the yellow rule
TL_MARGIN = 2.5                          # stop this far before the stop line (keeps it in view)
BOX_V = 3.0                              # m/s: slower than this, a car past the point where it can stop at the line
                                         # for a full exit or a busy box still stops short of the junction's entry
BOX_MARGIN = 1.0                         # m: ... while its front bumper can stop this far before the entry
BOX_IN = 5.0                             # m: the stop line to the junction's entry (TownConfig.stop_line_setback) for
                                         # frames recorded before lt_in
YIELD_TTA_MAX = 8.0                      # yield_tta labels are clipped here (8 s or more: nobody coming)
LATE_COMMIT = 1.0                        # m: past its wait point, a right turn still stops for oncoming traffic until
                                         # its front bumper is this close to the crossing (centre lines), at each
                                         # crossing still ahead
LATE_MARGIN = 1.0                        # s: ... if a moving car with priority arrives sooner than it clears + this
CROSSING_V = 10.0 / 3.6                  # m/s: 徐行 at the wait point of an unsignalised crossing the ego gives way at
CROSSING_B = 1.6                         # m/s^2: ... slowing down towards it (the curve envelope's deceleration)
STOP_SIGN_MARGIN = 1.0                   # m: 止まれ: the front bumper stops this far before the stop line (still in view)
STOP_SIGN_ZONE = 1.5                     # m: ... and the stop counts when the ego stands within this much more of it
STOP_SIGN_V = 0.05                       # m/s: standing (a full stop: 一時停止)
BIKE_GAP0 = 3.5                          # m: bicycles (TrafficConfig.bicycles): the standstill gap behind one
BIKE_SIDE = 2.6                          # m beyond the ego's side: a bicycle riding this close to the left of the
                                         # route's line is "beside the route" (the ego passes it or stays behind it)
BIKE_START = 8.0                         # m into a road: the ego's move over for a bicycle grows from none to all of it
BIKE_END_LEFT = (25.0, 35.0)             # m before the end of a lane the route leaves to the left: no passing a
                                         # bicycle that would be closer to the turn than this when the ego is past it
                                         # (traffic.BIKE_END elsewhere)
BIKE_LEFT_MARGIN = 1.0                   # s: 巻き込み確認: the ego turns left ahead of a bicycle only if it has cleared
                                         # the bicycle's line this long before the bicycle gets there
STOP_SIGN_OVER = 1.5                     # m: a car that rolled this far past the line without stopping stops there;
                                         # further in, the junction's own rules take over
PK_START = 6.0                           # m into a road: the move out round a parked car grows from none to all of it


def clear_time(d_cross, v, length):
    """Time for a car whose front bumper is `d_cross` m before a crossing (centre lines), at speed `v`, to have its
    rear past the crossing lane (about half a lane width beyond the centre line), at 2 m/s^2 up to 5 m/s."""
    return Traffic._reach(max(d_cross, 0.0) + 2.3 + length, v, 5.0, 2.0)


def wait_back(wait_s, back):
    """Where the expert waits on a yielding connector: `back` m short of Lane.wait_s (EnvConfig.expert_wait_back),
    but not before the connector's start (its local s = 0: the junction's entry, past the stop line). A wait point
    already before the start (narrow junctions: Town._narrow_wait) stays where it is. back = 0: wait_s itself."""
    return wait_s if back == 0.0 else min(wait_s, max(wait_s - back, 0.0))


def stop_profile(x, b=2.5):
    """Target speed with `x` metres left to the stopping point.
    sqrt(2bx) far away, a slow linear creep close in -> small distance errors near
    the stopping point only cause small speed errors (easier to learn from vision)."""
    if x <= 0.25:
        return 0.0
    return min(math.sqrt(2 * b * x), 0.8 * x + 0.2)


def light_stop(v, d, st, t_rem, exit_blocked, d_in=BOX_IN):
    """The expert's decision at the next stop line, `d` metres ahead of the front bumper (< 0: past it, short of
    the junction's entry `d_in` m beyond the line), at ego speed `v`: (the reason it stops, metres to its stopping
    point for stop_profile), or None. This is the only place where the ego speed enters the plan.
    Red and yellow: stop unless even a hard stop (6 m/s^2) is impossible. Japanese traffic law lets a car go on at
    yellow only when it is too close to stop safely. Label version 3 read "safely" as a comfortable 3.5 m/s^2, but
    that per-frame rule could flip to "go" halfway through a stop when the ego braked a little late (it then
    reached the line just after red). With the hard-stop criterion the decision does not flip while the ego brakes,
    and "go" is left only when a stop is physically impossible, i.e. the line is under a second away.
    The remaining yellow time `t_rem` is not used: a camera + speed model could not see it.
    Label version 5: the 0.3 m margin (a moving car whose bumper is about at the line) does not apply below 1 m/s,
    so a car creeping up a queue with its bumper at the line stops there at yellow and red instead of following the
    car ahead across it (seen in queues behind cars waiting to turn right inside two-phase junctions).
    Label version 7: a car slower than BOX_V that can no longer stop at the line for a full exit or a busy box (it
    crept up to the line or over it, e.g. a model setting off before the box was clear) stops where it is, short of
    the junction's entry, while it still can. Before, the label said "go" as soon as the line was out of reach (from
    0.4 m before it at 4.5 km/h), which taught models that edging over the line commits them: mc10 set off early,
    passed the line at 5 km/h and hit the car still clearing the junction (grid long3c_dense 1018/9401, long3d_dense
    1014/9500 and 9501: three of its nine collisions)."""
    can_stop = d > v * v / (2 * 6.0) + (0.3 if v >= 1.0 else 0.0)
    if st in (TL_RED, TL_YELLOW) and can_stop:
        return "red_light", d - TL_MARGIN
    if d < 12.0 and exit_blocked:
        if can_stop:                         # don't block the box: wait at the stop line if the exit is full
            return "junction_blocked", d - TL_MARGIN
        if v < BOX_V and d + d_in - BOX_MARGIN > v * v / (2 * 6.0) + 0.3:
            return "junction_blocked", 0.0
    return None


def target_for_speed(v, lab):
    """The expert's target speed had the ego been driving at `v`, from the speed-independent parts of its plan
    (target_nolight, lt_over, lt_d, lt_st, lt_trem, lt_blocked, optional lt_in; see Expert.plan). Relabels recorded frames with
    counterfactual ego speeds, so a speed-input model learns how the speed changes the decision.
    止まれ (optional ss_d, ss_go: the pending stop line ahead and the target without it): standing (v < STOP_SIGN_V)
    within STOP_SIGN_MARGIN + STOP_SIGN_ZONE of the line, the stop is made and the ego goes on (ss_go); at any other
    speed the line still binds (target_nolight). A single frame cannot tell "stopped here already" from "about to
    stop", except by the speed: these pairs, from the same images, are what teaches it (models trained only on the
    states their DAgger visited either froze at the line or rolled over it)."""
    target = float(lab["target_nolight"])
    ss_d, ss_go = float(lab.get("ss_d", math.nan)), float(lab.get("ss_go", math.nan))
    if math.isfinite(ss_d) and math.isfinite(ss_go) and v < STOP_SIGN_V and ss_d <= STOP_SIGN_MARGIN + STOP_SIGN_ZONE:
        target = ss_go
    if lab["lt_over"] and v < 3.0:
        target = 0.0
    d = float(lab["lt_d"])
    if math.isfinite(d):
        d_in = float(lab.get("lt_in", math.nan))
        stop = light_stop(v, d, int(lab["lt_st"]), float(lab["lt_trem"]), bool(lab["lt_blocked"]),
                          d_in if math.isfinite(d_in) else BOX_IN)
        if stop:
            target = min(target, stop_profile(stop[1], Expert.B_COMF))
    return 0.0 if target < 0.3 else target


class Expert:
    B_COMF = 2.5          # m/s^2 used for stopping profiles
    GAP0_VEH = 4.0        # standstill gap to vehicles (bumper to bumper)
    GAP0_PED = 5.0        # standstill gap to pedestrians
    A_LAT = 2.0

    def __init__(self, env):
        self.env = env
        self._ss_route, self._ss_done = None, set()    # 止まれ lines (route s) the ego has stopped at on this route
        self._bk_wait = 0.0                            # s waited before a left turn for a bicycle standing beside
        self.last_bikes = None                         # bike_scan of the ego's own last plan (collect.py)
        self._pk_route, self._pk_go = None, set()      # parked-car groups the ego has set off to pass (this route)
        self.last_parked = None                        # parked_scan of the ego's own last plan (collect.py)

    def path_local(self, route, s, pose, bikes=None, parked=None):
        """The label waypoints in the frame of `pose`. With bicycles about (bike_scan; computed here when `bikes` is
        not given) the path moves over to the right inside the lane round the ones the ego passes; with parked cars
        (parked_scan, likewise), out round the ones it passes (over the centre line where it has to)."""
        sw = np.minimum(s + PATH_S, route.poly.length)
        pts = route.poly.interp(sw)
        w = self.env.world
        if parked is None and getattr(w, "parked", None) is not None and w.parked.n:
            parked = self.parked_scan(route, s, w.ego.v, False)
        if parked:
            off_pk = self.parked_offsets(parked, sw)
            if off_pk.any():
                h = route.poly.heading(sw)
                pts = pts + np.stack([np.sin(h), -np.cos(h)], -1) * off_pk[:, None]
        if bikes is None and getattr(w, "bikes", None) is not None and w.bikes.n:
            bikes = self.bike_scan(route, s, pose, w.ego.v)
        if bikes is not None and bikes["want"].any():
            reach = w.ego.LENGTH / 2 + BIKE_LEN / 2
            off = np.zeros(len(sw))
            for j in np.nonzero(bikes["want"] > 0.0)[0]:
                ahead = bikes["s"][j] - sw - reach          # the ego's front bumper to the bicycle's rear wheel
                behind = -ahead - 2 * reach                 # its rear bumper to the bicycle's front wheel
                f = np.where(ahead > 0.0, (BIKE_IN[0] - ahead) / (BIKE_IN[0] - BIKE_IN[1]),
                             np.where(behind > 0.0, (BIKE_OUT[1] - behind) / (BIKE_OUT[1] - BIKE_OUT[0]), 1.0))
                # ... and only on the bicycle's own road, from BIKE_START into it: none of it in the junction before
                g = np.clip((sw - bikes["s0"][j]) / BIKE_START, 0.0, 1.0)
                off = np.maximum(off, np.minimum(bikes["want"][j] * np.clip(f, 0.0, 1.0), bikes["cap"][j] * g))
            h = route.poly.heading(sw)
            pts = pts + np.stack([np.sin(h), -np.cos(h)], -1) * off[:, None]
        return world_to_local(pts, *pose)

    def parked_scan(self, route, s, v, real):
        """The groups of parked cars (keisim/parked.py) beside the route from just behind the ego to 45 m ahead, for a
        car at route position `s` -> [{g, s_lo, s_hi (route s of the group's rear and front), s_lane0 (where their
        lane begins on the route), ahead (front bumper to their rear), behind (rear bumper past their front), need
        (how far out: PK_CLEAR beside them), go (passing them: inside the lane when that is enough, else once set
        off), lane, G}]. real (the ego itself): the nearest group the ego has to pass over the centre line is set off
        for (self._pk_go) from PK_DECIDE behind it on, once the oncoming lane is clear (Traffic.parked_oncoming_clear,
        a privileged check of the oncoming traffic, as the NPCs'), or right behind a car passing it (a convoy:
        Traffic.parked_follow)."""
        w = self.env.world
        pk, town, ego, tr = w.parked, w.town, w.ego, w.traffic
        hl, hw = ego.LENGTH / 2, ego.WIDTH / 2
        if self._pk_route is not route:
            self._pk_route, self._pk_go = route, set()
        out = []
        k0, k1 = route.lane_index_at(s - 30.0), route.lane_index_at(s + 60.0)
        for k in range(k0, k1 + 1):
            lid = route.lanes[k]
            gs = pk.lane_groups.get(lid)
            if not gs:
                continue
            lane = town.lanes[lid]
            base = float(route.offsets[k] - route.s0[k])            # route s of the lane's own s = 0
            for g in gs:
                G = pk.groups[g]
                s_lo, s_hi = base + G["s_lo"], base + G["s_hi"]
                ahead, behind = s_lo - (s + hl), (s - hl) - s_hi
                if behind > PK_OUT[1] or ahead > 45.0:
                    continue
                need = min(G["q"] + PK_CLEAR + hw, lane.width - hw - 0.1)
                free = need <= lane.width / 2 - hw - PK_KEEP
                out.append({"g": g, "s_lo": s_lo, "s_hi": s_hi, "s_lane0": base, "ahead": ahead, "behind": behind,
                            "need": need, "go": free or g in self._pk_go, "lane": lane, "G": G})
        if real:
            tr.ego_pk_go = self._pk_go                   # (the oncoming NPCs give way to the ego passing them)
            self._pk_go &= {o["g"] for o in out}
            for o in out:
                if o["go"]:
                    continue
                if 0.0 < o["ahead"] <= PK_DECIDE:
                    t_me = Traffic._reach(o["s_hi"] + PK_ZONE[1] - (s - hl), v, PK_PASS_V, 1.5)
                    s_me = o["G"]["s_lo"] - (o["ahead"] + hl)              # the ego's centre on that lane
                    if tr.parked_oncoming_clear(o["lane"], o["G"], t_me, s_me=s_me):
                        tr.pk_convoy[o["g"]] = 1                         # the first of a convoy
                    elif tr.parked_follow(o["lane"], o["g"], s_me, hl, tr.cars_by_lane()) and \
                            tr.parked_oncoming_clear(o["lane"], o["G"], t_me):
                        tr.pk_convoy[o["g"]] = tr.pk_convoy.get(o["g"], 0) + 1     # following the car ahead past it
                    else:
                        break
                    self._pk_go.add(o["g"])
                    o["go"] = True
                elif o["ahead"] <= 0.0:          # beside it already (e.g. it started there): out round it
                    self._pk_go.add(o["g"])
                    o["go"] = True
                break                            # the nearest one first
        return out

    def parked_offsets(self, parked, sw):
        """How far right of the route's line the ego is to be with its centre at route positions `sw`, round the
        parked cars it passes (parked_scan): PK_IN before them to PK_OUT past them, and only from PK_START into
        their road (none of it in the junction before)."""
        hl = self.env.world.ego.LENGTH / 2
        sw = np.asarray(sw, float)
        off = np.zeros(len(sw))
        for o in parked:
            if not o["go"]:
                continue
            ahead, behind = o["s_lo"] - (sw + hl), (sw - hl) - o["s_hi"]
            f = np.where(ahead > 0.0, (PK_IN[0] - ahead) / (PK_IN[0] - PK_IN[1]),
                         np.where(behind > 0.0, (PK_OUT[1] - behind) / (PK_OUT[1] - PK_OUT[0]), 1.0))
            g = np.clip((sw - o["s_lane0"]) / PK_START, 0.0, 1.0)
            off = np.maximum(off, o["need"] * np.clip(f, 0.0, 1.0) * g)
        return off

    def peds_hidden(self, pose):
        """The people the expert does not see (TrafficConfig.dart_out): the children hiding in front of parked cars,
        and those running out while the parked car still hides them from the rig's first camera on `pose`."""
        w = self.env.world
        pd = w.peds
        hide = pd.mode == pd.HIDE
        run = pd.dart & ~hide
        if run.any():
            c = self.env.cfg.camera
            x, y, yaw = float(pose[0]), float(pose[1]), float(pose[2])
            cam = (x + c.x * math.cos(yaw) - c.y * math.sin(yaw), y + c.x * math.sin(yaw) + c.y * math.cos(yaw))
            idx = np.nonzero(run)[0]
            hide[idx] = w.parked.hides(cam, pd.xy[idx], near=60.0)
        return hide

    def bike_scan(self, route, s, pose, v):
        """Bicycles (TrafficConfig.bicycles) riding beside the route, for a car at `pose` (route position `s`, speed
        `v`) -> {"along": riding along the route within BIKE_SIDE of the car's side, on its left; "s": their route
        positions; "d": how far left of the route's line; "room": how far the ego may move over to the right for each
        (as the NPCs: inside its lane, BIKE_KEEP from the lane's edge, nothing on connectors, during lane changes
        and where the pass would end within BIKE_END of the lane's end, BIKE_END_LEFT before a left turn, and
        growing over the first BIKE_START of a road; beside a bicycle the ego stays as far over as it is); "cap",
        "s0": that room without the last rule, and where the bicycle's road begins on the route (path_local);
        "want": how far it does move over (BIKE_FREE beside the bicycle, if there is that much room); "beside": alongside the ego with its rear wheel not yet past the front
        bumper, and clear of its side (nothing to stop for: the ego keeps its line); "visible": seen by the camera
        (EnvConfig.expert_bike_visible; else all); "behind_unseen": not seen, behind the ego's front and faster than
        it (left out of everything above and of bike_rules); "nopass": not to be passed at all, in a junction or where
        the pass would end within BIKE_END[0] of one (BIKE_END_LEFT[0] of a left turn) (bike_rules)}. No state: the
        path of a
        displaced camera (collect.py) uses it too."""
        env = self.env
        w = env.world
        bk, town, ego = w.bikes, w.town, w.ego
        hl, hw, hb = ego.LENGTH / 2, ego.WIDTH / 2, BIKE_LEN / 2
        n = bk.n
        out = {"along": np.zeros(n, bool), "beside": np.zeros(n, bool), "s": np.zeros(n), "d": np.zeros(n),
               "room": np.zeros(n), "want": np.zeros(n), "cap": np.zeros(n), "s0": np.zeros(n),
               "visible": self.bikes_seen(pose) if env.cfg.expert_bike_visible else np.ones(n, bool),
               "behind_unseen": np.zeros(n, bool), "nopass": np.zeros(n, bool)}
        lat = route.poly.project(np.array([pose[0], pose[1]], float), s - 8.0, s + 8.0)[1]
        p0 = route.poly.interp(s)
        for j in np.nonzero(np.hypot(*(bk.xy - p0).T) < 60.0)[0]:
            s_j, d_j = route.poly.project(bk.xy[j], s - 15.0, s + 55.0)
            if not 0.2 < d_j < hw + BIKE_SIDE:
                continue
            if abs(math.hypot(*(bk.xy[j] - route.poly.interp(s_j))) - d_j) > 0.3:
                continue                                    # beyond the ends of that stretch
            if abs(wrap(bk.yaw[j] - float(route.poly.heading(s_j)))) > 0.7:
                continue                                    # crossing the route: an obstacle like any other
            if not out["visible"][j] and float(bk.v[j]) > v + 0.3 and s_j < s + hl:
                out["behind_unseen"][j] = True              # expert_bike_visible: coming up unseen from behind
                continue
            out["along"][j], out["s"][j], out["d"][j] = True, s_j, d_j
            k = route.lane_index_at(s_j)
            lane = town.lanes[route.lanes[k]]
            vb = float(bk.v[j])
            c = cap = 0.0
            s0 = s_j - route.local_s(s_j, k)                # where the bicycle's lane begins on the route
            if lane.kind == "road" and not any(ch["s_a"] - 30.0 < s_j < ch["s_b"] + 10.0 for ch in route.changes):
                # where the bicycle will be when the ego is past it: no passing into the junction
                behind = s - s_j - hl - hb
                s_done = route.local_s(s_j, k)
                if behind < BIKE_OUT[0]:
                    s_done += vb * (BIKE_OUT[0] - behind) / max(max(v, vb + BIKE_PASS_DV) - vb, 1.0)
                nxt = town.lanes[route.lanes[k + 1]] if k + 1 < len(route.lanes) else None
                turn = nxt.turn if nxt is not None and nxt.kind == "conn" else None
                e0, e1 = BIKE_END_LEFT if turn == "left" else BIKE_END
                cap = max(0.0, lane.width / 2 - hw - BIKE_KEEP) * min(max((lane.length - s_done - e0) / (e1 - e0), 0.0), 1.0)
                # ... and no passing it at all, not even inside the lane (bike_rules), where the pass would not end
                # before the junction (it would go on in it, below), and BIKE_END_LEFT[0] before a left turn (the ego
                # would turn left across it: 巻き込み)
                out["nopass"][j] = turn is not None and \
                    lane.length - s_done < (BIKE_END_LEFT[0] if turn == "left" else BIKE_END[0])
                # the move over begins on the bicycle's road (path_local): less of it beside one that has just
                # entered. A path moved over for a bicycle on the road after a right turn ran through the junction
                # 0.5 m to the right, and the ego waiting there for oncoming cars stood in their way (long3c
                # 1012/9400: the oncoming car and the ego blocked each other for good)
                c = cap * min(max((s_j - s0) / BIKE_START, 0.0), 1.0)
                # TrafficConfig.bike_overtake: over the centre line when the oncoming lane stays clear for the pass
                # (Traffic.overtake_room, as the NPCs), from OVERTAKE_AHEAD behind the rider until past it
                if w.traffic.cfg.bike_overtake and not out["nopass"][j]:
                    need = max(hw + 0.3 + BIKE_FREE + 0.05 - d_j, 0.0)
                    ds_ = s_j - s - hl - hb
                    if need > c + 0.05 and -(2 * hl + 2 * hb + BIKE_OUT[0]) < ds_ < OVERTAKE_AHEAD and \
                            lane.speed_limit > vb + 2.0:
                        k0 = route.lane_index_at(s - hl)
                        s_back = route.local_s(s - hl, k) if k0 == k else -1.0
                        o = w.traffic.overtake_room(lane, s_back, route.local_s(s_j, k), vb, need, lane.speed_limit)
                        if o > c:
                            c = cap = o
            if lane.kind == "conn":
                # in a junction (on the route's connector): the rider's line and the ego's are not side by side there
                # (suburban 2007/9900: the ego caught up with a rider on its right turn and ran into it; 2001/9900: it
                # passed one into a bent "straight" connector and cut into it there)
                out["nopass"][j] = True
            ds = s_j - s
            if -(hl + hb + BIKE_OUT[0]) < ds < hl + hb + 2.0:
                hold = min(max(-lat, 0.0), 0.8)
                if hold > c:
                    c = cap = hold
                    s0 = -1e9
                out["beside"][j] = ds < hl + hb + 0.3 and d_j - lat - BIKE_R > hw + 0.1
            out["room"][j], out["cap"][j], out["s0"][j] = c, cap, s0
            out["want"][j] = min(max(hw + 0.3 + BIKE_FREE + 0.05 - d_j, 0.0), c)
        return out

    def parked_rules(self, parked, pts, cum, route, s):
        """The speed rules for parked cars (parked_scan) -> target speed (inf: none binds). Behind a group it does not
        pass yet (the oncoming lane is not clear) it waits PK_WAIT behind it; the corridor (pts: moved out round the
        ones it passes) keeps PK_GAP0 from any parked car still in the way; passing one, it slows to PK_PASS_V by
        PK_SLOW_AT before its rear (PK_SLOW_B) and keeps to it until its rear is a metre past its front (a child may
        run out from in front of it)."""
        w = self.env.world
        ego = w.ego
        target = math.inf
        # an NPC passing parked cars on the other side of the road: wait short of its passing stretch (on the ego's
        # lane), as the NPCs do (Traffic._parked_gaps)
        active = set(w.traffic.pk_go.values())
        if active:
            pk, hl = w.parked, ego.LENGTH / 2
            k0, k1 = route.lane_index_at(s), route.lane_index_at(s + 45.0)
            for k in range(k0, k1 + 1):
                for g in pk.opp_groups.get(route.lanes[k], ()):
                    if g in active:
                        d = float(route.offsets[k] - route.s0[k]) + pk.groups[g]["opp_zone"][0] - (s + hl)
                        if 0.0 < d < 40.0:
                            target = min(target, stop_profile(d - PK_GIVE_ROOM, self.B_COMF))
        for o in parked:
            if o["behind"] > 1.0:
                continue
            if not o["go"]:
                if o["ahead"] > 0.0:
                    target = min(target, stop_profile(o["ahead"] - PK_WAIT, self.B_COMF))
                continue
            target = min(target, math.sqrt(PK_PASS_V ** 2 + 2 * PK_SLOW_B * max(o["ahead"] - PK_SLOW_AT, 0.0)))
        pk = w.parked
        near = np.nonzero(np.hypot(*(pk.xy - np.array([ego.x, ego.y])).T) < 60.0)[0]
        if len(near):
            cxy, cr, own = pk.circles()
            m = np.isin(own - PARKED_OWNER, near)
            if m.any():
                g, _, _ = corridor_gaps(pts[None], cum[None], np.ones((1, len(pts)), bool),
                                        np.array([[ego.x, ego.y]]), np.array([ego.yaw]), np.array([ego.LENGTH / 2]),
                                        np.array([ego.WIDTH / 2]), cxy[m], cr[m], own[m], np.zeros(int(m.sum())),
                                        np.zeros(int(m.sum())), np.array([-1]), PK_MARGIN)
                if np.isfinite(g[0]):
                    target = min(target, stop_profile(float(g[0]) - PK_GAP0, self.B_COMF))
        return target

    def bikes_seen(self, pose):
        """The riders the rig's first camera on `pose` sees right now (EnvConfig.expert_bike_visible)."""
        w = self.env.world
        c = self.env.cfg.camera
        x, y, yaw = float(pose[0]), float(pose[1]), float(pose[2])
        cam = (x + c.x * math.cos(yaw) - c.y * math.sin(yaw), y + c.x * math.sin(yaw) + c.y * math.cos(yaw))
        return w.bikes.visible_from(cam, yaw, math.radians(c.fov_deg) / 2, c.max_dist, w.town)

    def with_hidden(self, conn, on_lane, pose):
        """EnvConfig.expert_hidden_cars: the give-way tables `on_lane` with a car (HIDE_DIMS, at the lane's speed
        limit) at the nearest spot of each lane `conn` gives way to that the rig's first camera on `pose` cannot see
        (Traffic.hidden_spot) -> a new dict, or on_lane itself when every lane is in view. Such a car counts only
        while its approach has green or yellow (min_arrival: on yellow, if it would not stop), and on the connector
        itself (inside the junction) only on green."""
        w = self.env.world
        tr, lanes = w.traffic, w.town.lanes
        c = self.env.cfg.camera
        x, y, yaw = float(pose[0]), float(pose[1]), float(pose[2])
        cam = (x + c.x * math.cos(yaw) - c.y * math.sin(yaw), y + c.x * math.sin(yaw) + c.y * math.cos(yaw))
        half = math.radians(c.fov_deg) / 2
        out = on_lane
        self.hidden_why = []
        for b, _, s2 in conn.yields:
            spot = tr.hidden_spot(b, s2, cam, yaw, half, c.max_dist, w.town, why=True)
            if spot is None:
                continue
            lid, sl, why = spot
            st = w.town.signal_state_for_lane(lanes[b].pred[0], w.t)
            if st == TL_RED or (lid == b and st != TL_GREEN):
                continue            # (one hidden all along does not run the red: the ego clears the junction)
            if out is on_lane:
                out = dict(on_lane)
            self.hidden_why.append(why)
            row = (sl, lanes[lid].speed_limit, HIDE_DIMS[0], False, None if lid == b else b, None, False)
            out[lid] = sorted(list(out.get(lid, ())) + [row], key=lambda e: -e[0])
        return out

    def rider_crossings(self, route, s, v, pose, hl):
        """The speed for the sidewalk riders on their way across a road without a zebra whose line the route crosses
        within 40 m (Expert.plan) -> target (inf: none binds)."""
        sw = self.env.world.sw_bikes
        seen = self.riders_seen(pose) if self.env.cfg.expert_bike_visible else None
        s_front = s + hl
        sp = np.arange(max(s_front - 2.0 * hl - 1.0, route.s_start), min(s_front + 40.0, route.poly.length), 0.5)
        if len(sp) < 2:
            return math.inf
        rp = route.poly.interp(sp)
        h = route.poly.heading(sp)
        nrm = np.stack([-np.sin(h), np.cos(h)], -1) * (self.env.world.ego.WIDTH / 2 + RIDER_SIDE)
        lines = (rp, rp + nrm, rp - nrm)                         # the path and the sides of the body along it
        target = math.inf
        for i, lk, d_kerb in sw.crossing_ahead():
            if seen is not None and not seen[i]:
                continue
            a = np.array(lk["poly"].interp1(max(lk["u_in"] - RIDER_SIDE, 0.0)))
            b = np.array(lk["poly"].interp1(lk["u_out"]))
            best = None                                          # (route s, fraction along the rider's line)
            for q in lines:
                for k in range(len(q) - 1):
                    t = _seg_cross(a, b, q[k], q[k + 1])
                    if t is not None:
                        s_k = float(sp[k]) + 0.5 * float(_seg_frac(q[k], q[k + 1], a, b))
                        if best is None or s_k < best[0]:
                            best = (s_k, t)
                        break
            if best is None:
                continue
            s_x, t = best
            d_e = s_x - s_front - BIKE_W / 2                     # front bumper to the rider's line
            if d_e < 0.5:
                continue                                         # (on it already: clear it)
            d_r = d_kerb - RIDER_SIDE + t * (lk["u_out"] - lk["u_in"] + RIDER_SIDE)   # the rider to that point
            if d_r < -1.0:
                continue
            t_r = max(d_r - BIKE_LEN, 0.0) / max(float(sw.v[i]), 1.0)
            t_c = (d_e + 2.0 * hl + BIKE_LEN + 1.0) / max(v, 2.0)
            if t_r < t_c + 1.0 and t_r < 6.0:
                target = min(target, stop_profile(d_e - CW_MARGIN, self.B_COMF))
        return target

    def riders_seen(self, pose):
        """The sidewalk riders the rig's first camera on `pose` sees right now (EnvConfig.expert_bike_visible)."""
        w = self.env.world
        c = self.env.cfg.camera
        x, y, yaw = float(pose[0]), float(pose[1]), float(pose[2])
        cam = (x + c.x * math.cos(yaw) - c.y * math.sin(yaw), y + c.x * math.sin(yaw) + c.y * math.cos(yaw))
        return w.sw_bikes.visible_from(cam, yaw, math.radians(c.fov_deg) / 2, c.max_dist, w.town)

    def bike_rules(self, route, s, v, bikes, pts, cum, real):
        """The speed rules for bicycles -> target speed (inf: none binds). Behind one the ego cannot pass (less
        than BIKE_MIN beside it on the path bike_scan allows) it follows, BIKE_GAP0 behind at a stand. Passing
        with less than BIKE_FREE beside one: at BIKE_PASS_V, or BIKE_PASS_DV faster than the bicycle. Bicycles
        crossing the route are obstacles with BIKE_MIN beside them, and so is where they will be within 2.4 s.
        In and into a junction, and before a left turn, the ego passes none ahead of it at all (bike_scan "nopass": it
        follows them, BIKE_GAP0 behind at a stand; one standing for BIKE_LEFT_WAIT s while the ego stands is passed
        after all), and in the junction it stops for one beside it, level with it or ahead (it goes first).
        巻き込み確認: before a left turn (the front bumper within BIKE_LEFT of the lane's end and not past it) the ego
        stops at its stop line (or the lane's end) while a bicycle beside or behind it would reach the turn before
        the ego has cleared it plus BIKE_LEFT_MARGIN; one standing beside goes first (for BIKE_LEFT_WAIT s at most).
        The riders behind are outside a camera looking ahead: a privileged check (the mirrors), unless
        EnvConfig.expert_bike_visible, which leaves the 巻き込み確認 to the riders the camera sees (bikes["visible"])."""
        w = self.env.world
        bk, town, ego = w.bikes, w.town, w.ego
        hl, hw, hb = ego.LENGTH / 2, ego.WIDTH / 2, BIKE_LEN / 2
        target = math.inf
        cxy, cr, own, csp, cyw = bk.circles(predict=True)
        keep = (np.arange(len(own)) < bk.n * NCB) | ~bikes["along"][own]     # no predictions for the ones alongside
        keep &= ~bikes["behind_unseen"][own]             # (expert_bike_visible: nor any circle of these)
        one = np.ones((1, len(pts)), bool)
        org, hd = np.array([[ego.x, ego.y]]), np.array([ego.yaw])
        sweep = 0.0                     # EnvConfig.expert_bike_sweep: the front corner off the path
        if self.env.cfg.expert_bike_sweep:
            sweep = hl * abs(math.sin(float(wrap(ego.yaw - float(route.poly.heading(s))))))
        for free in (False, True):
            m = keep if free else keep & ~bikes["beside"][own]
            if not m.any():
                continue
            mg = (BIKE_FREE if free else BIKE_MIN) - bikes["room"][own[m]] + sweep
            g, vl, _ = corridor_gaps(pts[None], cum[None], one, org, hd, np.array([hl]), np.array([hw]), cxy[m],
                                     cr[m], own[m], csp[m], cyw[m], np.array([-1]), mg[None, :])
            if not np.isfinite(g[0]):
                continue
            if free:
                v_p = max(BIKE_PASS_V, float(vl[0]) + BIKE_PASS_DV)
                target = min(target, math.sqrt(v_p ** 2 + 2 * 1.6 * max(float(g[0]), 0.0)))
            else:
                target = min(target, stop_profile(float(g[0]) - BIKE_GAP0, self.B_COMF))
        # no passing in or into a junction, nor before a left turn (bike_scan "nopass"): a rider ahead there is
        # followed (BIKE_GAP0 behind it at a stand), not passed inside the lane. The ego turned left across one
        # (巻き込み: roadtypes 1013/9900 with parked cars) and ran into one on its right turn and on a bent "straight"
        # connector (suburban 2007/9900, 2001/9900). One standing there for good is passed after all (BIKE_LEFT_WAIT,
        # as one standing beside the ego below)
        # In the junction, one level with the ego or ahead of it beside it goes first: the ego stops (it came up on
        # the left of the ego and turns across it: roadtypes 1017/9900 with parked cars, the ego slow behind another)
        stand = False                   # a rider standing beside or ahead of the ego before its left turn
        in_jn = town.lanes[route.lanes[route.lane_index_at(s)]].kind == "conn"
        for j in np.nonzero(bikes["nopass"] & bikes["along"] & bikes["visible"])[0]:
            ds = bikes["s"][j] - s
            if ds < hl + hb + 1.0:
                if ds < 0.0 or not (in_jn or town.lanes[route.lanes[route.lane_index_at(bikes["s"][j])]].kind == "conn"):
                    continue                                # behind the ego, or before the junction: 巻き込み確認 below
                gap = 0.0                                   # level with it in the junction: let it go first
            else:
                gap = ds - hl - hb - BIKE_GAP0
            if float(bk.v[j]) < 0.3:
                stand = True
                if self._bk_wait > BIKE_LEFT_WAIT:
                    continue
            target = min(target, stop_profile(gap, self.B_COMF))
        # 巻き込み確認
        s_front = s + hl
        for jn in route.junctions:
            if jn["s_in"] - s_front > BIKE_LEFT:
                break
            conn = town.lanes[jn["lane"]]
            if jn["s_in"] < s_front - 0.5 or conn.kind != "conn" or conn.turn != "left":
                continue
            lin = town.lanes[conn.pred[0]]
            d = jn["s_in"] - s_front - (lin.length - lin.stop_s if lin.stop_s is not None else 0.0)
            if d <= -0.5:
                break
            t_clear = clear_time(jn["s_in"] + 1.0 - s_front, min(v, 5.0), ego.LENGTH) + BIKE_LEFT_MARGIN
            for j in np.nonzero(bikes["along"] & bikes["visible"])[0]:
                ds, vb = bikes["s"][j] - s, float(bk.v[j])
                if ds >= hl + hb + 1.0:
                    continue                                # ahead of the ego: the corridor check
                if vb < 0.3:
                    if ds < -(hl + hb):
                        continue                            # standing behind the ego
                    stand = True
                    if self._bk_wait > BIKE_LEFT_WAIT:
                        continue                            # standing there for good: the ego goes first
                    t_b = 0.0
                else:
                    t_b = Traffic._reach(max(jn["s_in"] + 1.0 - bikes["s"][j] - hb, 0.0), vb, float(bk.cruise[j]), 1.0)
                if t_b < t_clear:
                    target = min(target, stop_profile(max(d - 0.6, 0.0), self.B_COMF))
            break
        if real:
            # the wait lasts until the ego is past its stop line (or the rider rides on): were it to end with the
            # rule, the ego would set off for one step every BIKE_LEFT_WAIT s, and stand beside the rider for good
            if not stand:
                self._bk_wait = 0.0
            elif v < 0.3:
                self._bk_wait += self.env.cfg.dt * self.env.cfg.action_repeat
        return target

    def lane_change_gap(self, route, s, v):
        """The next lane change of the route if it has not started and starts within LC_CHECK m of the ego (route
        position `s`), or within the ego's stopping distance: (index in route.changes, [(dx, v)] of the cars in its
        target lane that leave no room for it (route.change_room), dx along that lane from the ego, + ahead).
        (None, []) otherwise. The cars on the connectors into the target lane count too (just out of the junction
        behind), and the NPCs changing into it (Traffic.lane_cars). A camera looking ahead cannot see the cars behind:
        this is a privileged check (mirrors / a rear camera)."""
        w = self.env.world
        town = w.town
        for i, ch in enumerate(route.changes):
            if s >= ch["s_a"] - 0.3:
                continue                                   # under way or done
            if ch["s_a"] - s > max(LC_CHECK, v * v / (2 * self.B_COMF) + 3.0):
                break                                      # (checked from where the ego could stop before it)
            A, B = town.lanes[ch["from"]], town.lanes[ch["to"]]
            s_e = link_map(A, B, route.local_s(s, ch["k"] - 1))
            bad = [(sn - s_e, vn) for sn, vn, ln in w.traffic.lane_cars(B.id)
                   if not change_room(sn - s_e, vn, ln, v, w.ego.LENGTH)]
            return i, bad
        return None, []

    def plan(self, pose=None, s=None):
        env = self.env
        w = env.world
        route = env.route
        ego = w.ego
        real = pose is None and s is None           # the ego itself (not a displaced camera): updates the 止まれ memory
        if pose is None:
            pose = ego.pose
        if s is None:
            s = env.s_ego
        v = ego.v
        hl = ego.LENGTH / 2
        # --- lane change (multi-lane roads, route.py): just before it starts, the target lane needs room beside and
        # behind the ego. Without it the change moves on along its window (the path ahead changes) while the ego
        # lets the car in the way pass (or falls behind it); at the window's end the ego waits for the room there.
        lc_i, lc_bad = self.lane_change_gap(route, s, v) if route.changes else (None, [])
        if lc_bad and real:
            ch = route.changes[lc_i]
            if ch["s_a"] - s < LC_PUSH and ch["a0"] < ch["a_max"]:
                route.retime_change(lc_i, route.local_s(s, ch["k"] - 1) + LC_PUSH_TO)
        bikes = self.bike_scan(route, s, pose, v) if w.bikes is not None and w.bikes.n else None
        if real:
            self.last_bikes = bikes
        parked = self.parked_scan(route, s, v, real) if w.parked is not None and w.parked.n else None
        if real:
            self.last_parked = parked
        path = self.path_local(route, s, pose, bikes, parked if parked is not None else [])
        reason = "cruise"
        if w.town.speed_varies:          # road types: the route's own limits
            v_lim = route.speed_limit_ahead(s + hl)
        else:
            v_lim = w.town.cfg.speed_limit
        target = v_lim

        # --- curvature envelope
        ss = np.arange(0.0, 45.0, 1.0) + s
        ss = ss[ss < route.poly.length]
        k = np.abs(route.curvature_at(ss))
        vc = np.sqrt(self.A_LAT / np.maximum(k, 1e-4))
        v_curve = float(np.min(np.sqrt(vc ** 2 + 2 * 1.6 * (ss - s))))
        if v_curve < target:
            target, reason = v_curve, "curve"

        # --- obstacles along the route corridor
        look = 42.0
        sp = np.arange(0.0, look, 1.0) + s
        sp = sp[sp < route.poly.length]
        pts = route.poly.interp(sp)
        cum = sp - s
        if parked:                       # out round the parked cars it passes (path_local)
            off_pk = self.parked_offsets(parked, sp)
            if off_pk.any():
                h = route.poly.heading(sp)
                pts = pts + np.stack([np.sin(h), -np.cos(h)], -1) * off_pk[:, None]
        tr = w.traffic
        cxy, cr, cow = tr.circles()
        csp, cyw = tr.v[cow], tr.yaw[cow]
        cmg = np.full(len(cow), 0.45)
        peds = w.peds
        if peds.n:
            # current + short-horizon predicted positions for crossing pedestrians
            vel = peds.velocity_vectors()
            crossing = peds.mode == peds.CROSS
            pxy0 = peds.xy
            if getattr(w, "darts", None):           # the children it cannot see yet (TrafficConfig.dart_out)
                hidden = self.peds_hidden(pose)
                if hidden.any():
                    pxy0 = peds.xy.copy()
                    pxy0[hidden] = 1e6
            pp = [pxy0]
            for tau in (0.8, 1.6, 2.4):
                pp.append(np.where(crossing[:, None], pxy0 + vel * tau, pxy0))
            pxy = np.concatenate(pp)
            m = len(pp)
            cxy = np.concatenate([cxy, pxy])
            cr = np.concatenate([cr, np.full(len(pxy), 0.35)])
            cow = np.concatenate([cow, np.tile(-2 - np.arange(peds.n), m)])
            csp = np.concatenate([csp, np.zeros(len(pxy))])
            cyw = np.concatenate([cyw, np.zeros(len(pxy))])
            if w.town.in_road_walkways or peds.cw_on:   # people walking in a 路側帯: passed closely (slowly, see
                # below); people waiting at a zebra's kerb: closely too
                close = peds.walking_in_road() | peds.waiting_at_kerb()
                cmg = np.concatenate([cmg, np.tile(np.where(close, 0.25, 1.0), m)])
            else:
                cmg = np.concatenate([cmg, np.full(len(pxy), 1.0)])
        sw = getattr(w, "sw_bikes", None)
        if sw is not None and sw.n:
            # sidewalk riders (keisim/sidewalk_bikes.py) in or at the carriageway, and where the ones on their way into
            # it will be (expert_bike_visible: only those the first camera sees)
            rx, ro = sw.circles()
            fut = sw.coming()
            if env.cfg.expert_bike_visible:
                seen = self.riders_seen(pose)
                keep = seen[ro]
                rx, ro = rx[keep], ro[keep]
                fut = [f for f in fut if seen[f[0]]]
            if fut:
                rx = np.concatenate([rx, np.array([f[1] for f in fut])])
                ro = np.concatenate([ro, np.array([f[0] for f in fut], int)])
            if len(rx):
                cxy = np.concatenate([cxy, rx])
                cr = np.concatenate([cr, np.full(len(rx), BIKE_R)])
                cow = np.concatenate([cow, -2 - (peds.n + ro)])
                csp = np.concatenate([csp, np.zeros(len(rx))])
                cyw = np.concatenate([cyw, np.zeros(len(rx))])
                cmg = np.concatenate([cmg, np.full(len(rx), 1.0)])
        gap, lead_v, lead_o = corridor_gaps(pts[None], cum[None], np.ones((1, len(pts)), bool),
                                            np.array([[ego.x, ego.y]]), np.array([ego.yaw]), np.array([hl]),
                                            np.array([ego.WIDTH / 2]), cxy, cr, cow, csp, cyw,
                                            np.array([-1]), cmg[None, :])
        if tr.cfg.npc_sweep and tr.n:   # as the NPCs (TrafficConfig.npc_sweep): the corners of its body on a turn
            g_s, v_s, o_s = sweep_gaps(pts[None], cum[None], np.ones((1, len(pts)), bool),
                                       route.curvature_at(sp)[None], np.array([[ego.x, ego.y]]), np.array([ego.yaw]),
                                       np.array([hl]), np.array([ego.WIDTH / 2]), cxy, cr, cow, csp, cyw,
                                       np.array([-1]), cmg[None, :])
            if g_s[0] < gap[0]:
                gap, lead_v, lead_o = g_s, v_s, o_s
        g = float(gap[0])
        if np.isfinite(g):
            g0 = self.GAP0_PED if lead_o[0] <= -2 else self.GAP0_VEH
            v_obs = stop_profile(g - g0, self.B_COMF)
            if v_obs < target:
                target, reason = v_obs, ("vehicle" if lead_o[0] > -2 else
                                         "bicycle" if lead_o[0] <= -2 - peds.n else "pedestrian")
        if w.town.in_road_walkways and peds.n:
            # pass people walking beside the lane at PASS_SPEED (they are within the usual 1 m margin)
            walk = peds.walking_in_road()
            if walk.any():
                wxy = peds.xy[walk]
                k = len(wxy)
                g_pass, _, _ = corridor_gaps(pts[None], cum[None], np.ones((1, len(pts)), bool),
                                             np.array([[ego.x, ego.y]]), np.array([ego.yaw]), np.array([hl]),
                                             np.array([ego.WIDTH / 2]), wxy, np.full(k, 0.35), -2 - np.arange(k),
                                             np.zeros(k), np.zeros(k), np.array([-1]), 1.0)
                if np.isfinite(g_pass[0]):
                    v_pass = math.sqrt(PASS_SPEED ** 2 + 2 * 1.6 * max(float(g_pass[0]), 0.0))
                    if v_pass < target:
                        target, reason = v_pass, "pedestrian"

        if parked is not None:
            v_pk = self.parked_rules(parked, pts, cum, route, s)
            if v_pk < target:
                target, reason = v_pk, "parked"

        if bikes is not None:
            v_bk = self.bike_rules(route, s, v, bikes, pts, cum, real)
            if v_bk < target:
                target, reason = v_bk, "bicycle"

        if tr.lcp:          # an NPC that has begun to change into the ego's lane ahead of it: follow it from then on
            k_l = route.lane_index_at(s)
            lane_id = route.lanes[k_l]
            if w.town.lanes[lane_id].kind == "road":
                s_l = route.local_s(s, k_l)
                for j, s_b in tr.changing_into(lane_id):
                    if s_b > s_l:
                        g_lc = s_b - s_l - (ego.LENGTH + tr.dims[j, 0]) / 2
                        v_lc = stop_profile(g_lc - self.GAP0_VEH, self.B_COMF)
                        if v_lc < target:
                            target, reason = v_lc, "vehicle"
        if lc_bad:
            ch = route.changes[lc_i]
            for dx, vn in lc_bad:              # fall in behind the car ahead (one behind: it passes, or the ego waits)
                if dx > 0.0:
                    v_let = max(0.0, vn - 1.0)
                    if v_let < target:
                        target, reason = v_let, "lane_change"
            if ch["a0"] >= ch["a_max"] - 1e-6:      # (stops a metre short: closer in, the change counts as begun)
                v_w = stop_profile(ch["s_a"] - s - 1.0, self.B_COMF)
                if v_w < target:
                    target, reason = v_w, "lane_change"

        # --- give way (two-phase signals): a right turn waits at its connector's wait point, inside the
        # junction, while oncoming traffic would reach the crossing within YIELD_GAP s. Independent of the ego
        # speed, so it is part of target_nolight (the counterfactual labels keep it as it is).
        # Past the wait point (a driving model that came in too fast, or the expert just after setting off) it still
        # stops short of the oncoming lane when a moving car with priority would arrive before the ego has cleared
        # the crossing (plus LATE_MARGIN): earlier labels said "go on" there, which taught models to keep rolling
        # into the oncoming lane after an overshoot. This late check uses the ego speed (rare, on-policy frames).
        # It looks at each crossing still ahead: at signals up to the last one (label version 7), at priority
        # crossings until the ego is at the first (label version 8).
        # Unsignalised crossings with 3+ arms (Town.from_graph: priority crossings) where the ego gives way: 徐行
        # (CROSSING_V) at the wait point, whether a car is coming or not (道路交通法 36 / 42 条: the minor road's
        # approach to a crossing with poor visibility). The cars with priority come from the sides, mostly outside
        # the camera's 100 deg until the last metres: at the old 30 km/h a yield began 9 m before the wait point
        # (median), with the car in view at that moment only half of the time, and models braked too late.
        # After a 止まれ (label version 6): no faster than CROSSING_V from the stop line on (its stop zone, where
        # the line binds harder until the stop is made) up to the wait point. The envelope alone let the ego speed
        # up to 16-21 km/h over the 5-10 m from its stop to the wait point, too fast where the corner hides the cars
        # with priority (KeiView's walls and hedges): models that saw a car late hit it.
        yield_tta = math.nan          # label for the model's auxiliary head: earliest arrival of a car with priority
        hidden = False                # EnvConfig.expert_hidden_cars: the yield binds for a hidden spot alone
        ss_creep = False              # 徐行 after a 止まれ line (diagnostics)
        if tr.has_yields:
            s_front = s + hl

            def tables():
                if not env.cfg.expert_yield_visible:
                    if env.cfg.expert_bike_visible and bikes is not None:
                        return tr.yield_tables(bikes_visible=bikes["visible"])
                    return tr.yield_tables()
                # only the cars the camera (on `pose`: a displaced camera's own view) shows right now
                c = env.cfg.camera
                x, y, yaw = float(pose[0]), float(pose[1]), float(pose[2])
                cam = (x + c.x * math.cos(yaw) - c.y * math.sin(yaw), y + c.x * math.sin(yaw) + c.y * math.cos(yaw))
                half = math.radians(c.fov_deg) / 2
                return tr.yield_tables(visible=tr.visible_from(cam, yaw, half, c.max_dist, w.town,
                                                               cars=env.cfg.expert_hidden_cars),
                                       bikes_visible=None if w.bikes is None else
                                       w.bikes.visible_from(cam, yaw, half, c.max_dist, w.town))
            for jn in route.junctions:
                if jn["s_out"] < s_front:
                    continue
                if jn["s_in"] - s_front > 45.0:
                    break
                conn = w.town.lanes[jn["lane"]]
                if conn.yields:
                    # d_old: the connector's wait point (Lane.wait_s, where the NPCs wait), which decides the branch;
                    # d_wait: where the expert stops (EnvConfig.expert_wait_back short of it, not before the
                    # connector's start). Between the two the give-way rule still holds and stops the car at once.
                    d_old = jn["s_in"] + conn.wait_s - s_front
                    d_wait = jn["s_in"] + wait_back(conn.wait_s, env.cfg.expert_wait_back) - s_front
                    if d_old >= -0.5:
                        if not jn["signalized"] and len(w.town.junctions[jn["junction"]].arms) >= 3:
                            v_x = math.sqrt(CROSSING_V ** 2 + 2 * CROSSING_B * max(d_wait, 0.0))
                            lin = w.town.lanes[conn.pred[0]]            # the approach: its 止まれ line, if any
                            if lin.stop_sign_s is not None and s_front >= (jn["s_in"] - lin.length + lin.stop_sign_s
                                                                           - STOP_SIGN_MARGIN - STOP_SIGN_ZONE):
                                v_x, ss_creep = min(v_x, CROSSING_V), True
                            if v_x < target:
                                target, reason = v_x, "crossing"
                        on = tables()
                        tta = tr.min_arrival(conn, w.t, on)
                        seen_clear = tta >= YIELD_GAP
                        if env.cfg.expert_hidden_cars and jn["signalized"]:
                            on_h = self.with_hidden(conn, on, pose)
                            if on_h is not on:
                                tta = min(tta, tr.min_arrival(conn, w.t, on_h))
                        d_in = jn["s_in"] - s_front
                        if conn.entry_yields and d_in >= -ENTRY_PAST:       # out of a 止まれ road to the left: it waits
                            # at the entry for a right turn into it round the same corner, once that one is in the
                            # junction: before, nothing tells it from a car going straight on (NPCs have no
                            # indicators; the NPCs themselves know, and wait for the ego if it is in first)
                            t_in = tr.min_arrival(conn, w.t, on, yields=conn.entry_yields, inside=True)
                            if t_in < YIELD_GAP:
                                v_y = stop_profile(max(d_in, 0.0), self.B_COMF)
                                if v_y < target:
                                    target, reason, hidden = v_y, "yield", False
                            yield_tta = min(t_in, YIELD_TTA_MAX)
                        yield_tta = min(tta, YIELD_TTA_MAX, yield_tta if yield_tta == yield_tta else math.inf)
                        if tta < YIELD_GAP:
                            v_y = stop_profile(max(d_wait, 0.0), self.B_COMF)
                            if v_y < target:
                                target, reason, hidden = v_y, "yield", seen_clear
                    else:
                        # Every crossing still ahead, each against the time the ego needs to clear it. With the first
                        # one only, a right turn at signals that had passed the oncoming lane went on into the
                        # oncoming left turn merging into the same exit: mc10 rolled through the wait point and the
                        # labels said "go" from there (5 of its 9 grid collisions, e.g. long3e 1013/9601, long3f
                        # 1011/9700; label version 7).
                        # The oncoming left turns round the same corner (Lane.mirrored) are not crossed: the ego gives
                        # way to them at its entry only. They stand in Lane.yields at s = 0, so in towns from a graph
                        # the check at priority crossings ended as a right turn entered (label version 8: mc21p in
                        # Sapporo rolled past the wait point and the labels said "go" in front of the cars coming).
                        # Priority crossings: nothing once the ego is at the first crossing (past the near lane, a
                        # stop for the far one would leave the car standing across the near one).
                        ahead = [(jn["s_in"] + y[1] - s_front, y) for y in conn.yields if y[0] not in conn.mirrored]
                        if not jn["signalized"] and any(d_y <= LATE_COMMIT for d_y, _ in ahead):
                            ahead = []
                        on = None
                        for d_y, y in ahead:
                            if d_y <= LATE_COMMIT:
                                continue
                            on = tables() if on is None else on
                            tta = tr.min_arrival(conn, w.t, on, moving_only=True, yields=(y,))
                            yield_tta = min(tta, YIELD_TTA_MAX) if math.isnan(yield_tta) else min(yield_tta, tta)
                            if tta < clear_time(d_y, v, ego.LENGTH) + LATE_MARGIN:
                                target, reason = 0.0, "yield"
                break

        # --- crosswalks at signals (TrafficConfig.crosswalks; 道路交通法 38 条): the ego gives way to people on a
        # zebra its route crosses, or setting off from its kerb, who would reach the ego's stretch of it within
        # CW_REACH s (Pedestrians.crosswalk_blocked); it stops with its front bumper CW_MARGIN before the zebra.
        # A turn that waits at its connector's wait point (a right turn at a two-phase signal) holds there instead
        # while the zebra of its exit is taken within CW_REACH s plus the drive on to it, so that it does not stand
        # across the oncoming lanes. Past the zebra's start (committed) the corridor check alone stops for someone
        # in the way. Independent of the ego speed: part of target_nolight.
        if peds.zebra_on and route.crossings:
            s_front = s + hl
            for s0c, _, ci, u0, u1, kc in route.crossings:
                d = s0c - s_front
                if d > 45.0:
                    break
                if d < -0.5:
                    continue
                stop_at = None
                conn = w.town.lanes[route.lanes[kc - 1]] if kc > 0 else None
                if conn is not None and conn.kind == "conn" and conn.yields and conn.wait_s is not None:
                    d_base = route.offsets[kc - 1] - route.s0[kc - 1] - s_front
                    d_old = d_base + conn.wait_s            # as for the give-way rule: EnvConfig.expert_wait_back
                    d_wait = d_base + wait_back(conn.wait_s, env.cfg.expert_wait_back)
                    if d_old >= -0.5 and peds.crosswalk_blocked(ci, u0, u1, w.t, CW_REACH + (d - d_wait) / 3.0):
                        stop_at = max(d_wait, 0.0)
                if stop_at is None and peds.crosswalk_blocked(ci, u0, u1, w.t):
                    stop_at = d - CW_MARGIN
                if stop_at is not None:
                    v_c = stop_profile(stop_at, self.B_COMF)
                    if v_c < target:
                        target, reason = v_c, "crosswalk"

        # --- sidewalk riders crossing a road mouth without a zebra (TrafficConfig.sidewalk_bikes): the ego gives way
        # to a rider who will be on its way before it has cleared it (a left turn across a rider going straight on
        # beside it: 巻き込み; one coming out from behind a corner: 出会い頭); it stops with its front bumper
        # CW_MARGIN before the rider's line. On a zebra the crosswalk rule above holds them (on_zebras).
        if sw is not None and sw.n:
            v_r = self.rider_crossings(route, s, v, pose, hl)
            if v_r < target:
                target, reason = v_r, "bicycle"

        # --- the destination (KeiEnv.reset(stop_at_goal=True), navigation P3): the ego's centre stops at the route's
        # end. Before the 止まれ and light rules, so that their speed-independent targets (ss_go, target_nolight)
        # keep it and the counterfactual labels (keipilot.data.target_for_speed) stop there too
        if getattr(env, "stop_at_goal", False):
            v_g = stop_profile(route.s_end - s, self.B_COMF)
            if v_g < target:
                target, reason = v_g, "goal"

        # --- 止まれ (Town.from_graph: the minor road's approaches to priority crossings, Lane.stop_sign_s). The ego
        # stops with its front bumper STOP_SIGN_MARGIN before the painted line (the line stays in the camera's view),
        # once: after standing there (or up to STOP_SIGN_OVER past the line, if it rolled over it) the line no longer
        # binds, and the 徐行 and give-way rules above take the ego on to its connector's wait point. The memory of
        # the stops made is per route and only the ego itself updates it (not the plan of a displaced camera). The
        # rule depends on the ego speed only through that memory, so it is part of target_nolight.
        # ss_d / ss_go: the pending line and the target without it, recorded for target_for_speed's counterfactuals
        ss_d, ss_go = math.nan, target
        if route.stop_signs:
            if self._ss_route is not route:
                self._ss_route, self._ss_done = route, set()
            s_front = s + hl
            for s_line, lid in route.stop_signs:
                d = s_line - s_front
                if d < -STOP_SIGN_OVER or s_line in self._ss_done:
                    continue
                if d > 45.0:
                    break
                if v < STOP_SIGN_V and d <= STOP_SIGN_MARGIN + STOP_SIGN_ZONE:
                    if real:
                        self._ss_done.add(s_line)
                    continue
                ss_d = d
                v_s = stop_profile(d - STOP_SIGN_MARGIN, self.B_COMF)
                if v_s < target:
                    target, reason = v_s, "stop_sign"
                break

        # --- the box, just past the stop line (label version 7; before the line light_stop does it): a car slower
        # than BOX_V that has rolled over the line stops short of the junction's entry while the exit is full or (box
        # rule) another approach's car is still inside, if it still can. Uses the ego speed, so the counterfactual
        # labels keep it as it is (rare, on-policy frames: a model that set off too early).
        s_front = s + hl
        if v < BOX_V:
            for s_stop, lid in route.stops:
                d = s_stop - s_front
                if d >= 0.0:
                    break
                lane = w.town.lanes[lid]
                if d + lane.length - lane.stop_s - BOX_MARGIN <= v * v / (2 * 6.0) + 0.3:
                    continue            # in the junction, or too close to its entry to stop short of it
                if self.blocked_at(route, s_stop):
                    target, reason = 0.0, "junction_blocked"
                break

        # --- traffic light. The speed-independent inputs of the decision are returned too (lt_*), so recorded
        # frames can be relabelled for other ego speeds (and for later versions of the rule).
        tl = TL_NONE
        arrow = False
        target_nolight = target
        lt = {"lt_over": False, "lt_d": math.nan, "lt_st": TL_NONE, "lt_trem": math.nan, "lt_blocked": False,
              "lt_in": math.nan}
        for s_stop, lid in route.stops:
            d = s_stop - s_front
            if d < -3.0:
                continue            # well past this stop line
            if d > 45.0:
                break
            st = w.town.signal_state_for_lane(lid, w.t)
            if d < 0.0:
                # just past the line (overshoot): never roll into the junction on red
                if st == TL_RED:
                    lt["lt_over"] = True
                    if v < 3.0:
                        target, reason = 0.0, "red_light"
                continue
            tl = st
            lane = w.town.lanes[lid]
            if lane.arrow:                                  # under a lit right arrow (TownConfig.right_arrow): the
                arrow = w.town.junctions[lane.signal[0]].arrow_on(lane.signal[1], w.t)    # light reads green
            t_rem = math.nan
            if st == TL_YELLOW:
                J = w.town.junctions[w.town.lanes[lid].signal[0]]
                t_rem = J.remaining(w.town.lanes[lid].signal[1], w.t)
            blocked = d < 12.0 and self.blocked_at(route, s_stop)
            lane = w.town.lanes[lid]
            d_in = lane.length - lane.stop_s                # the line to the junction's entry
            lt.update(lt_d=d, lt_st=st, lt_trem=t_rem, lt_blocked=blocked, lt_in=d_in)
            stop = light_stop(v, d, st, t_rem, blocked, d_in)
            if stop:
                v_tl = stop_profile(stop[1], self.B_COMF)
                if v_tl < target:
                    target, reason = v_tl, stop[0]
            break
        if target < 0.3:
            target = 0.0
        # lead_owner: what the gap is to (>= 0: NPC vehicle index in world.traffic, <= -2: pedestrian, -1: nothing)
        return {"path": path, "target_speed": float(target), "tl_state": int(tl), "reason": reason,
                "gap": g, "lead_owner": int(lead_o[0]), "target_nolight": float(target_nolight),
                "yield_tta": float(yield_tta), "hidden": hidden, "arrow": arrow,
                "ss_d": float(ss_d), "ss_go": float(ss_go), "ss_creep": ss_creep, **lt}

    def blocked_at(self, route, s_stop):
        """Don't block the box: True if the exit beyond the junction of the route's stop line at `s_stop` has no
        room for the ego, or (box rule) a vehicle from another approach is still inside that junction."""
        w = self.env.world
        k = route.lane_index_at(s_stop)
        if k + 2 >= len(route.lanes):
            return False
        occ = w.traffic.occupancy()
        if w.traffic.exit_blocked(route.lanes[k + 1], route.lanes[k + 2], w.ego.LENGTH + 3.0, occ):
            return True
        return bool(w.traffic.cfg.box_rule and w.traffic.box_busy(route.lanes[k + 1], w.traffic.box_occupants(occ)))

    def act(self, plan=None):
        env = self.env
        plan = plan or self.plan()
        return env.follower(plan["path"], plan["target_speed"], env.world.ego.v, env.cfg.dt * env.cfg.action_repeat)
