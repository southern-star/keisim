"""Procedural town generator.

A town is a jittered grid of junctions connected by (optionally curved) two-lane
roads. Every junction with three or more arms is signalised with a conflict-free
split-phase controller (one approach green at a time). Lanes form a directed
graph (road lanes -> junction connector lanes -> road lanes) which is used for
routing, traffic and the privileged expert. With TownConfig.road_types="mixed"
the roads differ in cross-section (main roads, streets, residential roads
without sidewalks, alleys; see RoadSpec and config.ROAD_KINDS).
"""
from __future__ import annotations

import math
from collections import deque

import cv2
import numpy as np

from .config import ROAD_KINDS, TL_GREEN, TL_RED, TL_YELLOW, TownConfig
from .geometry import (Polyline, arc_bezier, box_corners, cubic_bezier, curvature_of,
                       headings_of, normals_of, offset_polyline, resample, unit, wrap)
from .glyphs import TOMARE

LANE_DS = 0.5
TURN_RADIUS_MIN = 6.5     # m, the lane-centre arc of a right-angle turn in a Town.from_graph junction (graph_min_radius)
TURN_RADIUS_DRIVABLE = 4.5   # m, the tightest arc any junction connector may ask of the car (EgoVehicle: 3.95 m)
NARROW_LANE = 3.0        # m: lanes narrower than this keep trucks out, and their bends are taken one at a time
NARROW_PASS = 2.9        # m: two turns in an unsignalised bend whose centre lines come closer than this give way
MIRROR_PASS = 3.6        # m: a right turn whose centre line runs this close to the oncoming left turn's gives way to it
STOP_SIGN_SETBACK = 2.0  # m: the 止まれ stop line of a minor road's approach to a priority crossing, before its lane's end
TOMARE_GAP, TOMARE_LEN = 0.8, 2.6   # m: the painted 止まれ ends this far before the stop line and is this long
TOMARE_CHAR_W, TOMARE_SPACE = 0.72, 0.12   # m: width of each of its three characters across the lane, and between them
# crosswalks at signals (Town._make_markings paints the zebra 0.8-4.2 m from the road's end at the junction circle):
# its middle line, and half its length along the road (Town.ped_crossings)
ZEBRA_MID, ZEBRA_HALF = 2.5, 1.7
ZEBRA_KERB = 0.3         # m: people wait at least this far beyond the road edge (Town.ped_crossings' kerb points)
PED_RED, PED_GREEN, PED_FLASH = 0, 1, 2      # Junction.ped_signal
# zebras without signals along a road (Town.from_graph zebras): the stop line this far before the stripes, the two
# ◇ (横断歩道または自転車横断帯あり) this far before them, and the ◇'s length, width and line width
ZEBRA_STOP_BACK = 2.0
ZEBRA_DIAMONDS = (30.0, 50.0)
ZEBRA_DIAMOND = (5.0, 1.5, 0.2)
# right-turn lanes (Town._make_pockets): full width over POCKET_LEN m before the junction, after a POCKET_TAPER m taper
# out of the inner lane; at least POCKET_MIN m, the two of a road POCKET_GAP m apart. Cars change into one from the
# inner lane from 3 m into the taper to POCKET_SOLID m before the stop line.
POCKET_LEN, POCKET_TAPER, POCKET_MIN, POCKET_GAP, POCKET_SOLID = 40.0, 15.0, 25.0, 10.0, 8.0
# at-grade left-turn ramps (Town._make_ramps), A-local / C-local metres: the ramp leaves the approach lane A
# RAMP_SETBACK before its end (the stop line is 5 m before it) after RAMP_DEC of deceleration lane beside it (reached
# by a RAMP_TAPER_IN taper), goes round the corner and runs RAMP_ACC beside the lane C it turns into (from
# RAMP_SETBACK after C's start), then tapers into C over RAMP_TAPER_OUT
RAMP_SETBACK, RAMP_DEC, RAMP_TAPER_IN, RAMP_ACC, RAMP_TAPER_OUT = 18.0, 45.0, 15.0, 45.0, 20.0
NARROW_CLEAR = 1.9       # m: ... and the outer one waits with its front corners and sides this far from the inner
                         # one's centre line (its half width + the swing of its body in the turn + a margin)


class Lane:
    def __init__(self, lid, pts, kind, speed_limit, width=3.5):
        pts = resample(pts, LANE_DS)
        self.id = lid
        self.pts = pts
        self.poly = Polyline(pts)
        self.length = self.poly.length
        self.s = self.poly.s
        self.heading = headings_of(pts)
        k = curvature_of(pts)
        if len(k) > 7:
            k = np.convolve(np.pad(k, 3, mode="edge"), np.ones(7) / 7.0, mode="valid")
        self.curv = k
        self.kind = kind                  # 'road', 'conn', 'ramp' (Town._make_ramps) or 'pocket' (_make_pockets)
        self.road = -1
        self.junction = -1                # connectors: junction id
        self.start_junction = -1
        self.end_junction = -1
        self.turn = "straight"
        self.succ: list[int] = []
        self.pred: list[int] = []
        self.speed_limit = speed_limit
        self.width = width                # lane width (connectors: the wider of the two roads' lanes)
        self.lane_index = 0               # road lanes: 0 = kerb lane, nlanes - 1 = the lane next to the centre line
        self.nlanes = 1                   # road lanes: lanes of this direction of the road
        self.siblings: list[int] = []     # road lanes: the other lanes of this direction (lane changes, route.py)
        # lanes a car may change into from this one: id -> (lo, hi, lo there, scale): this lane's [lo, hi] runs beside
        # the other one from `lo there` on (scale: its metres per metre here; None: siblings, the whole lane, scaled
        # to the other's length). Siblings, and the ramps' deceleration / acceleration lanes (Town._make_ramps).
        self.links: dict = {}
        self.stop_s = None                # arc length of the stop line
        self.stop_sign_s = None           # arc length of a 止まれ stop line (minor road before a priority crossing)
        self.signal = None                # (junction id, phase index)
        self.arrow = False                # a right-turn lane under a right arrow (TownConfig.right_arrow)
        self.mirrored = frozenset()       # connectors: the ones in `yields` that it passes without crossing (the
        #                                   oncoming left turns round the same corner: Town.mirrored_turn_yield)
        self.only_inside = frozenset()    # connectors: the ones in `yields` whose cars count only once they are past
        #                                   their entry, not on their approach (TownConfig.side_left_waits)
        self.entry_yields = []            # connectors: as `yields`, but waited for at this one's entry, not at wait_s

    def __repr__(self):
        return f"Lane({self.id},{self.kind},L={self.length:.1f},turn={self.turn})"


class RoadSpec:
    """Cross-section of a road. kind: street | main | residential | alley. shoulder: from the lane's outer edge to
    the edge of the road surface (the 路側帯 where people walk on roads without a sidewalk); sidewalk: width of the
    raised sidewalk on each side (0: none). center / edge: paint (see config.ROAD_KINDS). oneway: driven from the
    road's junction a to b only (Town.from_graph towns), its lanes (as a rule a single one) in the middle of the road,
    no centre line paint.
    lanes: lanes per direction (2 = 片側2車線), side by side from the centre line outwards, with
    dashed white lane lines between them. guardrail: ガードレール along the road's edges (Town.from_graph roads:
    "both", "left" / "right" of the direction a -> b, or None), GUARDRAIL_OFFSET outside the road surface;
    guardrail_beam: its beam's (bottom, top) above the ground in m (None: keisim/render/meshes.py GUARDRAIL_BEAM).
    guardrail_spans (Town.from_graph roads): guardrails over stretches of the road only, instead of `guardrail`:
    [{side: "left" / "right", s0, s1 (m along the polyline given to from_graph, from junction a), beam (or None)}]."""

    def __init__(self, kind, lane_width, shoulder, sidewalk, speed_limit, center="dashed", edge="classic",
                 oneway=False, lanes=1, guardrail=None, guardrail_beam=None, guardrail_spans=None, median=0.0):
        self.kind = kind
        self.lane_width, self.shoulder, self.sidewalk = lane_width, shoulder, sidewalk
        self.speed_limit = speed_limit
        self.center, self.edge = (center, edge) if not oneway else ("none", edge)
        self.oneway = bool(oneway)
        self.lanes = int(lanes)
        if guardrail not in (None, "both", "left", "right"):
            raise ValueError(f"guardrail: {guardrail!r}")
        self.guardrail = guardrail
        if guardrail_beam is not None and not 0.0 <= guardrail_beam[0] < guardrail_beam[1] <= 2.0:
            raise ValueError(f"guardrail_beam: {guardrail_beam!r}")
        self.guardrail_beam = None if guardrail_beam is None else (float(guardrail_beam[0]), float(guardrail_beam[1]))
        if guardrail_spans and guardrail is not None:
            raise ValueError("guardrail and guardrail_spans together")
        for sp in guardrail_spans or ():
            if sp["side"] not in ("left", "right") or not sp["s0"] < sp["s1"]:
                raise ValueError(f"guardrail span: {sp!r}")
        self.guardrail_spans = [dict(sp) for sp in guardrail_spans or ()]
        # median: a centre strip (m) between the two directions (TownConfig.main_median): 導流帯, and the right-turn
        # lanes before the junctions (Town._make_pockets)
        self.median = 0.0 if self.oneway else float(median)
        # the lanes' outer edge, from the centre line
        self.lane_outer = lane_width * self.lanes / 2.0 if oneway else self.median / 2.0 + lane_width * self.lanes
        self.half_width = self.lane_outer + shoulder  # road surface, centre line to edge
        self.walk_outer = self.half_width + sidewalk  # outer edge of the sidewalk (= half_width without one)

    @property
    def guard_sides(self):
        """The sides ("left" / "right" of a -> b) with a guardrail anywhere along the road."""
        if self.guardrail == "both":
            return {"left", "right"}
        return {self.guardrail} if self.guardrail else {sp["side"] for sp in self.guardrail_spans}

    def lane_offsets(self):
        """Lateral offsets (+ = the driving side: left with left-hand traffic) of one direction's lane centres from
        the road's centre line, kerb lane first."""
        if self.oneway:
            return [((self.lanes - 1) / 2.0 - k) * self.lane_width for k in range(self.lanes)]
        return [self.median / 2.0 + (self.lanes - k - 0.5) * self.lane_width for k in range(self.lanes)]

    @classmethod
    def street(cls, cfg, oneway=False):
        """TownConfig's own road: every road of a uniform town, the streets of a mixed one."""
        return cls("street", cfg.lane_width, cfg.shoulder, cfg.sidewalk_width, cfg.speed_limit, oneway=oneway)

    @classmethod
    def of_kind(cls, kind, cfg, oneway=False):
        if kind == "street":
            return cls.street(cfg, oneway)
        lanes = cfg.main_lanes if kind == "main" and not oneway else 1
        median = getattr(cfg, "main_median", 0.0) if kind == "main" else 0.0
        return cls(kind, **ROAD_KINDS[kind], oneway=oneway, lanes=lanes, median=median)

    def walkway(self):
        """Where pedestrians walk along this road: (offset from the centre line, lateral spread factor, on the road
        surface) or None. On the sidewalk's middle; on roads without one in the 路側帯 (if it is >= 0.75 m wide)."""
        if self.sidewalk > 0:
            return self.half_width + self.sidewalk / 2, 1.0, False
        if self.shoulder >= 0.75:
            return self.half_width - 0.4, 0.25, True
        return None


class Road:
    def __init__(self, rid, a, b, center, spec: RoadSpec):
        self.id = rid
        self.a, self.b = a, b
        self.center = resample(center, LANE_DS)
        self.poly = Polyline(self.center)
        self.length = self.poly.length
        self.spec = spec
        self.kind = spec.kind
        self.half_width = spec.half_width
        self.walk_outer = spec.walk_outer
        self.lanes_ab: list[int] = []     # lane ids driven from a to b, kerb lane first
        self.lanes_ba: list[int] = []     # ... from b to a (none on one-way roads)
        self.pockets: list[int] = []      # right-turn lanes (Town._make_pockets)
        self.pocket_span: dict = {}       # end "a" / "b" -> (full length, taper) of the right-turn lane there

    @property
    def lane_ab(self):
        """The kerb lane from a to b (-1: none)."""
        return self.lanes_ab[0] if self.lanes_ab else -1

    @property
    def lane_ba(self):
        """The kerb lane from b to a (-1: none, one-way roads)."""
        return self.lanes_ba[0] if self.lanes_ba else -1


YIELD_CLEAR = 2.4        # clearance of a waiting car's front circle from the paths it yields to
GUARDRAIL_OFFSET = 0.3   # m: a guardrail's beam stands this far outside the road surface (RoadSpec.guardrail)
GUARDRAIL_DS = 2.0       # m: its collision boxes / beam panels


TURN_ORDERED_MAX = 1.0    # rad: TownConfig.turn_rule "ordered" makes an exit "straight" only under this turn


def turn_labels(dhs, rule="heading"):
    """The turn ("left" / "straight" / "right") of each exit of one junction approach from its change of heading
    `dhs` (rad, left positive). rule "heading": by the heading alone (+-0.5 rad). "ordered" (TownConfig.turn_rule):
    where that gives two exits the same side and no exit is straight, the one of them closest to straight ahead
    becomes "straight" if it turns by less than TURN_ORDERED_MAX; the other exits keep their side."""
    out = ["left" if dh > 0.5 else ("right" if dh < -0.5 else "straight") for dh in dhs]
    if rule == "ordered" and "straight" not in out:
        dup = [i for i, t in enumerate(out) if out.count(t) > 1]
        if dup:
            i = min(dup, key=lambda j: abs(dhs[j]))
            if abs(dhs[i]) < TURN_ORDERED_MAX:
                out[i] = "straight"
    elif rule not in ("heading", "ordered"):
        raise ValueError(f"turn_rule {rule!r}")
    return out


def _two_phase_groups(angles):
    """Signal group of each arm (angles sorted counter-clockwise): opposite arms share a green.
    4 arms: 0+2 and 1+3. 3 arms: the most nearly opposite pair (the main road), then the stem."""
    n = len(angles)
    if n == 4:
        return [0, 1, 0, 1]
    if n == 3:
        best, pair = -1.0, (0, 1)
        for a in range(3):
            for b in range(a + 1, 3):
                d = abs(math.atan2(math.sin(angles[a] - angles[b]), math.cos(angles[a] - angles[b])))
                if d > best:
                    best, pair = d, (a, b)
        return [0 if k in pair else 1 for k in range(3)]
    return list(range(n)) if n <= 2 else [k % 2 for k in range(n)]


class Junction:
    def __init__(self, jid, pos):
        self.id = jid
        self.pos = np.asarray(pos, float)
        self.arms: list[dict] = []
        self.radius = 0.0
        self.signalized = False
        self.incoming: list[int] = []
        self.outgoing: list[int] = []
        self.connectors: list[int] = []
        self.road_poly = None
        self.walk_poly = None
        self.phases = 0
        self.green = 8.0
        self.yellow = 2.5
        self.allred = 1.5
        self.offset = 0.0
        self.groups = None              # signal phase of each arm (signalised junctions)
        self.own_phases = None          # road id -> its phase, where Town.from_graph is told (junctions=)
        self.scramble = False           # TownConfig.scramble: a third phase for the people only (all cars red)
        self.arrow = 0.0                # TownConfig.right_arrow: s of the right arrow after each phase's yellow

    @property
    def per(self):
        """Seconds of each phase: green, yellow, the right arrow (TownConfig.right_arrow; 0 without), all-red."""
        return self.green + self.yellow + self.arrow + self.allred

    @property
    def cycle(self):
        return self.phases * self.per

    def signal_state(self, phase, t, arrow=False):
        """The light of `phase` at time t. arrow: for a right-turn lane under a right arrow (Lane.arrow), whose
        arrow after the yellow counts as green."""
        if not self.signalized:
            return TL_GREEN
        per = self.per
        tau = (t + self.offset) % (per * self.phases)
        k = int(tau // per)
        if k != phase:
            return TL_RED
        r = tau - k * per
        if r < self.green:
            return TL_GREEN
        if r < self.green + self.yellow:
            return TL_YELLOW
        if arrow and r < self.green + self.yellow + self.arrow:
            return TL_GREEN
        return TL_RED

    def arrow_on(self, phase, t):
        """The right arrow of `phase` is lit now (TownConfig.right_arrow)."""
        if not self.arrow:
            return False
        per = self.per
        tau = (t + self.offset) % (per * self.phases)
        r = tau - phase * per
        return self.green + self.yellow <= r < self.green + self.yellow + self.arrow

    def ped_signal(self, phase, t, flash):
        """Pedestrian light of a zebra that is green with the cars of `phase`: (state, s left), state PED_RED,
        PED_GREEN (the first green - flash s of the phase) or PED_FLASH (its last `flash` s); s left: until the
        phase's yellow and all-red are over (the cars crossing the zebra's road get their green then)."""
        per = self.per
        tau = (t + self.offset) % (per * self.phases)
        r = tau - phase * per
        if not 0.0 <= r < per:
            return PED_RED, 0.0
        left = per - r
        if r < self.green - flash:
            return PED_GREEN, left
        if r < self.green:
            return PED_FLASH, left
        return PED_RED, left

    def remaining(self, phase, t):
        """Seconds until the state of `phase` changes."""
        per = self.per
        T = per * self.phases
        tau = (t + self.offset) % T
        start = phase * per
        r = (tau - start) % T          # time since this phase's green started
        if r < self.green:
            return self.green - r
        if r < self.green + self.yellow:
            return self.green + self.yellow - r
        return T - r


class Raster:
    """World <-> pixel helper for axis aligned top-down rasters."""

    def __init__(self, bbox, res):
        self.x0, self.y0, self.x1, self.y1 = bbox
        self.res = res
        self.W = int(math.ceil((self.x1 - self.x0) / res))
        self.H = int(math.ceil((self.y1 - self.y0) / res))

    def to_px(self, pts):
        pts = np.asarray(pts, float)
        return np.stack([(pts[..., 0] - self.x0) / self.res, (self.y1 - pts[..., 1]) / self.res], -1)

    def fill(self, img, poly, value):
        px = np.round(self.to_px(poly) * 8.0).astype(np.int32)
        cv2.fillPoly(img, [px.reshape(-1, 1, 2)], value, lineType=cv2.LINE_8, shift=3)

    def sample(self, img, pts, default=0):
        px = self.to_px(pts)
        c = np.floor(px[..., 0]).astype(int)
        r = np.floor(px[..., 1]).astype(int)
        ok = (c >= 0) & (c < self.W) & (r >= 0) & (r < self.H)
        out = np.full(c.shape, default, dtype=img.dtype)
        out[ok] = img[r[ok], c[ok]]
        return out


def _connected(nodes, edges):
    adj = {n: [] for n in nodes}
    for a, b in edges:
        adj[a].append(b)
        adj[b].append(a)
    start = next(iter(nodes))
    seen = {start}
    q = deque([start])
    while q:
        u = q.popleft()
        for v in adj[u]:
            if v not in seen:
                seen.add(v)
                q.append(v)
    return len(seen) == len(nodes)


def _hull(points):
    pts = np.asarray(points, np.float64)
    h = cv2.convexHull(pts.astype(np.float32)).reshape(-1, 2)
    return h.astype(np.float64)


def _ray_poly_exit(p, d, poly):
    """Largest t>=0 such that p + t d lies on the boundary of convex poly."""
    best = 0.0
    n = len(poly)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        e = b - a
        den = d[0] * (-e[1]) - d[1] * (-e[0])
        if abs(den) < 1e-9:
            continue
        rhs = a - p
        t = (rhs[0] * (-e[1]) - rhs[1] * (-e[0])) / den
        u = (d[0] * rhs[1] - d[1] * rhs[0]) / den
        if t >= 0 and 0 <= u <= 1:
            best = max(best, t)
    return best


class Town:
    """A procedurally generated town. Deterministic given (seed, cfg).

    Town.from_graph builds a town from an explicit road graph instead (keisim/realworld.py: OpenStreetMap). Both
    share _build_from_graph, which derives everything from the junctions (position, arms, radius, signalised) and
    the roads (centre lines, cross-sections): lanes, connectors, signals, markings, rasters, buildings, trees."""

    def __init__(self, seed: int, cfg: TownConfig | None = None):
        self._init(seed, cfg)
        self._build()

    @classmethod
    def from_graph(cls, seed, cfg, positions, roads, signalized=(), buildings=None, name=None, zebras=(),
                   junctions=None):
        """A town from a road graph. positions: junction centres [(x, y), ...]; roads: (a, b, centre polyline,
        RoadSpec) with the polyline running from junction a's centre to junction b's (both ends are cut back by the
        junction radius here); signalized: ids of the junctions with traffic lights (only those with 3+ arms count;
        the other 3+-arm junctions are priority crossings, see _make_yields); buildings: boxes {x, y, yaw, l, w, h}
        instead of the procedural ones (those over a road or sidewalk are dropped). The random stream (seed) only
        draws the signal timings, the trees and the building colours.
        zebras: (road index, arc length along its polyline) of zebras without signals along a road (信号のない横断
        歩道): stripes, a stop line and two ◇ before them on every lane, and one of Town.ped_crossings (unsignalized:
        True, junction -1) that people cross on whenever no car is too close to stop (TrafficConfig.crosswalks,
        Pedestrians._update_held); the cars give way as at the zebras at signals. None: the town as before.
        junctions: junction id -> {"radius": m instead of the one that follows from its widest arm and its tightest
        angle, "phases": {road id: signal phase}}, both optional: a crossing of five streets needs a phase of its own
        for the one that has no street opposite (keisim/training_town.py)."""
        self = cls.__new__(cls)
        self._init(seed, cfg)
        if name is not None:
            self.name = str(name)
        signalized = set(signalized)
        for jid, pos in enumerate(positions):
            self.junctions.append(Junction(jid, pos))
        probe = 6.0                                   # m along the centre line that sets an arm's direction
        for rid, (a, b, pts, spec) in enumerate(roads):
            pl = Polyline(pts)
            if pl.length < 2 * probe:
                raise ValueError(f"road {rid} ({a}-{b}) is only {pl.length:.1f} m long")
            for jid, end, s_probe in ((a, "a", probe), (b, "b", pl.length - probe)):
                q = pl.interp(s_probe) - self.junctions[jid].pos
                self.junctions[jid].arms.append({"spec": rid, "end": end, "angle": float(math.atan2(q[1], q[0]))})
        for J in self.junctions:
            if not J.arms:
                raise ValueError(f"junction {J.id} has no roads")
            specs = [roads[arm["spec"]][3] for arm in J.arms]
            wo = max(rs.walk_outer for rs in specs)
            if len(J.arms) < 3:
                wo = max(wo, self.cfg.walk_outer)
            self._size_junction(J, wo, specs)
            own = (junctions or {}).get(J.id, {})
            J.radius, J.own_phases = float(own.get("radius", J.radius)), own.get("phases")
            J.signalized = J.id in signalized and len(J.arms) >= 3
        for rid, (a, b, pts, spec) in enumerate(roads):
            Ja, Jb = self.junctions[a], self.junctions[b]
            pl = Polyline(pts)
            s0 = self._circle_exit(pl, Ja.pos, Ja.radius, forward=True)
            s1 = self._circle_exit(pl, Jb.pos, Jb.radius, forward=False)
            if s0 is None or s1 is None or s1 - s0 < 4.0:
                raise ValueError(f"road {rid} ({a}-{b}, {pl.length:.1f} m) does not reach past both junction radii "
                                 f"({Ja.radius:.1f} m, {Jb.radius:.1f} m)")
            s = np.concatenate([[s0], pl.s[(pl.s > s0) & (pl.s < s1)], [s1]])
            center = pl.interp(s)
            self.roads.append(Road(rid, a, b, center, spec))
            self.roads[-1].s_trim = float(s0)       # where the road starts along `pts` (RoadSpec.guardrail_spans)
            for J, p in ((Ja, center[0]), (Jb, center[-1])):     # arms point at the trimmed ends (radial)
                arm = next(x for x in J.arms if x["spec"] == rid and x["end"] == ("a" if J is Ja else "b"))
                arm["angle"] = float(math.atan2(p[1] - J.pos[1], p[0] - J.pos[0]))
        for J in self.junctions:
            J.arms.sort(key=lambda x: x["angle"])
        self.mirrored_turn_yield = True
        self.stop_signs = True
        self.yield_lookback = True
        for rid, zs in zebras:
            road = self.roads[rid]
            zs = float(zs) - road.s_trim
            room = ZEBRA_HALF + ZEBRA_STOP_BACK + 1.0
            if not room < zs < road.length - room:
                raise ValueError(f"zebra on road {rid}: {zs:.1f} m along it is within {room:.1f} m of its ends "
                                 f"({road.length:.1f} m)")
            self.zebras.append((int(rid), zs))
        self._build_from_graph(buildings)
        return self

    @staticmethod
    def _circle_exit(pl, c, r, forward=True):
        """Arc length where polyline `pl` leaves the circle (c, r) for good when walked from its start (forward) or
        from its end (backward); None if it never does."""
        d = np.hypot(*(pl.pts - np.asarray(c)).T)
        inside = d <= r
        idx = range(len(d) - 1) if forward else range(len(d) - 1, 0, -1)
        for i in idx:
            j = i + 1 if forward else i - 1
            if inside[i] and not inside[j]:
                t = (r - d[i]) / max(d[j] - d[i], 1e-9)
                return float(pl.s[i] + (pl.s[j] - pl.s[i]) * t)
        return None if inside[0 if forward else -1] else float(pl.s[0 if forward else -1])

    def _init(self, seed, cfg):
        self.seed = int(seed)
        self.name = str(self.seed)
        self.cfg = cfg or TownConfig()
        self.rng = np.random.default_rng(self.seed)
        self.lanes: list[Lane] = []
        self.roads: list[Road] = []
        self.junctions: list[Junction] = []
        self.buildings: list[dict] = []
        self.trees: list[dict] = []
        self.signal_heads: list[dict] = []
        self.markings: list[np.ndarray] = []      # white paint polygons
        self.markings_yellow: list[np.ndarray] = []   # yellow paint (centre lines of main roads)
        self.crosswalks: list[np.ndarray] = []
        self.mirrored_turn_yield = False     # Town.from_graph: right turns give way to the oncoming left turn
        self.stop_signs = False              # Town.from_graph: 止まれ on the minor roads' approaches to priority crossings
        self.yield_lookback = False          # Town.from_graph: Traffic.min_arrival looks into the junction before
        self.stop_sign_posts: list[dict] = []   # 止まれ signs: {lane, pole (x, y), yaw (facing the driver), z}
        self._building_edges = None          # building_edges(), built on first use
        self.max_vehicle_dims = None         # (length, width) cap of the NPC cars (keisim.realworld: narrow roads)
        self.ramps: list[dict] = []          # at-grade left-turn ramps (_make_ramps)
        self.guardrails: list[dict] = []     # ガードレール (RoadSpec.guardrail): {road, side (+1 left of a -> b), pts}
        self.ped_crossings: list[dict] = []  # the zebras at signals people can cross on (_make_ped_crossings)
        self.lane_crossings: dict = {}       # lane id -> [(crossing index, s0, s1, u0, u1)]: its stretch over a zebra
        self.zebras: list[tuple] = []        # zebras without signals along a road (Town.from_graph): (road, s on it)

    # ------------------------------------------------------------------ build
    def _build(self):
        cfg, rng = self.cfg, self.rng
        nx = int(rng.integers(cfg.grid_min, cfg.grid_max + 1))
        ny = int(rng.integers(cfg.grid_min, cfg.grid_max + 1))
        sp = float(rng.uniform(cfg.spacing_min, cfg.spacing_max))
        self.spacing = sp
        if cfg.block_mode == "varied":     # every grid column and row gets its own block length
            gx = np.concatenate([[0.0], np.cumsum(rng.uniform(cfg.spacing_min, cfg.spacing_max, nx - 1))])
            gy = np.concatenate([[0.0], np.cumsum(rng.uniform(cfg.spacing_min, cfg.spacing_max, ny - 1))])
            jit = cfg.jitter * cfg.spacing_min
        nodes = {}
        for i in range(nx):
            for j in range(ny):
                if cfg.block_mode == "varied":
                    nodes[(i, j)] = np.array([gx[i], gy[j]]) + rng.uniform(-1, 1, 2) * jit
                else:
                    nodes[(i, j)] = np.array([i * sp, j * sp]) + rng.uniform(-1, 1, 2) * cfg.jitter * sp
        edges = []
        for i in range(nx):
            for j in range(ny):
                if i + 1 < nx:
                    edges.append(((i, j), (i + 1, j)))
                if j + 1 < ny:
                    edges.append(((i, j), (i, j + 1)))
        # randomly drop edges but keep the graph connected and every degree >= 2
        order = rng.permutation(len(edges))
        kept = list(edges)
        for k in order:
            e = edges[k]
            if rng.random() >= cfg.edge_drop:
                continue
            trial = [x for x in kept if x != e]
            deg = {n: 0 for n in nodes}
            for a, b in trial:
                deg[a] += 1
                deg[b] += 1
            if min(deg.values()) < 2 or not _connected(nodes, trial):
                continue
            kept = trial
        keys = sorted(nodes.keys())
        index = {k: n for n, k in enumerate(keys)}
        for k in keys:
            self.junctions.append(Junction(index[k], nodes[k]))

        # ---- road end directions (with optional curvature)
        road_specs = self._road_specs(kept, nx, ny)
        specs = []
        for (ka, kb), rs in zip(kept, road_specs):
            a, b = index[ka], index[kb]
            pa, pb = self.junctions[a].pos, self.junctions[b].pos
            th = math.atan2(pb[1] - pa[1], pb[0] - pa[0])
            phi_a = phi_b = 0.0
            if rng.random() < cfg.curve_prob:
                phi = math.radians(rng.uniform(8.0, cfg.curve_max_deg)) * rng.choice([-1, 1])
                if rng.random() < 0.55:
                    phi_a, phi_b = phi, -phi      # arc
                else:
                    phi_a, phi_b = phi, phi       # S-curve
                if rs.kind == "main":
                    phi_a = phi_b = 0.0           # main roads run straight (the draws stay, for the same layout)
            specs.append((a, b, th, phi_a, phi_b))
            self.junctions[a].arms.append({"spec": len(specs) - 1, "end": "a", "angle": wrap(th + phi_a)})
            self.junctions[b].arms.append({"spec": len(specs) - 1, "end": "b", "angle": wrap(th + phi_b + math.pi)})

        # ---- junction radius from the tightest angle between neighbouring arms (and the widest arm)
        for J in self.junctions:
            wo = max(road_specs[a["spec"]].walk_outer for a in J.arms)
            if cfg.road_types != "uniform" and len(J.arms) < 3:
                wo = max(wo, cfg.walk_outer)      # bends of narrow roads as wide as a street's: room to swing out
            self._size_junction(J, wo)
            J.signalized = len(J.arms) >= 3

        # ---- road centre lines
        for sid, (a, b, th, phi_a, phi_b) in enumerate(specs):
            Ja, Jb = self.junctions[a], self.junctions[b]
            p0 = Ja.pos + Ja.radius * unit(th + phi_a)
            p3 = Jb.pos + Jb.radius * unit(th + phi_b + math.pi)
            d = np.linalg.norm(p3 - p0) / 3.0
            pts = cubic_bezier(p0, p0 + d * unit(th + phi_a), p3 - d * unit(th + phi_b), p3, 200)
            road = Road(sid, a, b, pts, road_specs[sid])
            self.roads.append(road)
        self._build_from_graph()

    @staticmethod
    def _size_junction(J, wo, specs=None):
        """Sort the arms counter-clockwise and set the junction radius from the tightest angle between neighbouring
        arms and the widest arm's walk_outer `wo` (3+ arms: at least 9.5 m, or graph_min_radius of the arms'
        cross-sections `specs` when those are given, i.e. in Town.from_graph; bends: at least 3 m; dead ends: 3 m)."""
        J.arms.sort(key=lambda a: a["angle"])
        angs = np.array([a["angle"] for a in J.arms])
        gaps = np.diff(np.concatenate([angs, [angs[0] + 2 * math.pi]]))
        gmin = float(gaps.min())
        if len(J.arms) >= 3:
            floor = 9.5 if specs is None else Town.graph_min_radius(specs, gmin)
            J.radius = max(floor, wo / math.tan(gmin / 2.0) + 1.5)
        elif len(J.arms) == 1:                     # a dead end (Town.from_graph, e.g. keisim/curve_course.py)
            J.radius = 3.0
        else:
            J.radius = max(3.0, wo / math.tan(min(gmin, 2 * math.pi - gmin) / 2.0) + 1.0)

    @staticmethod
    def _lane_map(n_arms, k, n_in, turn, outs):
        """Lanes a car in lane k (0 = kerb) of an approach with n_in lanes may enter on the road leaving through
        `outs` (kerb lane first), for a movement `turn` at a junction with n_arms arms. Cars keep their lane: with
        left-hand traffic a left turn goes from the kerb lane into the kerb lane, a right turn from the lane next to
        the centre line into the lane next to the centre line, straight on lane k into lane k (only where it exists);
        bends (2 arms) keep the lane like straight on. Single lanes connect to the single lane, as before."""
        n_out = len(outs)
        if n_in == 1 and n_out == 1:
            return [outs[0]]
        if n_arms >= 3 and turn == "left":
            return [outs[0]] if k == 0 else []
        if n_arms >= 3 and turn == "right":
            return [outs[-1]] if k == n_in - 1 else []
        return [outs[k]] if k < n_out else []

    @staticmethod
    def graph_min_radius(specs, gmin=math.pi / 2):
        """Floor of a 3+-arm junction's radius in Town.from_graph towns, from the cross-sections of its arms and the
        tightest angle `gmin` between neighbouring arms: the procedural 9.5 m fits 7-8 m streets with sidewalks but
        makes the crossings of 6 m residential roads (about 8 m across in reality) look like blobs. The circle must
        clear the widest arm's sidewalk corners at a right angle (walk_outer + 1.5 m, the formula of _size_junction
        at 90 deg); give the right-angle turn between lane centres (radius - lane_width / 2) the arc TURN_RADIUS_MIN,
        which the pure pursuit controller sets: leaving a left turn it drifts outwards and still points outwards,
        so the car's body reaches 1.74 m right of its lane centre on the procedural 8 m arcs, 1.87 m on 6.5 m
        arcs, 1.92 m on 5.5 m arcs and 1.98 m on 4.5 m arcs (scripts in the hand-over note); against a 2 m wide
        van entering its own turn from the road being entered, 3 m lane spacing leaves 0.13 m at 6.5 m and nothing
        at 4.5 m (two expert collisions per 40 routes in the Sapporo town); and keep the sharpest turn, an arc of
        radius * tan(gmin / 2) - lane_width / 2 (both lanes sit on the inside of the wedge), drivable at
        TURN_RADIUS_DRIVABLE (the car's minimum is 2.7 m / tan 0.6 = 3.95 m). Right-angle crossings: 8.0 m for
        residential roads, 8.25 m for streets, 9.25 m for main roads; a 70 deg skew raises the residential floor
        to 8.6 m, 45 deg to 14.5 m."""
        wo = max(rs.walk_outer for rs in specs)
        lane = max(rs.lane_width for rs in specs)
        return max(wo + 1.5, lane / 2.0 + TURN_RADIUS_MIN,
                   (TURN_RADIUS_DRIVABLE + lane / 2.0) / math.tan(min(gmin, math.pi / 2) / 2.0))

    def _build_from_graph(self, buildings=None):
        """Everything derived from self.junctions (pos, arms [spec = road id, end, angle; sorted], radius,
        signalized) and self.roads (centre lines between the junction circles, specs): see the class docstring."""
        cfg, rng = self.cfg, self.rng
        # ---- lanes on roads
        side = 1.0 if cfg.left_hand_traffic else -1.0
        for road in self.roads:
            rs = road.spec
            # one-way roads: rs.lanes in the middle of the road; two-way roads: rs.lanes per direction; kerb lane first
            for k, off in enumerate(rs.lane_offsets()):
                ab = Lane(len(self.lanes), offset_polyline(road.center, side * off), "road", rs.speed_limit,
                          rs.lane_width)
                ab.road, ab.start_junction, ab.end_junction = road.id, road.a, road.b
                ab.lane_index, ab.nlanes = k, len(rs.lane_offsets())
                self.lanes.append(ab)
                road.lanes_ab.append(ab.id)
            if rs.oneway:
                continue
            for k, off in enumerate(rs.lane_offsets()):
                ba = Lane(len(self.lanes), offset_polyline(road.center, -side * off)[::-1].copy(), "road",
                          rs.speed_limit, rs.lane_width)
                ba.road, ba.start_junction, ba.end_junction = road.id, road.b, road.a
                ba.lane_index, ba.nlanes = k, rs.lanes
                self.lanes.append(ba)
                road.lanes_ba.append(ba.id)

        for road in self.roads:
            for group in (road.lanes_ab, road.lanes_ba):
                for lid in group:
                    self.lanes[lid].siblings = [o for o in group if o != lid]
                    self.lanes[lid].links = {o: (0.0, self.lanes[lid].length, 0.0, None) for o in group if o != lid}

        # arms: which lanes come in / go out, kerb lane first (ins / outs); in / out: the kerb lane (-1: none, the
        # far end of a one-way road)
        for J in self.junctions:
            for arm in J.arms:
                road = self.roads[arm["spec"]]
                arm["road"] = road.id
                if arm["end"] == "a":
                    arm["ins"], arm["outs"] = list(road.lanes_ba), list(road.lanes_ab)
                    arm["pt"], arm["dir"] = road.center[0], unit(arm["angle"])
                else:
                    arm["ins"], arm["outs"] = list(road.lanes_ab), list(road.lanes_ba)
                    arm["pt"], arm["dir"] = road.center[-1], unit(arm["angle"])
                arm["in"] = arm["ins"][0] if arm["ins"] else -1
                arm["out"] = arm["outs"][0] if arm["outs"] else -1
            J.incoming = [lid for a in J.arms for lid in a["ins"]]
            J.outgoing = [lid for a in J.arms for lid in a["outs"]]

        self._make_pockets()                         # right-turn lanes (RoadSpec.median): extra approach lanes
        ramp_skip = self._plan_ramps()               # (approach lane, exit lane) of the left turns ramps take over
        scramble = self._plan_scrambles()            # junction -> green of its phases (TownConfig.scramble)
        arrows = self._plan_arrows(scramble)         # junctions with a right-arrow phase (TownConfig.right_arrow)
        unsig = self._plan_unsignalized(scramble, arrows)    # priority crossings instead (TownConfig.unsignalized)
        self.stop_signs = self.stop_signs or bool(unsig)

        # ---- junction connectors + polygons + signals
        def connect(J, lin, lout, turn):
            h0, h1 = lin.heading[-1], lout.heading[0]
            pts = arc_bezier(lin.pts[-1], h0, lout.pts[0], h1, 64)
            c = Lane(len(self.lanes), pts, "conn", min(lin.speed_limit, lout.speed_limit), max(lin.width, lout.width))
            c.junction = J.id
            c.start_junction = c.end_junction = J.id
            c.turn = turn
            c.pred, c.succ = [lin.id], [lout.id]
            lin.succ.append(c.id)
            lout.pred.append(c.id)
            self.lanes.append(c)
            J.connectors.append(c.id)

        for J in self.junctions:
            for ia, arm_in in enumerate(J.arms):
                # a right-turn lane (Town._make_pockets) takes the approach's right turns; its other lanes share the
                # rest as an approach without one
                n_road = sum(self.lanes[x].kind != "pocket" for x in arm_in["ins"])
                pocket = n_road < len(arm_in["ins"])
                for k, lid_in in enumerate(arm_in["ins"]):
                    lin = self.lanes[lid_in]
                    moves = []                                 # (out arm, turn) of this approach
                    arms_out = [arm_out for ib, arm_out in enumerate(J.arms) if ib != ia and arm_out["outs"]]
                    turns = turn_labels([float(wrap(self.lanes[arm_out["outs"][0]].heading[0] - lin.heading[-1]))
                                         for arm_out in arms_out], cfg.turn_rule)
                    for arm_out, turn in zip(arms_out, turns):
                        moves.append((arm_out, turn))
                        kerb_turn = turn if cfg.left_hand_traffic else {"left": "right", "right": "left"}.get(turn, turn)
                        if lin.kind == "pocket":
                            outs = [arm_out["outs"][-1]] if turn == "right" else []
                        elif pocket and turn == "right":
                            outs = []
                        else:
                            outs = self._lane_map(len(J.arms), k, n_road, kerb_turn, arm_out["outs"])
                        for lid_out in outs:
                            if (lin.id, lid_out) not in ramp_skip:
                                connect(J, lin, self.lanes[lid_out], turn)
                    if not lin.succ:                           # a lane that no movement suits: it goes on anyway
                        # (into the nearest lane; rare on generated towns), an inner lane not across the kerb lane
                        kerb_side = "left" if cfg.left_hand_traffic else "right"
                        for arm_out, turn in [mv for mv in moves if k == 0 or mv[1] != kerb_side] or moves:
                            connect(J, lin, self.lanes[arm_out["outs"][min(k, len(arm_out["outs"]) - 1)]], turn)
            corners_r, corners_w = [], []
            for arm in J.arms:
                n = np.array([-arm["dir"][1], arm["dir"][0]])
                rs = self.roads[arm["road"]].spec
                corners_r += [arm["pt"] + n * rs.half_width, arm["pt"] - n * rs.half_width]
                corners_w += [arm["pt"] + n * rs.walk_outer, arm["pt"] - n * rs.walk_outer]
            J.road_poly = _hull(corners_r)
            J.walk_poly = _hull(corners_w)
            if J.signalized:
                if cfg.signal_mode == "two_phase":
                    group = _two_phase_groups([a["angle"] for a in J.arms])
                    J.phases = 2
                    if J.own_phases:
                        group = [J.own_phases[a["road"]] for a in J.arms]
                        J.phases = max(group) + 1
                    J.green = float(rng.uniform(*cfg.two_phase_green))
                    J.yellow = cfg.two_phase_yellow
                    J.allred = cfg.two_phase_allred
                    if J.id in scramble:            # phase 2: the people's (no car has it: all red)
                        J.scramble, J.phases, J.green = True, 3, scramble[J.id]
                else:
                    group = list(range(len(J.arms)))
                    J.phases = len(J.arms)
                    J.green = float(rng.uniform(*cfg.signal_green))
                    J.yellow = cfg.signal_yellow
                    J.allred = cfg.signal_allred
                J.offset = float(rng.uniform(0, J.cycle))
                if J.id in unsig:       # a priority crossing: no lights (the draws above are made all the same)
                    J.signalized = False
                    continue
                J.groups = list(group)
                for k, arm in enumerate(J.arms):
                    for lid in arm["ins"]:
                        lin = self.lanes[lid]
                        lin.signal = (J.id, group[k])
                        lin.stop_s = max(1.0, lin.length - cfg.stop_line_setback)
                if J.id in arrows and J.phases == 2 and any(self.lanes[lid].kind == "pocket" for lid in J.incoming):
                    J.arrow = cfg.right_arrow_s          # (after the offset: its draw is that of right_arrow 0)
                    for lid in J.incoming:
                        if self.lanes[lid].kind == "pocket":
                            self.lanes[lid].arrow = True
        self._make_yields()

        # swept strips of junction connectors (bends / skewed junctions bulge past the hull)
        # (lane + shoulder of the wider road; sidewalk only as wide as the narrower one: none if either has none)
        self.conn_road_polys, self.conn_walk_polys, self.conn_curb_polys = [], [], []
        for lane in self.lanes:
            if lane.kind != "conn":
                continue
            la, lb = self.lanes[lane.pred[0]], self.lanes[lane.succ[0]]
            ra = self.roads[la.road].spec
            rb = self.roads[lb.road].spec
            hl = max(ra.lane_width / 2 + ra.shoulder, rb.lane_width / 2 + rb.shoulder)
            self.conn_road_polys.append(self.strip(lane.pts, hl))
            if la.lane_index == 0 and lb.lane_index == 0:      # curbs and sidewalks only along the kerb lanes' turns
                self.conn_curb_polys.append(self.strip(lane.pts, hl + 0.2))
                self.conn_walk_polys.append(self.strip(lane.pts, hl + min(ra.sidewalk, rb.sidewalk)))
        self._make_ramps()
        self._make_bbox()
        self._make_raster()
        self._make_markings()
        self._make_signal_heads()
        self._make_stop_sign_posts()
        self._make_guardrails()
        self._make_buildings_and_trees(buildings)
        self._finalize_static()

    # ------------------------------------------------------------------ ramps
    def _ramp_path(self, A, C):
        """Centre line of a left-turn ramp from approach lane A to exit lane C, one lane width outside both: the
        taper and deceleration lane beside A, the curve round the corner, the acceleration lane and taper beside C.
        Also the ends of its pieces (for the links) and the A- / C-local spans."""
        side = 1.0 if self.cfg.left_hand_traffic else -1.0
        w = A.width

        def beside(lane, ss, off):
            p = lane.poly.interp(ss)
            h = lane.poly.heading(ss)
            return p + np.stack([-np.sin(h), np.cos(h)], -1) * (side * off)[:, None]

        a_hi = A.length - RAMP_SETBACK
        a_lo = a_hi - RAMP_DEC
        t0 = a_lo - RAMP_TAPER_IN
        c_lo = RAMP_SETBACK
        c_hi = c_lo + RAMP_ACC
        c_end = c_hi + RAMP_TAPER_OUT
        ds = 0.5
        st = np.arange(t0, a_lo, ds)
        taper_in = beside(A, st, w * (3 - 2 * ((st - t0) / RAMP_TAPER_IN)) * ((st - t0) / RAMP_TAPER_IN) ** 2)
        dec = beside(A, np.linspace(a_lo, a_hi, int(RAMP_DEC / ds) + 1), np.full(int(RAMP_DEC / ds) + 1, w))
        acc = beside(C, np.linspace(c_lo, c_hi, int(RAMP_ACC / ds) + 1), np.full(int(RAMP_ACC / ds) + 1, w))
        sc = np.arange(c_hi + ds, c_end + 1e-9, ds)
        u = (sc - c_hi) / RAMP_TAPER_OUT
        taper_out = beside(C, sc, w * (1 - (3 - 2 * u) * u * u))
        h0 = float(A.poly.heading(a_hi))
        h1 = float(C.poly.heading(c_lo))
        curve = arc_bezier(dec[-1], h0, acc[0], h1, 64)
        pts = np.concatenate([taper_in, dec, curve[1:-1], acc, taper_out])
        return pts, (dec[0], dec[-1], acc[0], acc[-1]), (t0, a_lo, a_hi), (c_lo, c_hi, c_end), curve

    def _plan_ramps(self):
        """Corners of signalised junctions that get an at-grade left-turn ramp (TownConfig.ramps, own random stream):
        where the kerb lane A of a 2-lane main road's approach turns left (60-120 deg) into the kerb lane C of a main
        road or street, A also goes straight on there, both lanes are long enough, the ramp keeps clear of the
        junction and of other roads, and no other ramp uses the same stretch of A or C. Returns the left turns
        (A, C) the ramps take over (no connector at the junction)."""
        self._ramp_plans = []
        if self.cfg.ramps <= 0.0:
            return set()
        rng = np.random.default_rng([self.seed, 0x72616D70])
        need_a = RAMP_SETBACK + RAMP_DEC + RAMP_TAPER_IN + 12.0
        need_c = RAMP_SETBACK + RAMP_ACC + RAMP_TAPER_OUT + 25.0
        used = {}                                   # lane -> [(s0, s1)] taken by a ramp
        for J in self.junctions:
            if not J.signalized:
                continue
            for arm_in in J.arms:
                if len(arm_in["ins"]) < 2:
                    continue
                A = self.lanes[arm_in["ins"][0]]
                straight = left = None
                outs = [o for o in J.arms if o is not arm_in and o["outs"]]
                dhs = [float(wrap(self.lanes[o["outs"][0]].heading[0] - A.heading[-1])) for o in outs]
                for arm_out, dh, turn in zip(outs, dhs, turn_labels(dhs, self.cfg.turn_rule)):   # as the connectors
                    kerb = dh if self.cfg.left_hand_traffic else -dh
                    if turn == "straight":
                        straight = arm_out
                    elif math.radians(60) <= kerb <= math.radians(120):
                        left = arm_out
                if straight is None or left is None:
                    continue
                C = self.lanes[left["outs"][0]]
                if self.roads[C.road].kind not in ("main", "street") or A.length < need_a or C.length < need_c:
                    continue
                if rng.random() >= self.cfg.ramps:
                    continue
                pts, ends, a_span, c_span, curve = self._ramp_path(A, C)
                if any(s0 < a_span[2] + RAMP_SETBACK and a_span[0] < s1 for s0, s1 in used.get(A.id, ())) or \
                        any(s0 < c_span[2] and 0.0 < s1 for s0, s1 in used.get(C.id, ())):
                    continue
                # clear of the junction's own surface, and of every other road
                if np.min(np.hypot(*(curve - J.pos).T)) < J.radius + A.width:
                    continue
                if any(min(np.min(np.hypot(*(rd.center[::4, None] - curve[None, ::4]).transpose(2, 0, 1))), 1e9)
                       < rd.spec.half_width + A.width for rd in self.roads if rd.id not in (A.road, C.road)):
                    continue
                used.setdefault(A.id, []).append((a_span[0], A.length))
                used.setdefault(C.id, []).append((0.0, c_span[2]))
                self._ramp_plans.append((J.id, A.id, C.id))
        return {(a, c) for _, a, c in self._ramp_plans}

    def _make_pockets(self):
        """Right-turn lanes (右折専用車線, lane kind 'pocket') of the roads with a centre strip (RoadSpec.median; left-hand
        traffic): at each end of such a road at a signalised junction where its cars may turn right, a lane in the
        centre strip as wide as it, POCKET_LEN m long (less on short roads, at least POCKET_MIN; the road's two take
        at most half of it each, POCKET_GAP m apart) after a POCKET_TAPER m taper out of the inner lane, where every
        lane of the approach can go straight on (else its inner lane is the right-turn lane already). Cars change
        into it from the inner lane (Lane.links, like a ramp's), from 3 m into the taper to POCKET_SOLID m before the
        stop line, and only it turns right there: it joins the approach's lanes (arm "ins", innermost), so
        _lane_map gives it the right turns and the inner lane goes straight on. No random draws."""
        cfg = self.cfg
        if not cfg.left_hand_traffic:
            return
        for road in self.roads:
            rs = road.spec
            if rs.median <= 0.0 or rs.oneway:
                continue
            L = road.length
            budget = min(POCKET_LEN + POCKET_TAPER, (L - POCKET_GAP) / 2.0)
            plen = budget - POCKET_TAPER
            if plen < POCKET_MIN:
                continue
            c, s = road.center, road.poly.s
            n = normals_of(c)
            inner_off = rs.lane_offsets()[-1]
            for end, jid in (("a", road.a), ("b", road.b)):
                J = self.junctions[jid]
                arm = next((a for a in J.arms if a["road"] == road.id and a["end"] == end), None)
                if not J.signalized or arm is None or not arm["ins"]:
                    continue
                h_in = self.lanes[arm["ins"][0]].heading[-1]
                outs = [o for o in J.arms if o is not arm and o["outs"]]
                turns = turn_labels([float(wrap(self.lanes[o["outs"][0]].heading[0] - h_in)) for o in outs],
                                    cfg.turn_rule)
                straight = next((o for o, t in zip(outs, turns) if t == "straight"), None)
                if "right" not in turns or straight is None or len(straight["outs"]) < len(arm["ins"]):
                    continue        # no right turn here, or a lane that cannot go straight on (it turns right itself)
                u = L - s if end == "b" else s                 # distance to this end
                m = u <= plen + POCKET_TAPER
                x = np.clip((u[m] - plen) / POCKET_TAPER, 0.0, 1.0)
                off = inner_off * x * x * (3.0 - 2.0 * x)        # inner lane -> the road's centre line
                sgn = 1.0 if end == "b" else -1.0              # driving side of the direction into this end
                pts = c[m] + n[m] * (sgn * off)[:, None]
                if end == "a":
                    pts = pts[::-1]
                P = Lane(len(self.lanes), pts, "pocket", rs.speed_limit, rs.median)
                P.road, P.end_junction = road.id, J.id
                P.start_junction = road.a if end == "b" else road.b
                P.lane_index = P.nlanes = rs.lanes
                A = self.lanes[arm["ins"][-1]]                 # the inner lane
                a_lo = A.length - (plen + POCKET_TAPER) + 3.0
                a_hi = A.length - cfg.stop_line_setback - POCKET_SOLID
                r0 = P.poly.project(np.asarray(A.poly.interp1(a_lo)))[0]
                r1 = P.poly.project(np.asarray(A.poly.interp1(a_hi)))[0]
                A.links[P.id] = (a_lo, a_hi, r0, (r1 - r0) / (a_hi - a_lo))
                self.lanes.append(P)
                road.pockets.append(P.id)
                road.pocket_span[end] = (plen, POCKET_TAPER)
                arm["ins"].append(P.id)
                J.incoming.append(P.id)

    def _plan_scrambles(self):
        """Junctions that become scramble crossings (TownConfig.scramble), with the green of their phases: signalised
        4-arm junctions of two-phase signals on a main road. Own random stream (two draws per such junction,
        whatever the chance)."""
        cfg = self.cfg
        if cfg.scramble <= 0.0 or cfg.signal_mode != "two_phase":
            return {}
        rng = np.random.default_rng([self.seed, 0x7363726D])
        out = {}
        for J in self.junctions:
            if not J.signalized or len(J.arms) != 4 or \
                    not any(self.roads[a["road"]].spec.kind == "main" for a in J.arms):
                continue
            u, green = rng.random(), float(rng.uniform(*cfg.scramble_green))
            if u < cfg.scramble:
                out[J.id] = green
        return out

    def _plan_arrows(self, scramble):
        """Junctions that get a right-arrow phase (TownConfig.right_arrow): signalised junctions of two-phase signals
        that are not scrambles; _make_signals gives it to those whose approaches have right-turn lanes. Own random
        stream (one draw per signalised junction, whatever the chance)."""
        cfg = self.cfg
        if cfg.right_arrow <= 0.0 or cfg.signal_mode != "two_phase":
            return set()
        rng = np.random.default_rng([self.seed, 0x6172726F])
        return {J.id for J in self.junctions if J.signalized and J.id not in scramble and rng.random() < cfg.right_arrow}

    def _plan_unsignalized(self, scramble, arrows):
        """Junctions that become priority crossings without lights (TownConfig.unsignalized): signalised 3+-arm
        junctions that are no scramble, have no right arrow and no ramp. The minor road gets 止まれ (stop_signs) and
        gives way, as in the towns from a graph (_make_yields). Own random stream (one draw per signalised junction,
        whatever the chance), so the rest of the town is that of unsignalized 0."""
        cfg = self.cfg
        if getattr(cfg, "unsignalized", 0.0) <= 0.0:
            return set()
        rng = np.random.default_rng([self.seed, 0x756E7367])
        ramp_j = {p[0] for p in getattr(self, "_ramp_plans", ())}
        out = set()
        for J in self.junctions:
            if not J.signalized:
                continue
            u = rng.random()
            if u < cfg.unsignalized and J.id not in scramble and J.id not in arrows and J.id not in ramp_j:
                out.add(J.id)
        return out

    def _make_ramps(self):
        """The planned ramps (_plan_ramps): a 'ramp' lane each (no predecessor or successor: cars change into it from
        A and out of it into C, Lane.links over the stretches beside them), its road / curb / sidewalk strips (with
        the junctions' connector strips: every renderer and raster draws them), and self.ramps."""
        side = 1.0 if self.cfg.left_hand_traffic else -1.0
        for jid, aid, cid in self._ramp_plans:
            A, C = self.lanes[aid], self.lanes[cid]
            ra, rc = self.roads[A.road].spec, self.roads[C.road].spec
            pts, ends, a_span, c_span, _ = self._ramp_path(A, C)
            R = Lane(len(self.lanes), pts, "ramp", min(A.speed_limit, C.speed_limit), A.width)
            R.junction = jid
            R.turn = "left" if self.cfg.left_hand_traffic else "right"
            R.yields, R.wait_s = [], None
            r = [R.poly.project(np.asarray(e))[0] for e in ends]      # R-local ends of its pieces
            t0, a_lo, a_hi = a_span
            c_lo, c_hi, c_end = c_span
            A.links[R.id] = (a_lo, a_hi, r[0], (r[1] - r[0]) / (a_hi - a_lo))
            R.links[C.id] = (r[2], R.length, c_lo, (c_hi - c_lo) / (r[3] - r[2]))
            self.lanes.append(R)
            shoulder = max(ra.shoulder, rc.shoulder)
            sidewalk = max(min(ra.sidewalk, rc.sidewalk), 1.5)
            hl = R.width / 2 + shoulder
            self.conn_road_polys.append(self.strip(R.pts, hl))
            self.conn_curb_polys.append(self.strip(R.pts, hl + 0.2))
            self.conn_walk_polys.append(self.strip(R.pts, hl + sidewalk))
            self.ramps.append({"lane": R.id, "junction": jid, "from": aid, "to": cid, "r_spans": r,
                               "a_span": a_span, "c_span": c_span, "half": hl, "side": side})

    def on_ramp(self, pts, margin=0.0):
        """True for points on a ramp's road surface (strip of half width + margin)."""
        pts = np.asarray(pts, float).reshape(-1, 2)
        out = np.zeros(len(pts), bool)
        for rp in self.ramps:
            R = self.lanes[rp["lane"]]
            d = np.min(np.hypot(*(pts[:, None] - R.pts[None, ::2]).transpose(2, 0, 1)), axis=1)
            out |= d < rp["half"] + margin
        return out

    # ------------------------------------------------------------------ helpers
    def _road_specs(self, edges, nx, ny):
        """RoadSpec of every kept grid edge ((i, j), (i', j')). uniform: all TownConfig streets. mixed: the edges
        of `main_roads` interior grid lines (a row and a column first) are main roads; the others are streets,
        residential roads or alleys (road_mix). Own random stream: the layout draws stay those of the uniform
        town with the same seed."""
        cfg = self.cfg
        if cfg.road_types == "uniform":
            street = RoadSpec.street(cfg)
            return [street] * len(edges)
        if cfg.road_types != "mixed":
            raise ValueError(f"road_types must be uniform or mixed (got {cfg.road_types!r})")
        rng = np.random.default_rng([self.seed, 0x726F6164])
        rows = [("row", j) for j in range(1, ny - 1)]
        cols = [("col", i) for i in range(1, nx - 1)]
        lines = []
        for group in (rows, cols):
            if group and len(lines) < cfg.main_roads:
                lines.append(group[int(rng.integers(len(group)))])
        rest = [g for g in rows + cols if g not in lines]
        for k in rng.permutation(len(rest))[:max(0, cfg.main_roads - len(lines))]:
            lines.append(rest[k])
        mix = np.asarray(cfg.road_mix, float)
        kinds = ["street", "residential", "alley"]
        out = []
        for (i0, j0), (i1, j1) in edges:
            on_main = any((t == "row" and j0 == j1 == v) or (t == "col" and i0 == i1 == v) for t, v in lines)
            kind = "main" if on_main else kinds[int(rng.choice(3, p=mix / mix.sum()))]
            out.append(RoadSpec.of_kind(kind, cfg))
        # Multi-lane main roads: every lane of an approach needs a movement (_lane_map). Lane k > 0 goes straight on
        # into lane k of a road with more than k lanes; the innermost one may turn across the oncoming traffic (右折)
        # instead, at a junction of 3+ roads (and becomes a right-turn lane where the road straight on has fewer
        # lanes). A main road that would strand a lane (its end is a bend into a road with fewer lanes, where the
        # main line meets the town's edge, or it goes straight on into one with no right turn there) gets fewer
        # lanes, up to the junction where all of its lanes have somewhere to go. Grid directions: (i, j) is (x, y).
        arms = {}
        for n, (ka, kb) in enumerate(edges):
            arms.setdefault(ka, []).append((n, (kb[0] - ka[0], kb[1] - ka[1])))
            arms.setdefault(kb, []).append((n, (ka[0] - kb[0], ka[1] - kb[1])))
        across = (lambda t: (t[1], -t[0])) if cfg.left_hand_traffic else (lambda t: (-t[1], t[0]))
        changed = True
        while changed:
            changed = False
            for al in arms.values():
                for n, d in al:
                    m = out[n].lanes
                    if m < 2:
                        continue
                    t = (-d[0], -d[1])                     # direction of travel into the junction
                    others = [(n2, d2) for n2, d2 in al if n2 != n]
                    if len(others) == 1:                   # a bend: lane k goes on in lane k
                        straight, turn_across = others[0][0], False
                    else:
                        straight = next((n2 for n2, d2 in others if d2 == t), None)
                        turn_across = any(d2 == across(t) for _, d2 in others)
                    n_s = out[straight].lanes if straight is not None else 0
                    fit = min(m, max(2, n_s + 1) if turn_across else max(n_s, 1))
                    if fit < m:
                        out[n] = RoadSpec("main", **ROAD_KINDS["main"], lanes=fit, median=out[n].median)
                        changed = True
        return out

    def _make_bbox(self):
        pts = np.concatenate([r.center for r in self.roads])
        m = 45.0
        self.bbox = (pts[:, 0].min() - m, pts[:, 1].min() - m, pts[:, 0].max() + m, pts[:, 1].max() + m)

    @staticmethod
    def strip(pts, half):
        left = offset_polyline(pts, half)
        right = offset_polyline(pts, -half)
        return np.concatenate([left, right[::-1]])

    def road_polygon(self, road, half):
        left = offset_polyline(road.center, half)
        right = offset_polyline(road.center, -half)
        return np.concatenate([left, right[::-1]])

    def _make_raster(self):
        """Coarse drivable raster: 0 off-road, 1 road, 2 sidewalk."""
        R = Raster(self.bbox, 0.2)
        img = np.zeros((R.H, R.W), np.uint8)
        for road in self.roads:
            R.fill(img, self.road_polygon(road, road.walk_outer), 2)
        for J in self.junctions:
            R.fill(img, J.walk_poly, 2)
        for poly in self.conn_walk_polys:
            R.fill(img, poly, 2)
        for road in self.roads:
            R.fill(img, self.road_polygon(road, road.half_width), 1)
        for J in self.junctions:
            R.fill(img, J.road_poly, 1)
        for poly in self.conn_road_polys:
            R.fill(img, poly, 1)
        self.drv_raster = R
        self.drivable = img

    def is_drivable(self, pts):
        return self.drv_raster.sample(self.drivable, pts) == 1

    def surface(self, pts):
        return self.drv_raster.sample(self.drivable, pts)

    def _make_markings(self):
        cfg = self.cfg
        side = 1.0 if cfg.left_hand_traffic else -1.0
        mw = 0.15

        def strip(pts, off, width):
            a = offset_polyline(pts, off + width / 2)
            b = offset_polyline(pts, off - width / 2)
            return np.concatenate([a, b[::-1]])

        def stop_line(lane, s, rs, pocket=False):
            """Stop line across incoming `lane` at arc length `s` (centre-line side to edge; one-way roads: edge to
            edge), 0.45 m deep. `lane` is the kerb lane: the line runs on over the other lanes of its direction (and
            its right-turn lane: pocket)."""
            p = lane.poly.interp(s)
            h = float(lane.poly.heading(s))
            u, n = unit(h), unit(h + math.pi / 2)
            inner = -side * (rs.lane_width / 2.0 + (lane.nlanes - 1) * rs.lane_width   # towards road centre
                             + (rs.median if pocket else 0.0))
            if rs.edge == "classic":
                outer = side * (rs.lane_width / 2.0 + rs.shoulder - 0.35)
            else:                                    # up to the edge line
                outer = side * (rs.lane_width / 2.0 + 0.2)
            if rs.oneway:
                inner = -outer - side * (lane.nlanes - 1) * rs.lane_width
            a0 = p + n * inner
            a1 = p + n * outer
            w = 0.45
            return np.array([a0 - u * w / 2, a1 - u * w / 2, a1 + u * w / 2, a0 + u * w / 2])

        def diamond(lane, s_c):
            """The ◇ painted in `lane` before a zebra without signals, its centre at arc length s_c: its four sides
            as quads (no holes, so both renderers fill them alike)."""
            length, width, lw = ZEBRA_DIAMOND
            p = lane.poly.interp(s_c)
            h = float(lane.poly.heading(s_c))
            u, n = unit(h), unit(h + math.pi / 2)
            tips = [p + u * length / 2, p + n * width / 2, p - u * length / 2, p - n * width / 2]
            quads = []
            for a, b in zip(tips, tips[1:] + tips[:1]):
                e = (b - a) / np.hypot(*(b - a))
                q = np.array([-e[1], e[0]]) * lw / 2
                quads.append(np.array([a - q, b - q, b + q, a + q]))
            return quads

        def tomare_text(lane, s_line, lane_width):
            """The 止まれ painted before a stop line: its three characters side by side across the lane (left to
            right as the driver reads them), stretched along it, row 0 of the glyphs at the far end. Rectangles
            from runs of paint, merged down the rows (no holes, so both renderers fill them alike)."""
            cw = min(TOMARE_CHAR_W, (lane_width - 0.5 - 2 * TOMARE_SPACE) / 3)
            total = 3 * cw + 2 * TOMARE_SPACE
            s_far = s_line - TOMARE_GAP
            if s_far - TOMARE_LEN < 0.5:
                return []
            rects = []
            for k, glyph in enumerate(TOMARE):
                rows = [np.frombuffer(r.encode(), np.uint8) == ord("#") for r in glyph]
                nr, nc = len(rows), len(rows[0])
                left = total / 2 - k * (cw + TOMARE_SPACE)          # lateral of the character's left edge (+ = left)
                open_runs = {}                                       # (c0, c1) -> first row
                for r in range(nr + 1):
                    runs = set()
                    if r < nr:
                        m = np.concatenate([[False], rows[r], [False]])
                        d = np.diff(m.astype(np.int8))
                        runs = set(zip(np.nonzero(d == 1)[0].tolist(), np.nonzero(d == -1)[0].tolist()))
                    for run in list(open_runs):
                        if run not in runs:                          # the rectangle ends above row r
                            r0 = open_runs.pop(run)
                            sa, sb = s_far - r0 * TOMARE_LEN / nr, s_far - r * TOMARE_LEN / nr
                            la, lb = left - run[0] * cw / nc, left - run[1] * cw / nc
                            pa, pb = lane.poly.interp(sa), lane.poly.interp(sb)
                            na = unit(float(lane.poly.heading(sa)) + math.pi / 2)
                            nb = unit(float(lane.poly.heading(sb)) + math.pi / 2)
                            rects.append(np.array([pa + na * la, pa + na * lb, pb + nb * lb, pb + nb * la]))
                    for run in runs:
                        open_runs.setdefault(run, r)
            return rects

        for road in self.roads:
            rs = road.spec
            hw = rs.half_width
            c = road.center
            L = road.length
            s = road.poly.s
            # edge lines (solid; not where a ramp's deceleration / acceleration lane runs beside the road)
            if rs.edge in ("classic", "lane"):
                for sgn in (1, -1):
                    off = sgn * ((hw - 0.35) if rs.edge == "classic" else (rs.lane_outer + mw / 2 + 0.05))
                    if not self.ramps:
                        self.markings.append(strip(c, off, mw))
                        continue
                    keep = ~self.on_ramp(offset_polyline(c, off), 0.3)
                    for run in np.split(np.arange(len(c)), np.nonzero(np.diff(keep.astype(int)))[0] + 1):
                        if keep[run[0]] and len(run) >= 2:
                            self.markings.append(strip(c[run], off, mw))
            # centre line: solid near junctions, dashed elsewhere (main roads: solid yellow, no overtaking; with a
            # centre strip: _median_markings)
            if rs.center == "yellow" and rs.median > 0.0:
                self._median_markings(road, strip, mw)
            elif rs.center == "yellow":
                self.markings_yellow.append(strip(c, 0.0, mw))
            sig_a = self.junctions[road.a].signalized
            sig_b = self.junctions[road.b].signalized
            solid_a = 18.0 if sig_a else 0.0
            solid_b = 18.0 if sig_b else 0.0
            seg = []
            if solid_a > 0:
                seg.append((0.0, min(solid_a, L)))
            t = solid_a + 2.0
            while t < L - solid_b - 2.0:
                seg.append((t, min(t + 5.0, L - solid_b - 2.0)))
                t += 10.0
            if solid_b > 0:
                seg.append((max(0.0, L - solid_b), L))
            for s0, s1 in seg if rs.center == "dashed" else ():
                m = (s >= s0) & (s <= s1)
                if m.sum() >= 2:
                    self.markings.append(strip(c[m], 0.0, mw))
            # lane lines between the lanes of one direction (車線境界線): white, dashed 5 m / 5 m, solid over the
            # last 20 m before a signalised junction (no lane changes there)
            if rs.lanes > 1:
                solid_a = 20.0 if sig_a else 0.0
                solid_b = 20.0 if sig_b else 0.0
                seg = [(0.0, min(solid_a, L))] if solid_a > 0 else []
                t = solid_a + 2.5
                while t < L - solid_b - 2.5:
                    seg.append((t, min(t + 5.0, L - solid_b - 2.5)))
                    t += 10.0
                if solid_b > 0:
                    seg.append((max(0.0, L - solid_b), L))
                for k in range(1, rs.lanes):
                    for off in ([(k - rs.lanes / 2.0) * rs.lane_width] if rs.oneway else
                                [sgn * (rs.median / 2.0 + k * rs.lane_width) for sgn in (1, -1)]):
                        for s0, s1 in seg:
                            m = (s >= s0) & (s <= s1)
                            if m.sum() >= 2:
                                self.markings.append(strip(c[m], off, mw))
            # stop lines and crosswalks at signalised ends; a stop line only at the minor road's 止まれ
            # (one-way roads: no lane arrives at their start, so no stop line there; the crosswalk stays)
            for end, J in (("a", self.junctions[road.a]), ("b", self.junctions[road.b])):
                if end == "b":
                    lane = self.lanes[road.lane_ab]
                    s_end = L
                    direction = 1.0
                else:
                    lane = self.lanes[road.lane_ba] if road.lane_ba >= 0 else None
                    s_end = 0.0
                    direction = -1.0
                if not J.signalized:
                    if lane is not None and lane.stop_sign_s is not None:
                        self.markings.append(stop_line(lane, lane.stop_sign_s, rs))
                        self.markings.extend(tomare_text(lane, lane.stop_sign_s, rs.lane_width))
                    continue
                if lane is not None:
                    self.markings.append(stop_line(lane, lane.stop_s, rs, end in road.pocket_span))
                # crosswalk (zebra) between stop line and junction
                cs0 = s_end - direction * 4.2
                cs1 = s_end - direction * 0.8
                lo, hi = min(cs0, cs1), max(cs0, cs1)
                m = (s >= lo) & (s <= hi)
                if m.sum() < 2:
                    continue
                cc = c[m]
                k = -hw + 0.5
                while k + 0.45 <= hw - 0.3:
                    self.crosswalks.append(strip(cc, k + 0.225, 0.45))
                    k += 0.9
            # zebras without signals along the road (Town.from_graph zebras): the stripes, and for the lanes of both
            # directions a stop line ZEBRA_STOP_BACK before them and a ◇ ZEBRA_DIAMONDS before them (where the road
            # is long enough)
            for zr, zs in self.zebras:
                if zr != road.id:
                    continue
                cc = road.poly.interp(np.linspace(zs - ZEBRA_HALF, zs + ZEBRA_HALF, 5))
                k = -hw + 0.5
                while k + 0.45 <= hw - 0.3:
                    self.crosswalks.append(strip(cc, k + 0.225, 0.45))
                    k += 0.9
                for lids, sgn in ((road.lanes_ab, -1.0), (road.lanes_ba, 1.0)):
                    for n_l, lid in enumerate(lids):
                        lane = self.lanes[lid]
                        near = np.array(road.poly.interp1(zs + sgn * ZEBRA_HALF))      # the stripes' near edge
                        s_near = float(lane.poly.project(near)[0])
                        if lane.lane_index == 0 and s_near - ZEBRA_STOP_BACK > 1.0:
                            self.markings.append(stop_line(lane, s_near - ZEBRA_STOP_BACK, rs))
                        for back in ZEBRA_DIAMONDS:
                            if s_near - back > ZEBRA_DIAMOND[0]:
                                self.markings.extend(diamond(lane, s_near - back))

        for rp in self.ramps:
            self._ramp_markings(rp, strip, mw)

    def _median_markings(self, road, strip, mw):
        """Paint of a road's centre strip (RoadSpec.median, + = left of a -> b): yellow lines along both its edges,
        white diagonal stripes between them (導流帯), and at each right-turn lane (Town.pocket_span) the yellow line on
        the far edge only, the white line into it on the near edge (dashed where cars change into it, solid over
        the last POCKET_SOLID m before the stop line; none along the taper), and no stripes."""
        rs, c, s, L = road.spec, road.center, road.poly.s, road.length
        half = rs.median / 2.0
        span_a = sum(road.pocket_span["a"]) if "a" in road.pocket_span else 0.0
        span_b = sum(road.pocket_span["b"]) if "b" in road.pocket_span else 0.0

        def line(s0, s1, off, yellow=False):
            m = (s >= s0) & (s <= s1)
            if m.sum() >= 2:
                (self.markings_yellow if yellow else self.markings).append(strip(c[m], off, mw))

        line(0.0, L - span_b, half, yellow=True)               # the edge towards a -> b's lanes
        line(span_a, L, -half, yellow=True)                    # towards b -> a's
        for end, off in (("b", half), ("a", -half)):           # the white line into each right-turn lane
            if end not in road.pocket_span:
                continue
            plen, _ = road.pocket_span[end]
            solid = self.cfg.stop_line_setback + POCKET_SOLID          # u: m from the junction end
            dashes = [(u, min(u + 3.0, plen)) for u in np.arange(solid + 3.0, plen, 6.0)]
            for u0, u1 in dashes + [(0.0, solid)]:
                line(*((L - u1, L - u0) if end == "b" else (u0, u1)), off)
        # 導流帯: diagonal stripes between the yellow edges where no right-turn lane is
        h0, h1 = max(span_a, 1.0), L - max(span_b, 1.0)
        o0, o1 = -half + 0.25, half - 0.25
        n = normals_of(c)
        dx = o1 - o0
        for t in np.arange(h0, h1 - dx - 0.6, 3.0):
            corners = [(t, o0), (t + 0.6, o0), (t + dx + 0.6, o1), (t + dx, o1)]
            poly = []
            for ss, oo in corners:
                i = int(np.clip(np.searchsorted(s, ss), 0, len(s) - 1))
                poly.append(c[i] + n[i] * oo)
            self.markings.append(np.array(poly))

    def _ramp_markings(self, rp, strip, mw):
        """A ramp's paint: the wide dashed line between it and the lane beside it (車線境界線 of a deceleration /
        acceleration lane: 0.3 m, 3 m / 3 m), its outer edge line, the inner edge line along the curve, and a zebra
        crossing where the sidewalk crosses the curve (Town._finalize_static moves the walkway there)."""
        R = self.lanes[rp["lane"]]
        side = rp["side"]
        s, pts = R.s, R.pts
        r0, r1, r2, r3 = rp["r_spans"]
        w = R.width
        out_off = side * (w / 2 + mw / 2 + 0.05)
        self.markings.append(strip(pts, out_off, mw))                       # outer edge
        m = (s >= r1) & (s <= r2)
        if m.sum() >= 2:
            self.markings.append(strip(pts[m], -out_off, mw))               # inner edge along the curve
        for lo, hi in ((r0, r1), (r2, r3)):
            t = lo
            while t < hi - 1.0:
                m = (s >= t) & (s <= min(t + 3.0, hi))
                if m.sum() >= 2:
                    self.markings.append(strip(pts[m], -side * w / 2, 0.3))
                t += 6.0
        # zebra across the curve where the sidewalks of A's and C's roads would run through it
        for lane_id, road in ((rp["from"], self.roads[self.lanes[rp["from"]].road]),
                              (rp["to"], self.roads[self.lanes[rp["to"]].road])):
            ww = road.spec.walkway()
            if ww is None:
                continue
            L = self.lanes[lane_id]
            sgn = side if lane_id in road.lanes_ab else -side
            line = offset_polyline(road.center, sgn * ww[0])
            d = np.hypot(*(pts[:, None] - line[None, ::2]).transpose(2, 0, 1)).min(axis=1)
            cand = np.nonzero((s >= r1) & (s <= r2) & (d < 0.6))[0]
            if not len(cand):
                continue
            sc = float(s[cand[np.argmin(d[cand])]])
            m = (s >= sc - 1.7) & (s <= sc + 1.7)
            k = -(w / 2 + 0.2)
            while k + 0.45 <= w / 2 + 0.2:
                self.crosswalks.append(strip(pts[m], k + 0.225, 0.45))
                k += 0.9
            rp.setdefault("crossings", []).append(sc)

    def _make_yields(self):
        """Who gives way inside a junction. Connectors of approaches that are green at the same time (opposite
        approaches with two-phase signals) may cross; the lower-ranked movement (right < left < straight) yields.
        Each yielding connector gets yields = [(other connector, s here, s there)], the closest points of the
        two centre lines, and wait_s: where its front bumper waits, short of the first crossing.
        Unsignalised junctions with 3+ arms (Town.from_graph) are priority crossings: the approaches of the minor road
        (_priority_groups) give way to every movement of the priority road they would touch, and movements of the
        same road are ranked as above.
        Two equal movements that cross (the right turns of the paired approaches at a skewed junction) are resolved
        too, by _equal_gives_way: if one of them already gives way to the other's approach, that one (cars queue
        behind each other in the single lane: the other order deadlocks), else the one from the minor road (road
        types: main > street > residential > alley), else the one with the other approach on its left (左方優先).
        web/src/traffic.js makeYields() makes the same decisions for the browser demo.
        In mixed towns the bends (unsignalised) whose two turns pass too closely are taken one at a time the same
        way: the outer turn waits clear of the inner one (_narrow_wait), possibly before the bend.
        Towns from a graph (mirrored_turn_yield): a right turn also gives way, at its entry, to the oncoming left turn
        around the same corner when their centre lines run closer than MIRROR_PASS (道路交通法: 右折車は対向の
        左折車の進行も妨げない). On the 3 m lanes of real residential roads the two bodies pass within decimetres
        (concentric arcs 3 m apart; the car's corners and its tracking error eat the rest), which cost the expert
        two collisions in the Sapporo town at junction radius 6 m; the procedural towns' 3.5 m streets and 9.5 m
        junctions leave more room and keep the old rules.
        When that left turn comes out of the minor road (止まれ) and the right turn leaves the priority road, the minor
        road's car waits (TownConfig.side_left_waits): at its entry (entry_yields), while its wait point for the
        priority road's other cars stays where it was, metres into the junction. A car that is already in there cannot
        make room, so the right turn still waits for that one (only_inside).
        Towns from a graph (stop_signs) also put a 止まれ stop line on every approach of the minor road to a priority
        crossing, STOP_SIGN_SETBACK before the end of its lane (Lane.stop_sign_s; _make_markings paints it): the
        expert stops there once, then goes on to its connector's wait point and gives way from there."""
        rank = {"right": 0, "left": 1, "straight": 2}
        for lane in self.lanes:
            lane.yields, lane.wait_s, lane.stop_sign_s, lane.mirrored = [], None, None, frozenset()
            lane.only_inside, lane.entry_yields = frozenset(), []
        for J in self.junctions:
            narrow = not J.signalized and self.cfg.road_types == "mixed" and len(J.arms) < 3
            prio = not J.signalized and len(J.arms) >= 3
            if not (J.signalized or narrow or prio):
                continue
            major = self._priority_groups(J) if prio else None
            if prio and self.stop_signs:
                for arm in J.arms:
                    for lid in arm["ins"]:
                        if major[lid] == 1:
                            lin = self.lanes[lid]
                            lin.stop_sign_s = max(0.5, lin.length - STOP_SIGN_SETBACK)
            conns = [self.lanes[c] for c in J.connectors]
            equals = []
            for a in conns:
                ga = self.lanes[a.pred[0]].signal
                for b in conns:
                    gb = self.lanes[b.pred[0]].signal
                    if b.pred[0] == a.pred[0]:
                        continue
                    # priority crossing, a and b from different roads: the minor one gives way whatever the turns
                    minor = prio and major[a.pred[0]] != major[b.pred[0]]
                    if minor and major[a.pred[0]] == 0:
                        continue
                    if not (narrow or prio) and (ga is None or gb is None or ga[1] != gb[1]):
                        continue
                    equal = rank[a.turn] == rank[b.turn]       # equal pairs once each, in a fixed order
                    if not minor and (rank[a.turn] > rank[b.turn] or
                                      (equal and (narrow or (a.pred[0], a.succ[0]) > (b.pred[0], b.succ[0])))):
                        continue
                    pa, pb = a.poly.pts, b.poly.pts
                    d = np.hypot(*(pa[:, None, :] - pb[None, :, :]).transpose(2, 0, 1))
                    i, j = np.unravel_index(int(np.argmin(d)), d.shape)
                    # signalised: the two cars would touch (a crossing or a merge). Unsignalised bends of a mixed
                    # town: the turns pass too closely (narrow lanes; the body of a turning car swings out)
                    if d[i, j] >= (NARROW_PASS if narrow else 2.2):
                        continue
                    if equal and not minor:                  # decided below, after the ranked ones
                        equals.append((a, b, float(a.poly.s[i]), float(b.poly.s[j])))
                        continue
                    a.yields.append((b.id, float(a.poly.s[i]), float(b.poly.s[j])))
            # approaches each connector gives way to by rank (taken before the equal pairs: order-independent)
            ranked = {c.id: {self.lanes[y[0]].pred[0] for y in c.yields} for c in conns}
            for a, b, sa, sb in equals:
                if self._equal_gives_way(J, a, b, ranked):
                    a.yields.append((b.id, sa, sb))
                else:
                    b.yields.append((a.id, sb, sa))
            if self.mirrored_turn_yield and len(J.arms) >= 3:
                for a in conns:
                    if a.turn != "right":
                        continue
                    for b in conns:
                        if b.turn != "left" or b.pred[0] == a.pred[0] or any(y[0] == b.id for y in a.yields):
                            continue
                        if (self.lanes[b.pred[0]].road != self.lanes[a.succ[0]].road or
                                self.lanes[b.succ[0]].road != self.lanes[a.pred[0]].road):
                            continue                         # not the same corner the other way round
                        d = np.hypot(*(a.poly.pts[:, None, :] - b.poly.pts[None, :, :]).transpose(2, 0, 1))
                        if d.min() < MIRROR_PASS:            # wait at the entry until the left turn has cleared
                            a.yields.append((b.id, 0.0, float(b.length)))
                            a.mirrored |= {b.id}
                            if self.cfg.side_left_waits and prio and b.yields and \
                                    major[a.pred[0]] == 0 and major[b.pred[0]] == 1:
                                a.only_inside |= {b.id}
                                b.entry_yields.append((a.id, 0.0, float(a.length)))
            for a in conns:
                if not a.yields:
                    continue
                a.yields.sort(key=lambda y: y[1])
                # the furthest front-bumper position whose front circle (half a car width behind the bumper) stays
                # out of the corridor that every car it yields to checks along its path (NPCs: half width + circle
                # radius + 0.35 m, about 2.25 m): waiting there blocks nobody
                others = np.concatenate([self.lanes[b].poly.pts for b, _, _ in a.yields])
                if narrow:
                    # the inner car is still straightening out over the first metres of its next lane
                    tails = [self.lanes[self.lanes[b].succ[0]].pts[:13] for b, _, _ in a.yields]
                    a.wait_s = self._narrow_wait(a, np.concatenate([others] + tails))
                    continue
                wait = 0.0
                for sb in np.arange(a.yields[0][1], -0.01, -0.25):
                    sc = sb - 0.9
                    c = a.poly.interp1(sc) if sc >= 0 else a.poly.pts[0] + sc * a.poly.seg_dir[0]
                    if np.min(np.hypot(*(others - np.asarray(c)).T)) >= YIELD_CLEAR:
                        wait = float(sb)
                        break
                a.wait_s = wait

    def _priority_groups(self, J):
        """Unsignalised crossing: approach lane -> 0 on the priority road, 1 on the minor road(s). The priority road
        is a pair of nearly opposite arms (the through road of a T-junction); with a choice, the pair of the higher
        road kind, then the longer one."""
        road_rank = {"alley": 0, "residential": 1, "street": 2, "main": 3}
        arms = J.arms
        best, pair = None, None
        for i in range(len(arms)):
            for k in range(i + 1, len(arms)):
                opp = abs(float(wrap(arms[i]["angle"] - arms[k]["angle"])))
                ri, rk = (road_rank[self.roads[arms[x]["spec"]].kind] for x in (i, k))
                li, lk = (self.roads[arms[x]["spec"]].length for x in (i, k))
                key = (opp > math.radians(120), min(ri, rk), ri + rk, li + lk, opp)
                if best is None or key > best:
                    best, pair = key, (i, k)
        return {lid: 0 if k in pair else 1 for k, arm in enumerate(arms) for lid in arm["ins"]}

    def _equal_gives_way(self, J, a, b, ranked):
        """True if connector `a` gives way to `b` (equal movements whose paths cross; see _make_yields)."""
        pa, pb = a.pred[0], b.pred[0]
        if (pa in ranked[b.id]) != (pb in ranked[a.id]):
            return pb in ranked[a.id]                 # a already waits for b's approach (or b for a's)
        road_rank = {"alley": 0, "residential": 1, "street": 2, "main": 3}
        ka = road_rank[self.roads[self.lanes[pa].road].kind]
        kb = road_rank[self.roads[self.lanes[pb].road].kind]
        if ka != kb:
            return ka < kb                            # the minor road gives way
        # 左方優先: give way to the car that comes from the left (the right with right-hand traffic); clear cases only
        h = float(self.lanes[pa].heading[-1])
        v = b.poly.pts[0] - J.pos
        side = (math.cos(h) * v[1] - math.sin(h) * v[0]) / max(float(np.hypot(v[0], v[1])), 1e-9)
        if not self.cfg.left_hand_traffic:
            side = -side
        if abs(side) > 0.2:
            return side > 0
        return pa < pb

    @staticmethod
    def _narrow_wait(a, others):
        """Narrow bend: the furthest front-bumper position of connector `a` (down to 12 m before it, on the approach
        lane) where the waiting car's front corners and sides keep NARROW_CLEAR from `others`, the centre lines of the
        turns it gives way to (and the first metres after them), so the inner turn sweeps past it."""
        p0, u0 = a.poly.pts[0], a.poly.seg_dir[0]
        h0 = math.atan2(u0[1], u0[0])
        for sb in np.arange(a.yields[0][1], -12.01, -0.25):
            pts = []
            for back in (0.0, 0.9, 2.2):           # front bumper, front circle, middle of the car
                sp = sb - back
                c = np.asarray(a.poly.interp1(sp)) if sp >= 0 else p0 + sp * u0
                h = a.poly.heading1(sp) if sp >= 0 else h0
                n = np.array([-math.sin(h), math.cos(h)]) * 0.95
                pts += [c + n, c - n]
            if min(float(np.min(np.hypot(*(others - q).T))) for q in pts) >= NARROW_CLEAR:
                return float(sb)
        return -12.0

    def _make_signal_heads(self):
        """Far-side overhead signal (Japanese style) for every signalised approach.

        The head hangs over the outgoing lane of the straight movement, just past
        the junction; the pole stands on that road's curb-side sidewalk. For a
        T-junction approached from the stem, the head stands on the far sidewalk.
        """
        cfg = self.cfg
        side = 1.0 if cfg.left_hand_traffic else -1.0
        for J in self.junctions:
            if not J.signalized:
                continue
            for k, arm in enumerate(J.arms):
                if arm["in"] < 0:
                    continue
                lane = self.lanes[arm["in"]]
                h_in = float(lane.heading[-1])
                straight = [c for c in lane.succ if self.lanes[c].turn == "straight"]
                if straight:
                    out = self.lanes[self.lanes[straight[0]].succ[0]]
                    s_h = min(2.5, out.length / 2)
                    head = out.poly.interp(s_h)
                    h_out = float(out.poly.heading(s_h))
                    n = unit(h_out + math.pi / 2) * side
                    ro = self.roads[out.road].spec
                    base, dirn, d0 = head, n, ro.lane_width / 2 + ro.shoulder + 1.1
                else:
                    u = unit(h_in)
                    p_end = lane.pts[-1]
                    t_exit = _ray_poly_exit(p_end + u * 0.1, u, J.road_poly)
                    head = p_end + u * (t_exit + 1.6)
                    base, dirn, d0 = head, u, 0.35
                # push the pole outwards until it stands clear of every drivable surface
                ring = np.array([[0.6, 0], [-0.6, 0], [0, 0.6], [0, -0.6], [0, 0]])
                d = d0
                while d < d0 + 6.0 and np.any(self.surface(base + dirn * d + ring) == 1):
                    d += 0.25
                pole = base + dirn * d
                if np.any(self.surface(pole + ring) == 1):
                    # dense corner: search the neighbourhood for the closest free spot
                    target = base + dirn * d0
                    g = np.arange(-8.0, 8.01, 0.5)
                    cand = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2) + target
                    cand = cand[np.argsort(np.hypot(*(cand - target).T))]
                    for c in cand:
                        if not np.any(self.surface(c + ring) == 1):
                            pole = c
                            break
                self.signal_heads.append({
                    "junction": J.id, "phase": lane.signal[1], "lane": lane.id,
                    "head": head, "pole": pole, "yaw": h_in + math.pi, "z": 5.4,
                    **({"arrow": True} if any(self.lanes[lid].arrow for lid in arm["ins"]) else {}),
                })

    def _make_stop_sign_posts(self):
        """止まれ signs (Town.from_graph): a red inverted triangle on a post at the curb side of every approach with a
        stop line (Lane.stop_sign_s), level with the line, pushed outwards until it stands clear of the drivable
        surface. No random draws: the trees and buildings after it come out as before."""
        side = 1.0 if self.cfg.left_hand_traffic else -1.0
        ring = np.array([[0.35, 0], [-0.35, 0], [0, 0.35], [0, -0.35], [0, 0]])
        self.stop_sign_posts = []
        for lane in self.lanes:
            if lane.stop_sign_s is None:
                continue
            rs = self.roads[lane.road].spec
            p = lane.poly.interp(lane.stop_sign_s)
            h = float(lane.poly.heading(lane.stop_sign_s))
            n = unit(h + math.pi / 2) * side                  # towards the curb
            d = rs.lane_width / 2 + 0.7
            while d < rs.lane_width / 2 + 5.0 and np.any(self.surface(p + n * d + ring) == 1):
                d += 0.25
            self.stop_sign_posts.append({"lane": lane.id, "pole": p + n * d, "yaw": h + math.pi, "z": 2.1})

    def _make_buildings_and_trees(self, buildings=None):
        """Procedural buildings along the roads (or the given boxes {x, y, yaw, l, w, h}, minus those over a road or
        sidewalk) and trees along the sidewalks."""
        cfg, rng = self.cfg, self.rng
        R = Raster(self.bbox, 0.5)
        blocked = np.zeros((R.H, R.W), np.uint8)
        for road in self.roads:
            R.fill(blocked, self.road_polygon(road, road.walk_outer + 0.8), 1)
        for J in self.junctions:
            R.fill(blocked, J.walk_poly, 1)
            # enlarge junction area a bit
            c = J.pos
            R.fill(blocked, (J.walk_poly - c) * 1.15 + c, 1)
        for poly in self.conn_walk_polys:
            R.fill(blocked, poly, 1)
        for sh in self.signal_heads:
            p = sh["pole"]
            R.fill(blocked, box_corners(p[0], p[1], 0.0, 2.5, 2.5), 1)

        palette = np.array([
            [200, 210, 220], [170, 180, 190], [120, 140, 170], [140, 160, 200], [90, 110, 150],
            [185, 200, 215], [150, 150, 150], [110, 120, 130], [200, 190, 170], [160, 120, 100],
            [215, 225, 230], [100, 100, 115],
        ], dtype=float)  # BGR-ish, muted
        # building heights: (low, mid) cumulative probabilities; main roads are lined with taller buildings,
        # residential roads and alleys with houses
        tall = {"main": (0.35, 0.85), "residential": (0.85, 0.98), "alley": (0.9, 0.99)}
        if buildings is not None:
            for b in buildings:
                corners = box_corners(b["x"], b["y"], b["yaw"], b["l"], b["w"])
                test = np.zeros_like(blocked)
                R.fill(test, corners, 1)
                if np.any(test & blocked):
                    continue
                col = palette[rng.integers(len(palette))] * rng.uniform(0.85, 1.1)
                self.buildings.append({**{k: float(b[k]) for k in ("x", "y", "yaw", "l", "w", "h")},
                                       "color": np.clip(col, 0, 255)})
        for road in self.roads if buildings is None else ():
            wo = road.walk_outer
            p_low, p_mid = tall.get(road.kind, (0.68, 0.94))
            for sgn in (1.0, -1.0):
                s = float(rng.uniform(1.0, 6.0))
                while s < road.length - 4.0:
                    w = float(rng.uniform(8.0, 17.0))
                    gap = float(rng.uniform(1.0, 5.0))
                    if rng.random() < cfg.building_prob:
                        d = float(rng.uniform(8.0, 17.0))
                        setback = float(rng.uniform(1.0, 4.5))
                        sc = min(s + w / 2, road.length)
                        p = road.poly.interp(sc)
                        h = float(road.poly.heading(sc))
                        n = unit(h + math.pi / 2) * sgn
                        center = p + n * (wo + setback + d / 2)
                        corners = box_corners(center[0], center[1], h, w, d)
                        test = np.zeros_like(blocked)
                        R.fill(test, corners, 1)
                        if not np.any(test & blocked):
                            r = rng.random()
                            if r < p_low:
                                height = rng.uniform(5.0, 13.0)
                            elif r < p_mid:
                                height = rng.uniform(13.0, 26.0)
                            else:
                                height = rng.uniform(26.0, 42.0)
                            col = palette[rng.integers(len(palette))] * rng.uniform(0.85, 1.1)
                            self.buildings.append({
                                "x": float(center[0]), "y": float(center[1]), "yaw": h,
                                "l": w, "w": d, "h": float(height), "color": np.clip(col, 0, 255),
                            })
                            R.fill(blocked, box_corners(center[0], center[1], h, w + 1.0, d + 1.0), 1)
                    s += w + gap
        # trees along the outer edge of sidewalks
        for road in self.roads:
            if road.spec.sidewalk <= 0:
                continue
            wo = road.walk_outer
            for sgn in (1.0, -1.0):
                s = float(rng.uniform(6.0, 14.0))
                while s < road.length - 6.0:
                    if rng.random() < cfg.tree_prob:
                        p = road.poly.interp(s)
                        h = float(road.poly.heading(s))
                        n = unit(h + math.pi / 2) * sgn
                        pos = p + n * (wo - 0.55)
                        g = rng.uniform(0.75, 1.15)
                        tree = {
                            "x": float(pos[0]), "y": float(pos[1]),
                            "trunk_h": float(rng.uniform(1.9, 2.8)),
                            "r": float(rng.uniform(1.2, 2.0)),
                            "ch": float(rng.uniform(2.2, 3.6)),
                            "color": np.array([40 * g, 125 * g, 60 * g]) * rng.uniform(0.8, 1.2, 3),
                        }
                        if not any(math.hypot(*(pos - sp["pole"])) < 1.5 for sp in self.stop_sign_posts) and \
                                not (self.ramps and self.on_ramp(pos, 1.5)[0]):
                            self.trees.append(tree)
                    s += float(rng.uniform(9.0, 16.0))

    def building_edges(self):
        """The buildings' outlines for line-of-sight tests: segments (4B, 2, 2), building centres (B, 2) and radii (B,)
        (for a quick distance cut; the edges of building i are rows 4i..4i+3). Built on first use."""
        if self._building_edges is None:
            b = self.buildings
            c = box_corners(np.array([x["x"] for x in b]), np.array([x["y"] for x in b]), np.array([x["yaw"] for x in b]),
                            np.array([x["l"] for x in b]), np.array([x["w"] for x in b])).reshape(-1, 4, 2)
            edges = np.stack([c, np.roll(c, -1, axis=1)], axis=2).reshape(-1, 2, 2)
            centre = c.mean(axis=1)
            self._building_edges = (edges, centre, np.linalg.norm(c - centre[:, None], axis=2).max(axis=1)
                                    if len(b) else np.zeros(0))
        return self._building_edges

    def _make_guardrails(self):
        """Guardrails along the roads whose RoadSpec has one: a line GUARDRAIL_OFFSET outside the road surface on
        that side, over the road's length between its junctions (cut back by the junction radius)."""
        for road in self.roads:
            g = road.spec.guardrail
            for sp in road.spec.guardrail_spans:            # stretches only (Town.from_graph roads)
                trim = getattr(road, "s_trim", 0.0)
                a, b = max(sp["s0"] - trim, 0.0), min(sp["s1"] - trim, road.length)
                if b - a < GUARDRAIL_DS:
                    continue
                sgn = 1.0 if sp["side"] == "left" else -1.0
                sub = road.poly.interp(np.linspace(a, b, max(2, int(math.ceil((b - a) / 0.5)) + 1)))
                pts = resample(offset_polyline(sub, sgn * (road.half_width + GUARDRAIL_OFFSET)), GUARDRAIL_DS)
                beam = sp.get("beam") or road.spec.guardrail_beam
                self.guardrails.append({"road": road.id, "side": sgn, "pts": pts, **({"beam": tuple(beam)} if beam else {})})
            if g is None:
                continue
            for sgn in ((1.0, -1.0) if g == "both" else (1.0,) if g == "left" else (-1.0,)):
                pts = resample(offset_polyline(road.center, sgn * (road.half_width + GUARDRAIL_OFFSET)), GUARDRAIL_DS)
                self.guardrails.append({"road": road.id, "side": sgn, "pts": pts,
                                        **({"beam": road.spec.guardrail_beam} if road.spec.guardrail_beam else {})})

    def _finalize_static(self):
        """Arrays of static collision boxes: (x, y, yaw, l, w) (guardrails: one per GUARDRAIL_DS panel)."""
        boxes = []
        for gr in self.guardrails:
            p = gr["pts"]
            for a, b in zip(p[:-1], p[1:]):
                d = b - a
                boxes.append(((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, math.atan2(d[1], d[0]), math.hypot(*d), 0.2))
        for b in self.buildings:
            boxes.append((b["x"], b["y"], b["yaw"], b["l"], b["w"]))
        for t in self.trees:
            boxes.append((t["x"], t["y"], 0.0, 0.45, 0.45))
        for sh in self.signal_heads:
            boxes.append((sh["pole"][0], sh["pole"][1], 0.0, 0.4, 0.4))
        self.static_boxes = np.array(boxes, float).reshape(-1, 5)
        self.static_corners = box_corners(self.static_boxes[:, 0], self.static_boxes[:, 1], self.static_boxes[:, 2],
                                          self.static_boxes[:, 3], self.static_boxes[:, 4])
        self.road_lanes = [l.id for l in self.lanes if l.kind == "road"]
        # paths for pedestrians: (road id, side) -> polyline, on the sidewalk or in the 路側帯 (in_road; lat: scale
        # of the lateral spread around it). Alleys have none.
        self.walkways = []
        for road in self.roads:
            ww = road.spec.walkway()
            if ww is None:
                continue
            off, lat, in_road = ww
            for sgn in (1.0, -1.0):
                pts = offset_polyline(road.center, sgn * off)
                self.walkways.append({"road": road.id, "side": sgn, "poly": Polyline(pts), "lat": lat,
                                      "in_road": in_road})
        if self.ramps:
            self._walkways_round_ramps()
        self._make_ped_crossings()
        self.in_road_walkways = any(w["in_road"] for w in self.walkways)
        self.narrow_lanes = any(self.lanes[l].width < NARROW_LANE for l in self.road_lanes)
        # road lanes trucks may use: wide lanes from which wide lanes go on (prune dead ends of the wide network)
        self.truck_lanes = None
        if self.narrow_lanes:
            ok = {l for l in self.road_lanes if self.lanes[l].width >= NARROW_LANE}
            changed = True
            while changed:
                changed = False
                for l in sorted(ok):
                    if not any(self.lanes[c].succ[0] in ok for c in self.lanes[l].succ):
                        ok.discard(l)
                        changed = True
            self.truck_lanes = ok or None
        self.speed_varies = len({l.speed_limit for l in self.lanes}) > 1

    def _make_ped_crossings(self):
        """The zebras people can cross on (TrafficConfig.crosswalks): every road end at a two-phase signalised junction
        (the zebras of _make_markings) with a walkway on both sides that comes to the zebra (not one moved away by a
        ramp). Each: {junction, road, end, phase (the signal phase whose cars run along the zebra: its pedestrian
        green), pts (the two kerb points: walkway side +1, side -1), dir (unit, from pts[0] to pts[1]), width
        (between them), ww (the two walkway indices), ww_s (the zebra's s on each), away (walking direction on each
        walkway that leaves the junction)}. lane_crossings: lane id -> [(crossing, s0, s1, u0, u1)]: the lane's
        stretch [s0, s1] over the zebra, and the stretch [u0, u1] of the zebra (from pts[0]) its car covers (lane
        width + 0.3 m each side). Reads only the finished geometry (no random draws): towns are the same with or
        without it."""
        by_side = {}
        for i, w in enumerate(self.walkways):
            by_side.setdefault((w["road"], w["side"]), []).append(i)
        for road in self.roads:
            rs = road.spec
            for end, jid in (("a", road.a), ("b", road.b)):
                J = self.junctions[jid]
                if not J.signalized or J.groups is None or J.phases != (3 if J.scramble else 2):
                    continue
                k = next((k for k, a in enumerate(J.arms) if a["road"] == road.id and a["end"] == end), None)
                if k is None:
                    continue
                s_mid = ZEBRA_MID if end == "a" else road.length - ZEBRA_MID
                if not ZEBRA_HALF < s_mid < road.length - ZEBRA_HALF:
                    continue
                c = np.array(road.poly.interp1(s_mid))
                h = road.poly.heading1(s_mid)
                n = np.array([-math.sin(h), math.cos(h)])
                ww = rs.walkway()
                if ww is None:
                    continue
                # the kerb points: where the walkway meets the zebra; on roads without a sidewalk (walkways in the
                # 路側帯) just off the carriageway (ZEBRA_KERB), so that the people waiting there stand clear of the
                # cars turning in and out
                kerb = max(ww[0], rs.half_width + ZEBRA_KERB)
                t = np.array([math.cos(h), math.sin(h)])
                ends = []
                for sgn in (1.0, -1.0):
                    best = None
                    for i in by_side.get((road.id, sgn), []):
                        w = self.walkways[i]
                        ws, _ = w["poly"].project(c + n * sgn * ww[0])
                        p = np.array(w["poly"].interp1(ws))
                        miss = float(np.hypot(*(p - (c + n * sgn * ww[0]))))
                        if miss < 0.5 and abs(float((p - c) @ t)) < 0.5 and (best is None or miss < best[2]):
                            best = (i, ws, miss, p if kerb == ww[0] else c + n * sgn * kerb)
                    if best is None:
                        break
                    ends.append(best)
                if len(ends) < 2:
                    continue
                p0, p1 = ends[0][3], ends[1][3]
                width = float(np.hypot(*(p1 - p0)))
                d = (p1 - p0) / width
                ci = len(self.ped_crossings)
                towards_end = 1.0 if end == "b" else -1.0
                self.ped_crossings.append({"junction": J.id, "road": road.id, "end": end, "arm": k,
                                           "phase": 2 if J.scramble else 1 - J.groups[k],
                                           "pts": (p0, p1), "dir": d, "width": width,
                                           "ww": (ends[0][0], ends[1][0]), "ww_s": (ends[0][1], ends[1][1]),
                                           "away": (-towards_end, -towards_end)})
                for lid in list(road.lanes_ab) + list(road.lanes_ba) + list(road.pockets):
                    lane = self.lanes[lid]
                    sx, _ = lane.poly.project(c)
                    q = np.array(lane.poly.interp1(sx))
                    u = float((q - p0) @ d)
                    half = lane.width / 2 + 0.3
                    self.lane_crossings.setdefault(lid, []).append(
                        (ci, float(sx - ZEBRA_HALF), float(sx + ZEBRA_HALF), u - half, u + half))
        for J in self.junctions:
            if J.scramble:
                self._make_diagonals(J)
        # zebras without signals along a road (Town.from_graph zebras), after the others (whose indices stay): no
        # junction, arm or phase (-1); pos: the middle of the zebra; away: people walk on either way
        for rid, zs in self.zebras:
            road = self.roads[rid]
            rs = road.spec
            ww = rs.walkway()
            if ww is None:
                continue
            c = np.array(road.poly.interp1(zs))
            h = road.poly.heading1(zs)
            n, t = np.array([-math.sin(h), math.cos(h)]), np.array([math.cos(h), math.sin(h)])
            kerb = max(ww[0], rs.half_width + ZEBRA_KERB)
            ends = []
            for sgn in (1.0, -1.0):
                best = None
                for i in by_side.get((road.id, sgn), []):
                    w = self.walkways[i]
                    ws, _ = w["poly"].project(c + n * sgn * ww[0])
                    p = np.array(w["poly"].interp1(ws))
                    miss = float(np.hypot(*(p - (c + n * sgn * ww[0]))))
                    if miss < 0.5 and abs(float((p - c) @ t)) < 0.5 and (best is None or miss < best[2]):
                        best = (i, ws, miss, p if kerb == ww[0] else c + n * sgn * kerb)
                if best is None:
                    break
                ends.append(best)
            if len(ends) < 2:
                continue
            p0, p1 = ends[0][3], ends[1][3]
            width = float(np.hypot(*(p1 - p0)))
            d = (p1 - p0) / width
            ci = len(self.ped_crossings)
            self.ped_crossings.append({"junction": -1, "road": road.id, "end": None, "arm": -1, "phase": -1,
                                       "unsignalized": True, "pos": c, "pts": (p0, p1), "dir": d, "width": width,
                                       "ww": (ends[0][0], ends[1][0]), "ww_s": (ends[0][1], ends[1][1]),
                                       "away": (1.0, 1.0)})
            for lid in list(road.lanes_ab) + list(road.lanes_ba):
                lane = self.lanes[lid]
                sx, _ = lane.poly.project(c)
                q = np.array(lane.poly.interp1(sx))
                u = float((q - p0) @ d)
                half = lane.width / 2 + 0.3
                self.lane_crossings.setdefault(lid, []).append(
                    (ci, float(sx - ZEBRA_HALF), float(sx + ZEBRA_HALF), u - half, u + half))

    def _make_diagonals(self, J):
        """The two diagonal zebras of scramble junction J (with all four of its zebras): from the corner between arms
        k and k + 1 (arm k's kerb point there) to the opposite corner (arm k + 2's), k = 0, 1. Like the others in
        Town.ped_crossings (diagonal: True, no road or lane stretches: cars are all red while people may cross them;
        someone still on one when a car's green comes is in its corridor). Painted with stripes across the way over
        where it runs inside the junction circle (Town.crosswalks)."""
        zs = {c["arm"]: ci for ci, c in enumerate(self.ped_crossings)
              if c["junction"] == J.id and not c.get("diagonal")}
        if len(zs) != 4:
            return
        corners = []
        for k in range(4):
            a, b = self.ped_crossings[zs[k]], self.ped_crossings[zs[(k + 1) % 4]]
            sa, _ = min(((i, j) for i in (0, 1) for j in (0, 1)),
                        key=lambda p: float(np.hypot(*(a["pts"][p[0]] - b["pts"][p[1]]))))
            corners.append((zs[k], sa))
        for k in (0, 1):
            (ia, sa), (ic, sc) = corners[k], corners[k + 2]
            A, C = self.ped_crossings[ia], self.ped_crossings[ic]
            p0, p1 = A["pts"][sa], C["pts"][sc]
            width = float(np.hypot(*(p1 - p0)))
            d = (p1 - p0) / width
            self.ped_crossings.append({"junction": J.id, "road": None, "end": None, "arm": None, "diagonal": True,
                                       "phase": 2, "pts": (p0, p1), "dir": d, "width": width,
                                       "ww": (A["ww"][sa], C["ww"][sc]), "ww_s": (A["ww_s"][sa], C["ww_s"][sc]),
                                       "away": (A["away"][sa], C["away"][sc])})
            e = np.array([-d[1], d[0]])
            for t in np.arange(0.45, width, 0.9):
                m = p0 + d * t
                if np.hypot(*(m - J.pos)) < J.radius - 0.5:
                    self.crosswalks.append(np.array([m + e * ZEBRA_HALF - d * 0.225, m + e * ZEBRA_HALF + d * 0.225,
                                                     m - e * ZEBRA_HALF + d * 0.225, m - e * ZEBRA_HALF - d * 0.225]))

    def _walkways_round_ramps(self):
        """The sidewalk paths beside a ramp move out to its far side (the ramp's own sidewalk). Where a path would
        come back to the corner across the ramp it is cut instead: the people on the corner island and those on the
        ramp's far side each walk their own piece (and turn at its ends), nobody walks across the ramp."""
        out = []
        for w in self.walkways:
            road = self.roads[w["road"]]
            pts = w["poly"].pts.copy()
            on = self.on_ramp(pts, 0.6)
            if not on.any():
                out.append(w)
                continue
            hc = headings_of(road.center)                  # (the path is the centre line offset: same points)
            n_all = np.stack([-np.sin(hc), np.cos(hc)], -1)
            keep = np.ones(len(pts), bool)
            for i in np.nonzero(on)[0]:
                n = n_all[min(i, len(n_all) - 1)] * w["side"]
                for t in np.arange(0.5, 9.01, 0.5):
                    q = pts[i] + n * t
                    if not self.on_ramp(q, 1.2)[0]:
                        pts[i] = q
                        break
                else:
                    keep[i] = False
            # pieces: no jumps (where the path came back across the ramp) and no stretch over a ramp
            mids = (pts[1:] + pts[:-1]) / 2
            cut = (np.hypot(*np.diff(pts, axis=0).T) > 1.5) | self.on_ramp(mids, 0.3) | ~keep[1:] | ~keep[:-1]
            start = 0
            for j in list(np.nonzero(cut)[0]) + [len(pts) - 1]:
                piece = pts[start:j + 1]
                if len(piece) >= 2 and keep[start] and np.hypot(*np.diff(piece, axis=0).T).sum() >= 5.0:
                    out.append({**w, "poly": Polyline(piece)})
                start = j + 1
        self.walkways = out

    # ------------------------------------------------------------------ queries
    def signal_state_for_lane(self, lane_id, t):
        lane = self.lanes[lane_id]
        if lane.signal is None:
            return TL_GREEN
        j, ph = lane.signal
        return self.junctions[j].signal_state(ph, t, lane.arrow)

    def total_lane_length(self):
        return sum(l.length for l in self.lanes if l.kind == "road")

    def summary(self):
        nsig = sum(J.signalized for J in self.junctions)
        who = f"seed={self.seed}" if self.name == str(self.seed) else f"{self.name}, seed={self.seed}"
        return (f"Town({who}) junctions={len(self.junctions)} (signalised {nsig}) "
                f"roads={len(self.roads)} lanes={len(self.lanes)} buildings={len(self.buildings)} "
                f"trees={len(self.trees)} size={self.bbox[2]-self.bbox[0]:.0f}x{self.bbox[3]-self.bbox[1]:.0f}m")
