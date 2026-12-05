"""What the car remembers of a map from one drive to the next (navigation P4b, docs/learned_map.md 5).

    mem = MapMemory("1010")
    learn_drive(town, m, random_route(town, rng, 1000.0), mem)     # any car's drive: roads, one-ways, offsets
    lm = LearnedNavMap(m, mem)                                     # the map with what is remembered put in
    nr = lm.plan(start, goal)                                      # planned on it (its bans too)
    env.reset(..., guide="fused", map_memory=mem)                  # KeiEnv: plans on it, and remembers the trip

MapMemory keeps, by place (town-frame positions and headings, not a map's node or arc numbers, so that it outlives the
map it was learnt on):

- offsets: the map's offset where it was measured (fusion.py: as the map has a point, less where it is), with its
  covariance (along a straight road it says little along it);
- bans: turns at a node of the map that the world does not have (an exit seen not there, fusion.py; or the world
  could not follow the map there, NavRoute.events, and makes the turn from none of the road's lanes: world_makes),
  as (the node, the heading in, the heading out);
- junctions: junctions the map does not know (fusion.py), with the heading of the road seen leaving there;
- roads: roads driven that the map does not have (the car off the map's roads for ROAD_MIN m or more), as their
  middle lines (by the ground seen across them, not the lane driven), with how often each way;
- two_way: one-way roads of the map driven the other way.

LearnedNavMap(m, mem) is map m (a RoadNavMap) with those put in: the roads (between the map's nodes nearest their ends;
one-way the way driven unless driven both ways), the one-ways driven the other way made two-way, the bans planned
without (plan, plan_map), and its geometry moved back by the offsets remembered (its `shift`: m's, less the offset
field: OFFSET_KERNEL wide, each offset weighed by its information, fading to none away from them). FusedGuidance on it
starts with the junctions remembered (fusion.FusedGuidance memory=).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, replace

import numpy as np

from .geometry import Polyline
from .navigation import LanePos
from .navmap import MapEdge, RoadNavMap

OFFSET_CELL = 10.0       # m: offsets are kept one per cell this size (later ones averaged in)
OFFSET_KERNEL = 40.0     # m: an offset counts over about this far
OFFSET_PRIOR = 10.0      # m: ... against a prior of no offset this uncertain (away from all of them: none)
BAN_SAME = 10.0          # m, rad: two bans at the same node, turns within ~25 degrees, are one
JUNCTION_SAME = 8.0      # m: two junctions this close are one
ROAD_MIN = 25.0          # m: a stretch off the map's roads this long is a road the map does not have
ROAD_OFF = 3.0           # m: ... off them by more than this (beyond their half width)
ROAD_BESIDE = 8.0        # m: ... not most of its middle half this close to one of the map's roads (the map off there)
ROAD_SNAP = 25.0         # m: its ends join the map's nodes this close to them
ROAD_SAME = 12.0         # m: two roads whose ends are this close are one
AGAINST_MIN = 10.0       # m: a one-way of the map driven the other way this far
CENTRE_SCAN = 8.0        # m: a road driven is put in at its middle, where the ground seen across it stops being road
CENTRE_WIN = 10          # ... (within this far each way of the car), smoothed over this many points (m) each way
CHECK_BACK = 40.0        # m: a turn the world could not follow is checked from this far back on the road in ...
CHECK_ON = 25.0          # m: ... to this far along the road out
CHECK_LONGER = 1.3       # ... and the world makes it if it gets there within this many times the map's way + CHECK_ADD
CHECK_ADD = 15.0


def _wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


@dataclass
class MapMemory:
    """What is remembered of a town's map (module docstring). Lists of plain numbers, so it is JSON as it is."""
    town: str = ""
    offsets: list = field(default_factory=list)      # [x, y, dx, dy, pxx, pxy, pyy, n]
    bans: list = field(default_factory=list)         # [x, y, h_in, h_out]
    junctions: list = field(default_factory=list)    # [x, y, r, h_branch]
    roads: list = field(default_factory=list)        # {"pts": [[x, y], ...], "fwd": n, "back": n}
    two_way: list = field(default_factory=list)      # [xa, ya, xb, yb]
    version: int = 0

    # ------------------------------------------------------------ files
    def save(self, path):
        with open(path, "w") as f:
            json.dump({k: getattr(self, k) for k in ("town", "offsets", "bans", "junctions", "roads", "two_way")}, f)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls(**json.load(f))

    def summary(self):
        return {"offsets": len(self.offsets), "bans": len(self.bans), "junctions": len(self.junctions),
                "roads": len(self.roads), "two_way": len(self.two_way)}

    # ------------------------------------------------------------ adding
    def add_offset(self, xy, o, P):
        """The map's offset o (2,) with covariance P (2, 2) measured at xy: averaged (by information) into the one
        kept for its OFFSET_CELL cell."""
        key = (int(math.floor(xy[0] / OFFSET_CELL)), int(math.floor(xy[1] / OFFSET_CELL)))
        I_new = np.linalg.inv(np.asarray(P, float) + np.eye(2) * 1e-4)
        for rec in self.offsets:
            if (int(math.floor(rec[0] / OFFSET_CELL)), int(math.floor(rec[1] / OFFSET_CELL))) == key:
                P_old = np.array([[rec[4], rec[5]], [rec[5], rec[6]]])
                I_old = np.linalg.inv(P_old)
                P_sum = np.linalg.inv(I_old + I_new)
                o_sum = P_sum @ (I_old @ np.array(rec[2:4]) + I_new @ np.asarray(o, float))
                rec[2:8] = [float(o_sum[0]), float(o_sum[1]), float(P_sum[0, 0]), float(P_sum[0, 1]),
                            float(P_sum[1, 1]), rec[7] + 1]
                self.version += 1
                return
        P = np.asarray(P, float)
        self.offsets.append([float(xy[0]), float(xy[1]), float(o[0]), float(o[1]), float(P[0, 0]), float(P[0, 1]),
                             float(P[1, 1]), 1])
        self.version += 1

    def add_ban(self, m, ban):
        """A turn ban (arc in, node, arc out) of map m, kept as (the node's place, heading in, heading out)."""
        if not isinstance(ban, tuple):
            return
        a, n, b = ban
        x, y = m.node_xy[n]
        h_in, h_out = float(m._h_in[a]), float(m._h_out[b])
        for rec in self.bans:
            if math.hypot(rec[0] - x, rec[1] - y) < BAN_SAME and abs(_wrap(rec[2] - h_in)) < 0.45 \
                    and abs(_wrap(rec[3] - h_out)) < 0.45:
                return
        self.bans.append([float(x), float(y), h_in, h_out])
        self.version += 1

    def add_junction(self, x, y, r, h_branch):
        for rec in self.junctions:
            if math.hypot(rec[0] - x, rec[1] - y) < JUNCTION_SAME:
                return
        self.junctions.append([float(x), float(y), float(r), float(h_branch)])
        self.version += 1

    def add_road(self, pts):
        """A road driven (town frame, in the order driven) that the map does not have."""
        pts = np.asarray(pts, float)
        a, b = pts[0], pts[-1]
        for rec in self.roads:
            p = np.asarray(rec["pts"])
            if np.hypot(*(p[0] - a)) < ROAD_SAME and np.hypot(*(p[-1] - b)) < ROAD_SAME:
                rec["fwd"] += 1
                self.version += 1
                return
            if np.hypot(*(p[0] - b)) < ROAD_SAME and np.hypot(*(p[-1] - a)) < ROAD_SAME:
                rec["back"] += 1
                self.version += 1
                return
        P = Polyline(pts)
        q = P.interp(np.append(np.arange(0.0, P.length, 4.0), P.length))
        self.roads.append({"pts": np.round(q, 2).tolist(), "fwd": 1, "back": 0})
        self.version += 1

    def add_two_way(self, xa, ya, xb, yb):
        for rec in self.two_way:
            if (math.hypot(rec[0] - xa, rec[1] - ya) < 3.0 and math.hypot(rec[2] - xb, rec[3] - yb) < 3.0) or \
                    (math.hypot(rec[0] - xb, rec[1] - yb) < 3.0 and math.hypot(rec[2] - xa, rec[3] - ya) < 3.0):
                return
        self.two_way.append([float(xa), float(ya), float(xb), float(yb)])
        self.version += 1

    # ------------------------------------------------------------ the offset field
    def offset_field(self):
        """f(points (..., 2)) -> the remembered offset there (..., 2): the offsets near, weighed by their information
        and a Gaussian of OFFSET_KERNEL, against a prior of none (OFFSET_PRIOR); None without any."""
        if not self.offsets:
            return None
        A = np.asarray(self.offsets, float)
        X, O = A[:, 0:2], A[:, 2:4]
        Pm = np.stack([np.stack([A[:, 4], A[:, 5]], -1), np.stack([A[:, 5], A[:, 6]], -1)], -2)
        Im = np.linalg.inv(Pm + np.eye(2) * 1e-4)                    # (M, 2, 2)
        Io = np.einsum("mij,mj->mi", Im, O)                           # (M, 2)
        I0 = np.eye(2) / OFFSET_PRIOR ** 2

        def f(p):
            p = np.asarray(p, float)
            flat = p.reshape(-1, 2)
            out = np.zeros_like(flat)
            for i0 in range(0, len(flat), 2048):
                q = flat[i0:i0 + 2048]
                w = np.exp(-((q[:, None, :] - X[None]) ** 2).sum(-1) / (2.0 * OFFSET_KERNEL ** 2))   # (N, M)
                I = np.einsum("nm,mij->nij", w, Im) + I0
                b = w @ Io
                out[i0:i0 + 2048] = np.linalg.solve(I, b[..., None])[..., 0]
            return out.reshape(p.shape)
        return f

    # ------------------------------------------------------------ from a trip
    def absorb(self, m, state=None, nav=None, s_reached=None):
        """What a trip on map m found: the fusion's state (fusion.FusionState: its bans, junctions, offsets) and the
        mismatches with the world its NavRoute met (nav.events up to route arc length s_reached: the car got there)."""
        field_ = getattr(m, "field", None)      # a LearnedNavMap's: the trip measured the offset left over
        if state is not None:
            for ban in state.bans:
                self.add_ban(m, ban)
            for x, y, r, hits, h in state.junctions.values():
                if hits >= 2:
                    self.add_junction(x, y, r, h)
            for xy, o, P in state.samples:
                self.add_offset(xy, np.asarray(o) + (field_(np.asarray(xy, float)) if field_ is not None else 0.0), P)
        if nav is not None:
            switch = list(getattr(nav, "map_switch", []))
            for k, e in enumerate(getattr(nav, "events", [])):
                ban = e.get("ban")
                if s_reached is None or (k + 1 < len(switch) and s_reached >= switch[k + 1]):
                    if isinstance(ban, tuple) and not world_makes(m, ban):
                        self.add_ban(m, ban)


def world_makes(m, ban):
    """Whether the town's lanes make map m's turn ban = (arc in, node, arc out) at all: from the road in, CHECK_BACK m
    before the node (from its nearest lane that way, room for the lane changes), to CHECK_ON m along the road out,
    the way it goes, within CHECK_LONGER times the map's way + CHECK_ADD. The world could not follow the map there
    from the lane the car was in (P1's Matcher), which may be only that lane's: the car in the wrong lane, too late to
    change, has not found the map wrong. False when the start or the end is off the town's lanes."""
    a, n, b = ban
    Pa, Pb = m.arc_poly[a], m.arc_poly[b]
    sa, sb = max(0.0, Pa.length - CHECK_BACK), min(Pb.length, CHECK_ON)
    p0, g = np.asarray(Pa.interp(sa), float), np.asarray(Pb.interp(sb), float)
    if m.shift is not None:                     # (the map's geometry is off the town's by its shift)
        p0, g = p0 - m.shift(p0), g - m.shift(g)
    near = m.world.snap(p0, heading=float(Pa.heading(sa)), max_dist=10.0)
    if not near or not m.world.snap(g, max_dist=10.0):
        return False
    nr = m.world.plan(near[0][1], tuple(g), ahead=0.0)
    if nr is None:
        return False
    r = nr.route
    turn_out = abs(_wrap(float(r.poly.heading(r.s_end)) - float(Pb.heading(sb))))
    return turn_out < 0.45 and r.s_end - r.s_start <= CHECK_LONGER * ((Pa.length - sa) + sb) + CHECK_ADD


class LearnedNavMap(RoadNavMap):
    """Map `m` with MapMemory `mem` put in (module docstring)."""

    def __init__(self, m: RoadNavMap, mem: MapMemory):
        self.prior, self.mem = m, mem
        edges = list(m.edges)
        nodes_own = {n: np.asarray(xy, float) for n, xy in m.node_xy.items()}
        field_ = mem.offset_field()
        prior_shift = m.shift

        def as_map(p):
            p = np.asarray(p, float)
            return p + prior_shift(p) if prior_shift is not None else p

        def corrected(p):                       # where the map (with what is remembered) has a point
            q = as_map(p)
            return q - field_(p) if field_ is not None else q

        # one-ways driven the other way: two-way
        self.two_way_made = 0
        for xa, ya, xb, yb in mem.two_way:
            for k, e in enumerate(edges):
                if not e.oneway:
                    continue
                pa, pb = nodes_own[e.a], nodes_own[e.b]
                if (np.hypot(*(pa - (xa, ya))) < 3.0 and np.hypot(*(pb - (xb, yb))) < 3.0) or \
                        (np.hypot(*(pa - (xb, yb))) < 3.0 and np.hypot(*(pb - (xa, ya))) < 3.0):
                    edges[k] = replace(e, oneway=False)
                    self.two_way_made += 1
        # roads driven that the map does not have: between its nodes nearest their ends
        node_ids = list(nodes_own)
        node_seen = np.array([corrected(nodes_own[n]) for n in node_ids]) if node_ids else np.zeros((0, 2))
        linked = {frozenset((e.a, e.b)) for e in edges}
        speeds = [e.speed for e in edges]
        kinds = [e.kind for e in edges]
        self.roads_added = 0
        for k, rec in enumerate(mem.roads):
            pts = np.asarray(rec["pts"], float)
            if len(pts) < 2 or not len(node_ids):
                continue
            da = np.hypot(*(node_seen - pts[0]).T)
            db = np.hypot(*(node_seen - pts[-1]).T)
            ia, ib = int(np.argmin(da)), int(np.argmin(db))
            if da[ia] > ROAD_SNAP or db[ib] > ROAD_SNAP or ia == ib:
                continue
            a, b = node_ids[ia], node_ids[ib]
            if frozenset((a, b)) in linked:
                continue
            fwd, back = rec["fwd"] > 0, rec["back"] > 0
            if back and not fwd:
                a, b, pts = b, a, pts[::-1]
            # the road's line in the map's own geometry (where, with the map's shift less the offsets remembered,
            # it comes out where it was driven): its ends at the map's nodes, its middle where it was driven
            inner = pts[1:-1]
            if len(inner):
                inner = inner - (prior_shift(inner) if prior_shift is not None else 0.0) \
                    + (field_(inner) if field_ is not None else 0.0)
            own = np.vstack([nodes_own[a], inner, nodes_own[b]]) if len(inner) else np.vstack([nodes_own[a],
                                                                                              nodes_own[b]])
            edges.append(MapEdge(a, b, own, max(set(kinds), key=kinds.count) if kinds else "street", f"learned{k}",
                                 not (fwd and back), float(np.median(speeds)) if speeds else 10.0))
            linked.add(frozenset((a, b)))
            self.roads_added += 1
        super().__init__(m.town, edges, m.node_xy, m.signals, m.node_r, m.turn_label, world=m.world)
        self.source = m.source
        self.no_turn, self.only_turn = m.no_turn, m.only_turn
        self.restrictions, self.skipped = m.restrictions, m.skipped
        self.error, self.base, self.seed, self.changed, self.errors_made = None, None, m.seed, set(), m.errors_made
        self.field = field_                     # the offsets remembered (MapMemory.offset_field), or None
        if field_ is not None:
            self.shift = (lambda p: (prior_shift(p) if prior_shift is not None else 0.0) - field_(p))
        else:
            self.shift = prior_shift
        # the bans, on this map's arcs
        self.memory_bans = set()
        for x, y, h_in, h_out in mem.bans:
            n = min(self.node_xy, key=lambda q: math.hypot(self.node_xy[q][0] - x, self.node_xy[q][1] - y),
                    default=None)
            if n is None or math.hypot(self.node_xy[n][0] - x, self.node_xy[n][1] - y) > 3.0:
                continue
            ins = [a for a in range(self.n_arcs) if self.arc_to[a] == n and abs(_wrap(self._h_in[a] - h_in)) < 0.45]
            outs = [b for b in self.out[n] if abs(_wrap(self._h_out[b] - h_out)) < 0.45]
            for a in ins:
                for b in outs:
                    self.memory_bans.add((a, n, b))

    def for_trip(self, start, goal):
        return self

    def plan_map(self, start, goal, bans=(), ahead=None):
        from .navigation import MIN_AHEAD
        return super().plan_map(start, goal, set(bans) | self.memory_bans, MIN_AHEAD if ahead is None else ahead)

    def plan(self, start, goal, ahead=None, bans=()):
        from .navigation import MIN_AHEAD
        return super().plan(start, goal, MIN_AHEAD if ahead is None else ahead, set(bans) | self.memory_bans)


def learn_drive(town, m, route, mem, step=1.0, local_map=None):
    """A drive along Route `route` (on the town's lanes: any car's, wherever it went) on map m, remembered in `mem`:
    the roads it drove that m does not have (off m's roads by more than ROAD_OFF for ROAD_MIN m or more, placed by the
    map's offset as last known across the road: off its roads there is nothing to measure it by; not running along
    one of them, ROAD_BESIDE; put in at their middle, by the ground seen across them, CENTRE_SCAN), the one-ways of m
    it drove the other way (AGAINST_MIN m), and m's offset where it was measured (as fusion.FusedGuidance measures it,
    with an oracle LocalMap by default; but never forgotten, fusion.fuse_offset refit=False: in nav's shift10 the
    fleet's forgets made the offsets kept a little worse and one trip's target point 71 m off, docs/learned_map.md
    4.1). Returns what it added: {"roads", "two_way", "offsets"}."""
    import cv2
    from .fusion import CONF_ACROSS, OffsetFilter, fuse_offset, map_raster
    from .localmap import ROAD, UNSEEN, OracleLocalMap, cell_of, ground_raster
    lm = local_map if local_map is not None else OracleLocalMap(town)
    lm.reset()
    R, _ = ground_raster(town)
    mask = map_raster(m)
    k = int(math.ceil(ROAD_OFF / R.res))
    near = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))) > 0
    field_ = getattr(m, "field", None)
    filt, last, o_known = OffsetFilter(), None, None
    before = {"roads": len(mem.roads), "two_way": len(mem.two_way), "offsets": len(mem.offsets)}
    off, against = [], {}
    across = np.arange(R.res / 2, CENTRE_SCAN, R.res / 2)

    def middle(xy, yaw):
        """How far left of xy the road driven has its middle, by the ground seen across it (None: not seen)."""
        g = lm.grid((xy[0], xy[1], yaw), half=CENTRE_SCAN + 1.0)
        left = np.array([-math.sin(yaw), math.cos(yaw)])
        ends = []
        for side in (1.0, -1.0):
            c = g.at(xy + side * across[:, None] * left)
            k = np.flatnonzero(c != ROAD)
            if not len(k) or c[k[0]] == UNSEEN:     # (a junction across, or not seen)
                return None
            ends.append(across[k[0]])
        return (ends[0] - ends[1]) / 2.0

    def flush():
        pts = np.array([p for p, _, _ in off]) if off else np.zeros((0, 2))
        if len(pts) >= 2 and Polyline(pts).length >= ROAD_MIN:
            # its middle, not the lane driven (the map's roads are their middle lines)
            d = np.array([np.nan if x is None else x for _, _, x in off])
            if np.isfinite(d).any():
                whole = float(np.median(d[np.isfinite(d)]))
                win = [d[max(0, i - CENTRE_WIN): i + CENTRE_WIN + 1] for i in range(len(d))]
                d = np.array([float(np.median(w[np.isfinite(w)])) if np.isfinite(w).any() else whole for w in win])
                yaw = np.array([h for _, h, _ in off])
                pts = pts + d[:, None] * np.stack([-np.sin(yaw), np.cos(yaw)], -1)
            mid = pts[len(pts) // 4: len(pts) - len(pts) // 4]
            beside = np.mean([bool(m.snap(p, max_dist=ROAD_BESIDE)) for p in mid[::2]]) if len(mid) else 1.0
            if beside < 0.5:                  # (not one of the map's roads, a few metres off where its error changes)
                mem.add_road(pts)
        off.clear()

    for i, s in enumerate(np.arange(route.s_start, route.s_end, step)):
        xy = route.poly.interp(s)
        yaw = float(route.poly.heading(s))
        if last is not None:
            filt.predict(math.hypot(xy[0] - last[0], xy[1] - last[1]))
        last = xy
        if lm.observe((xy[0], xy[1], yaw)):
            if fuse_offset(filt, lm.grid((xy[0], xy[1], yaw)), mask, refit=False)[0]:
                if float(np.sqrt(np.linalg.eigvalsh(filt.P)[0])) < CONF_ACROSS:
                    mem.add_offset(xy, filt.x + (field_(xy) if field_ is not None else 0.0), filt.P)
        if float(np.sqrt(np.linalg.eigvalsh(filt.P)[0])) < CONF_ACROSS:
            o_known = filt.x.copy()           # (off the map's roads there is nothing to measure it by: keep it)
        if o_known is not None:
            r, c = (int(v) for v in cell_of(R, xy + o_known))
            on = 0 <= r < near.shape[0] and 0 <= c < near.shape[1] and near[r, c]
            if on:
                flush()
            else:
                off.append((xy, yaw, middle(xy, yaw)))
        if i % 2 == 0:                        # driving one of the map's one-ways the other way?
            if not m.snap(xy, heading=yaw, max_dist=6.0):
                anyway = m.snap(xy, max_dist=6.0)
                if anyway:
                    _, a, sa = anyway[0]
                    if m.arc_rev[a] is None and abs(_wrap(float(m.arc_poly[a].heading(sa)) - yaw)) > 2.0:
                        e = m.arc_edge[a]
                        against[e] = against.get(e, 0.0) + 2.0 * step
    flush()
    for e, d in against.items():
        if d >= AGAINST_MIN:
            ed = m.edges[e]
            mem.add_two_way(*m.node_xy[ed.a], *m.node_xy[ed.b])
    return {k: (len(getattr(mem, k)) - v) for k, v in before.items()}


def trip_start(trip):
    """LanePos where a trip (navigation.trip_route's first) starts."""
    r = trip.route
    return LanePos(int(r.lanes[0]), float(r.s_start))
