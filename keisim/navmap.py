"""Road-level navigation maps, apart from the world's lanes (navigation P1, P2).

    from keisim.navmap import MapError, WorldRoadMap, perturbed
    m = WorldRoadMap(town)                                   # the town's own roads and junctions, as a map
    bad = perturbed(m, MapError.parse("drop=0.1,shift=5"))   # the same map with errors in it (P2)
    nr = bad.plan(start, goal)                               # planned on the map, followed on the town's lanes

A RoadNavMap is a map of roads: nodes (junctions and the points where roads meet) and edges between them, each with
its line, speed, one-way and 止まれ, plus signals and turn restrictions. It knows no lanes, lane changes, right-turn
lanes or ramps. Its maps:

- WorldRoadMap: the town's own roads (Town.roads, Town.junctions), every town. Planned on, it takes about the routes
  the town's lanes do (navigation.TownNavMap); the clean map the P2 errors are measured against.
- osm_navmap.OsmNavMap: a real town's OpenStreetMap data as it is (P1).
- perturbed(map, MapError): a map with errors in it (P2): a smooth error in its geometry (`shift`), roads missing
  (`drop`) and wrong one-ways (`oneway`).

RoadNavMap.plan_map is an A* search over the map's directed arcs, with the costs of navigation.NavCost (a turn, a
signal and a 止まれ at the map's junctions of 3+ arms). RoadNavMap.plan then follows that MapRoute on the world's lanes
(navigation.follow_map_route), junction by junction, taking the exit whose lane runs nearest the map path. Where no
exit fits, or the map path leaves the world's road (the road is not in the world), the map's turn there is banned and
the map route planned again from where the car would be (NavRoute.events), as a car finding the road missing would.
keisim/guidance.py gives a driving model its command and target point from those map routes (KeiEnv guide="map").
"""
from __future__ import annotations

import heapq
import math
import zlib
from collections import defaultdict
from dataclasses import dataclass, field, replace

import numpy as np

from .geometry import Polyline
from .navigation import (GOAL_SLACK, MIN_AHEAD, SNAP_MAX, START_HEADING, LanePos, Maneuver, NavCost, TownNavMap,
                         follow_map_route)
from .roadnet import turn_labels
from .route import LC_START_MARGIN, Route

HEAD_PROBE = 10.0         # m along an arc for its heading at a node
MAX_EVENTS = 20           # replans after a mismatch with the world, at most
BAN_AHEAD = 8.0           # m: a world lane ends about this far before the junction's middle (its stop line)
SNAP_HEADING_W = 0.2      # m per degree: a pose snaps to the arc of least distance + this x heading difference
NODE_R = 10.0             # m: a junction's radius on a map that does not know it (OSM): its exits this far from its
#                           middle (guidance.py puts the target point past them)
SHIFT_SCALE = 300.0       # m: MapError.shift varies over about this far (a map's error, as a GPS's, is much the same
#                           over a few blocks)
SHIFT_WAVES = 4           # waves of the shift field per axis (plus a constant offset)


def _wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


@dataclass
class MapEdge:
    """One road of a map between two nodes: its line from a to b (m, the town's frame), its class, the way (OSM) or
    road (the world) it is part of, one-way (only from a to b), speed (m/s), and a 止まれ before b (stop_ab) or
    before a (stop_ba)."""
    a: object
    b: object
    pts: np.ndarray
    kind: str
    way: object
    oneway: bool
    speed: float
    stop_ab: bool = False
    stop_ba: bool = False


@dataclass
class MapRoute:
    """A route on the map. pieces: [(arc, s from, s to)]; turns: [(arc in, node, arc out, turn, path s at the node)]
    at every node passed (turn None at the nodes of 2 edges); path: the map's line (Polyline); cost [s]; goal_xy:
    where the destination meets the map; decisions: [(path s at the node, turn, node radius)] at the nodes of 3+
    edges (the junctions a command is given for, keisim/guidance.py)."""
    pieces: list
    turns: list
    path: Polyline
    cost: float
    goal_xy: tuple
    maneuvers: list = field(default_factory=list)
    decisions: list = field(default_factory=list)

    @property
    def length(self):
        return self.path.length


class RoadNavMap:
    """A road-level navigation map (see the module docstring) of `town` from its edges (MapEdge) and node positions.
    signals: the nodes with traffic lights; node_r: {node: radius m} of the junctions (default NODE_R); turn_label:
    {(way in, node, way out): turn} where the map has the turn's label (else from the headings of the node's exits,
    as the town labels its turns, roadnet.turn_labels); world: the town's TownNavMap to follow routes on (shared)."""

    source = "map"

    def __init__(self, town, edges, node_xy, signals=(), node_r=None, turn_label=None, cost: NavCost | None = None,
                 world: TownNavMap | None = None):
        self.town = town
        self.world = world if world is not None else TownNavMap(town, cost)
        self.cost = self.world.cost
        self._turn = self.world._turn
        self._rule = getattr(town.cfg, "turn_rule", "heading")
        self.edges = list(edges)
        self.node_xy = dict(node_xy)
        self.node_r = dict(node_r or {})
        self.turn_label = dict(turn_label or {})
        self.restrictions, self.skipped = [], defaultdict(int)
        self.no_turn, self.only_turn = set(), defaultdict(set)
        self.shift = None              # ShiftField of a perturbed map: its error in geometry (guidance.py)
        self.error = None              # the MapError of a perturbed map (and its base map, seed, changed edges)
        self.base, self.seed, self.changed, self.errors_made = None, 0, set(), None
        self._labels = {}
        self._arcs()
        self.signals = {n for n in signals if self.deg[n] >= 3}
        self._segments()

    # ------------------------------------------------------------------ the map
    def _arcs(self):
        self.arc_from, self.arc_to, self.arc_poly, self.arc_way, self.arc_kind = [], [], [], [], []
        self.arc_speed, self.arc_rev, self.arc_stop, self.arc_edge = [], [], [], []
        self.out = defaultdict(list)
        self.deg = defaultdict(int)
        for k, e in enumerate(self.edges):
            self.deg[e.a] += 1
            self.deg[e.b] += 1
            pts = np.asarray(e.pts, float)
            pts = pts[np.concatenate([[True], np.hypot(*np.diff(pts, axis=0).T) > 1e-6])]     # no repeated points
            dirs = [(e.a, e.b, pts, e.stop_ab)] + ([] if e.oneway else [(e.b, e.a, pts[::-1], e.stop_ba)])
            first = len(self.arc_from)
            for u, w, p, stop in dirs:
                self.out[u].append(len(self.arc_from))
                self.arc_from.append(u)
                self.arc_to.append(w)
                self.arc_poly.append(Polyline(p))
                self.arc_way.append(e.way)
                self.arc_kind.append(e.kind)
                self.arc_speed.append(float(e.speed))
                self.arc_stop.append(bool(stop))
                self.arc_edge.append(k)
            self.arc_rev.extend([first + 1, first] if len(dirs) == 2 else [None])
        self.n_arcs = len(self.arc_from)
        self.v_max = max(self.arc_speed) if self.arc_speed else 10.0
        self.arc_len = [P.length for P in self.arc_poly]
        self._h_in = [self._chord(P, P.length - min(HEAD_PROBE, P.length / 2), P.length) for P in self.arc_poly]
        self._h_out = [self._chord(P, 0.0, min(HEAD_PROBE, P.length / 2)) for P in self.arc_poly]

    @staticmethod
    def _chord(P, s0, s1):
        q = P.interp(np.array([s0, s1]))
        return math.atan2(q[1, 1] - q[0, 1], q[1, 0] - q[0, 0])

    def _segments(self):
        A, D, Ls, arc, s0 = [], [], [], [], []
        for k, P in enumerate(self.arc_poly):
            A.append(P.pts[:-1])
            D.append(P.seg_dir)
            Ls.append(P.seg_len)
            arc.append(np.full(len(P.seg_len), k))
            s0.append(P.s[:-1])
        self._A = np.concatenate(A) if A else np.zeros((0, 2))
        self._D = np.concatenate(D) if D else np.zeros((0, 2))
        self._L = np.concatenate(Ls) if Ls else np.zeros(0)
        self._arc = np.concatenate(arc) if arc else np.zeros(0, int)
        self._s0 = np.concatenate(s0) if s0 else np.zeros(0)
        self._h = np.arctan2(self._D[:, 1], self._D[:, 0])

    def node_radius(self, n):
        return self.node_r.get(n, NODE_R)

    def for_trip(self, start, goal):
        """The map for one trip from pose `start` (x, y, yaw) to `goal` (x, y): this one, but for a map with roads
        missing or wrong one-ways (perturbed), the trip's start and destination roads as the clean map has them (the
        car starts on a road its map knows, and the destination is an address on the map)."""
        err = self.error
        if err is None or not (err.drop or err.oneway) or self.base is None:
            return self
        b = self.base
        keep = {b.arc_edge[a] for _, a, _ in b.snap(start[:2], heading=float(start[2]))}
        keep |= {b.arc_edge[a] for _, a, _ in b.snap(goal)}
        if not keep & self.changed:        # (the same errors would go in with those kept)
            return self
        return perturbed(b, err, self.seed, keep)

    # ------------------------------------------------------------------ positions
    def snap(self, xy, heading=None, slack=GOAL_SLACK, max_dist=SNAP_MAX):
        """Map arcs near point xy: [(distance, arc, s)], nearest first, with the arcs up to `slack` m farther (the
        other direction of the road, a road beside it). heading: only arcs running within START_HEADING of it, the
        one nearest in place and heading together (SNAP_HEADING_W: two roads leaving a junction a few degrees apart
        are both near the car for a while; the one it runs along is the one going its way)."""
        if not len(self._A):
            return []
        p = np.asarray(xy, float)
        rel = p - self._A
        t = np.clip((rel * self._D).sum(1), 0.0, self._L)
        d = np.hypot(*(self._A + self._D * t[:, None] - p).T)
        ok = d <= max_dist
        key = d
        if heading is not None:
            dh = np.abs(_wrap(self._h - heading))
            ok &= dh <= START_HEADING
            key = d + SNAP_HEADING_W * np.degrees(dh)
        idx = np.nonzero(ok)[0]
        if not len(idx):
            return []
        idx = idx[np.lexsort((self._arc[idx], key[idx]))]
        out, seen = [], set()
        for i in idx:
            a = int(self._arc[i])
            if a in seen:
                continue
            seen.add(a)
            out.append((float(d[i]), a, float(self._s0[i] + t[i])))
        if heading is not None:
            return out[:1]
        return [x for x in out if x[0] <= out[0][0] + slack]

    def label(self, a, b):
        """'left' | 'straight' | 'right' from arc a into arc b at their node, as the town labels its turns: the map's
        own label (turn_label), else from the change of heading into each exit of the node (roadnet.turn_labels with
        the town's turn_rule)."""
        key = (a, b)
        if key not in self._labels:
            n = self.arc_to[a]
            t = self.turn_label.get((self.arc_way[a], n, self.arc_way[b]))
            if t is None:
                ex = [x for x in self.out[n] if x != self.arc_rev[a]]
                dhs = [_wrap(self._h_out[x] - self._h_in[a]) for x in ex]
                t = turn_labels(dhs, self._rule)[ex.index(b)] if b in ex else \
                    turn_labels([_wrap(self._h_out[b] - self._h_in[a])], self._rule)[0]
            self._labels[key] = t
        return self._labels[key]

    turn_of = label

    def allowed(self, a, b, bans=()):
        """Arc a may go on into arc b at their node: no U-turn back along the same edge (the world has none), no
        turn the restrictions forbid, none of `bans` ((a, node, b) turns or arcs)."""
        if b == self.arc_rev[a]:
            return False
        n = self.arc_to[a]
        wa, wb = self.arc_way[a], self.arc_way[b]
        if (wa, n, wb) in self.no_turn:
            return False
        only = self.only_turn.get((wa, n))
        if only and wb not in only:
            return False
        return not bans or ((a, n, b) not in bans and b not in bans)

    def _step_cost(self, a, b):
        n = self.arc_to[a]
        if self.deg[n] < 3:
            return 0.0, None
        turn = self.label(a, b)
        c = self._turn.get(turn, 0.0)
        if n in self.signals:
            c += self.cost.signal
        if self.arc_stop[a]:
            c += self.cost.stop_sign
        return c, turn

    # ------------------------------------------------------------------ search on the map
    def plan_map(self, start, goal, bans=(), ahead=MIN_AHEAD):
        """The fastest route on the map from `start` ((arc, s), or a pose (x, y, yaw)) to `goal` (x, y): a
        MapRoute, or None. ahead: on the start arc the destination counts only this far past the start."""
        if len(start) == 3:
            near = self.snap(start[:2], heading=float(start[2]))
            if not near:
                return None
            start = near[0][1:]
        a0, s0 = int(start[0]), float(np.clip(start[1], 0.0, self.arc_len[int(start[0])]))
        goals = {}
        for _, a, s in self.snap(goal):
            goals.setdefault(a, s)
        if not goals:
            return None
        g = np.asarray(goal, float)

        def h(a, s):
            return max(0.0, float(np.hypot(*(self.arc_poly[a].interp(s) - g))) - SNAP_MAX) / self.v_max

        labels, heap, tie = [], [], 0

        def push(cost, a, entry, parent, final=False, turn=None):
            nonlocal tie
            labels.append((a, entry, parent, cost, final, turn))
            heapq.heappush(heap, (cost + (0.0 if final else h(a, entry)), tie, len(labels) - 1))
            tie += 1

        push(0.0, a0, s0, -1)
        closed, found = set(), None
        while heap:
            _, _, li = heapq.heappop(heap)
            a, entry, parent, cost, final, _ = labels[li]
            if final:
                found = li
                break
            key = (a, round(entry, 2))
            if key in closed:
                continue
            closed.add(key)
            v = self.arc_speed[a]
            sg = goals.get(a)
            if sg is not None and sg >= entry + (ahead if parent < 0 else 0.0):
                push(cost + (sg - entry) / v, a, sg, li, final=True)
            run = (self.arc_len[a] - entry) / v
            for b in self.out[self.arc_to[a]]:
                if (b, 0.0) in closed or not self.allowed(a, b, bans):
                    continue
                c, turn = self._step_cost(a, b)
                push(cost + run + c, b, 0.0, li, turn=turn)
        if found is None:
            return None
        chain = []
        li = found
        while li >= 0:
            chain.append(labels[li])
            li = labels[li][2]
        chain.reverse()                       # start, the arcs entered, the final label (on the last arc, at the goal)
        pieces = []
        for k in range(len(chain) - 1):
            a, entry = chain[k][0], chain[k][1]
            end = chain[k + 1][1] if chain[k + 1][4] else self.arc_len[a]
            pieces.append((a, entry, end))
        pts, turns, s_path = [], [], 0.0
        for k, (a, s_a, s_b) in enumerate(pieces):
            P = self.arc_poly[a]
            inner = P.s[(P.s > s_a + 1e-6) & (P.s < s_b - 1e-6)]
            q = P.interp(np.concatenate([[s_a], inner, [s_b]]))
            pts.append(q if k == 0 else q[1:])
            s_path += s_b - s_a
            if k + 1 < len(pieces):
                b = pieces[k + 1][0]
                turns.append((a, self.arc_to[a], b, self._step_cost(a, b)[1], s_path))
        path = Polyline(np.concatenate(pts))
        a_g, s_g = pieces[-1][0], pieces[-1][2]
        g_xy = tuple(float(v) for v in self.arc_poly[a_g].interp(s_g))
        mans = [Maneuver(t, s, self.node_xy[n], self._h_out[b], None) for a, n, b, t, s in turns if t is not None]
        mans.append(Maneuver("arrive", path.length, g_xy))
        decs = [(s, t, self.node_radius(n)) for a, n, b, t, s in turns if t is not None]
        return MapRoute(pieces, turns, path, float(labels[found][3]), g_xy, mans, decs)

    # ------------------------------------------------------------------ the route on the world's lanes
    def plan(self, start, goal, ahead=MIN_AHEAD, bans=()):
        """The fastest route on the map from `start` (LanePos on the world's lanes, or a pose) to `goal` (x, y),
        followed on the world's lanes: a NavRoute (source: the map's, route set; events: the mismatches on the way
        and what was banned for them; map_routes: the map's plans, the first and one per event; map_switch: the
        route arc length where each of them takes over), or None. bans: turns ((arc, node, arc)) or arcs to plan
        without from the start (what the car has found out already: keisim/fusion.py)."""
        town, lanes = self.town, self.town.lanes
        if not isinstance(start, LanePos):
            near = self.world.snap(start[:2], heading=float(start[2]))
            if not near:
                return None
            start = near[0][1]
        L0 = lanes[start.lane]
        s_start = float(np.clip(start.s, 0.0, L0.length - 1.0))
        cur, entry, s_lo = start.lane, s_start, s_start + LC_START_MARGIN
        seq, bans, events, plans = [cur], set(bans), [], []
        switch = [(0, s_start)]               # (index in seq, lane-local s) where each map plan starts
        first = True
        p0 = L0.poly.interp(s_start)
        mr = self.plan_map((p0[0], p0[1], float(L0.poly.heading(s_start))), goal, bans, ahead)
        self.last_failure = None
        while True:
            if mr is None:
                self.last_failure = {"why": "no route on the map", "events": events}
                return None
            plans.append(mr)
            added, end = follow_map_route(self.world, mr, cur, entry, s_lo, ahead if first else 0.0)
            seq.extend(added)
            if end[0] == "goal":
                _, g_lane, g_s, s_lo = end
                break
            kind, cur, s_here, s_lo, u = end
            if len(events) >= MAX_EVENTS:
                self.last_failure = {"why": "too many mismatches", "events": events}
                return None
            ban = self._ban_for(mr, kind, u)
            L = lanes[cur]
            pos = tuple(float(v) for v in L.poly.interp(s_here))
            events.append({"kind": kind, "pos": pos, "map_s": round(u, 1), "ban": ban})
            if ban is None and kind != "road":
                self.last_failure = {"why": "nothing to ban", "events": events}
                return None
            if ban is not None:
                bans.add(ban)
            entry, first = s_here, False
            # the map route again from where the car is (at a junction: 15 m back, before the map's node there)
            s_b = min(s_here, L.length - 0.5) if kind == "road" else max(0.0, L.length - 15.0)
            switch.append((len(seq) - 1, s_b))
            p = L.poly.interp(s_b)
            mr = self.plan_map((p[0], p[1], float(L.poly.heading(s_b))), goal, bans, 0.0)
        k_goal = len(seq) - 1
        seq.extend(self.world._tail(g_lane, s_lo, g_s))
        r = Route(town, seq, s_start)
        r.s_end = float(min(r.poly.length - 1.0, r.offsets[k_goal] + g_s - r.s0[k_goal]))
        nr = self.world._nav_route(r, goal, g_lane, plans[0].cost)
        nr.source, nr.events, nr.map_routes = self.source, events, plans
        nr.map_switch = [float(r.offsets[k] + s - r.s0[k]) for k, s in switch]
        return nr

    def _ban_for(self, mr, kind, u):
        """What to plan without after the world could not follow map route mr at its arc length u: the map's turn
        at the junction there ('junction', 'dead_end': the nearest node to the world lane's end; 'road': the last
        one behind, where the map path left the world's road), or the arc there when the map has no node near."""
        if kind == "road":
            cands = [t for t in mr.turns if u - 45.0 <= t[4] <= u + 10.0]
            return tuple(cands[-1][:3]) if cands else None
        cands = [t for t in mr.turns if u - 25.0 <= t[4] <= u + 45.0]
        if cands:
            return tuple(min(cands, key=lambda t: abs(t[4] - (u + BAN_AHEAD)))[:3])
        s = u + 15.0
        for a, s_a, s_b in mr.pieces:
            if s <= s_b - s_a:
                return a
            s -= s_b - s_a
        return None

    def report(self):
        """Counts: arcs, junctions, signals, 止まれ, the restrictions used and those left out, km of road."""
        return {"arcs": self.n_arcs, "junctions": sum(1 for n in self.node_xy if self.deg[n] >= 3),
                "signals": len(self.signals), "stop_arcs": int(sum(self.arc_stop)),
                "oneway_edges": int(sum(e.oneway for e in self.edges)),
                "restrictions": len(self.restrictions), "restrictions_skipped": dict(self.skipped),
                "km": round(sum(self.arc_len[k] for k in range(self.n_arcs)
                                if self.arc_rev[k] is None or k < self.arc_rev[k]) / 1000.0, 2),
                **({"error": str(self.error), **(self.errors_made or {})} if self.error is not None else {})}


class WorldRoadMap(RoadNavMap):
    """The town's own roads as a road-level map, for every town: its junctions (their middles, radii, signals) and
    roads (their centre lines from junction middle to junction middle, one-way, speed limits, 止まれ), and the turn
    the town labels each move between two roads with. What a road map knows; no lanes, lane changes, right-turn lanes
    or ramps. The clean map that the errors of P2 (perturbed) are measured against."""

    source = "road"

    def __init__(self, town, cost: NavCost | None = None, world: TownNavMap | None = None):
        lanes, J = town.lanes, town.junctions
        node_xy = {j.id: (float(j.pos[0]), float(j.pos[1])) for j in J}
        node_r = {j.id: float(j.radius) for j in J}
        edges = []
        for rd in town.roads:
            ab, ba = list(rd.lanes_ab), list(rd.lanes_ba)
            if not ab and not ba:
                continue
            a, b = rd.a, rd.b
            pts = np.vstack([J[a].pos, rd.center, J[b].pos])
            if not ab:                                   # one-way from b to a
                a, b, pts, ab, ba = b, a, pts[::-1], ba, []
            edges.append(MapEdge(a, b, pts, rd.kind, rd.id, not ba, float(lanes[ab[0]].speed_limit),
                                 any(lanes[x].stop_sign_s is not None for x in ab),
                                 any(lanes[x].stop_sign_s is not None for x in ba)))
        labels = {}
        for c in lanes:
            if c.kind != "conn" or not c.pred or not c.succ:
                continue
            r_in, r_out = lanes[c.pred[0]].road, lanes[c.succ[0]].road
            if r_in >= 0 and r_out >= 0:
                labels.setdefault((r_in, c.junction, r_out), c.turn)
        super().__init__(town, edges, node_xy, {j.id for j in J if j.signalized}, node_r, labels, cost, world)


# ---------------------------------------------------------------------- errors in a map (P2)
@dataclass(frozen=True)
class MapError:
    """What is wrong with a map. shift: m, the RMS of a smooth error in its geometry (ShiftField, about `scale` m
    across); drop: the share of its edges missing; oneway: the share of its edges whose one-way is wrong (a two-way
    road one-way on the map, in a random direction; a one-way road two-way). Written "shift=5,drop=0.1"."""
    shift: float = 0.0
    drop: float = 0.0
    oneway: float = 0.0
    scale: float = SHIFT_SCALE

    @classmethod
    def parse(cls, spec):
        """A MapError from "shift=5,drop=0.1,oneway=0.1,scale=300" (any of them; "" or "none": no error)."""
        if isinstance(spec, MapError) or spec is None:
            return spec or cls()
        kw = {}
        for part in str(spec).replace(" ", "").split(","):
            if not part or part == "none":
                continue
            k, _, v = part.partition("=")
            if k not in ("shift", "drop", "oneway", "scale") or not v:
                raise ValueError(f"map error {part!r}: shift=m, drop=share, oneway=share or scale=m")
            kw[k] = float(v)
        for k in ("drop", "oneway"):
            if not 0.0 <= kw.get(k, 0.0) <= 1.0:
                raise ValueError(f"map error {k}={kw[k]}: a share, 0..1")
        return cls(**kw)

    @property
    def none(self):
        return not (self.shift or self.drop or self.oneway)

    def __str__(self):
        parts = [f"{k}={getattr(self, k):g}" for k in ("shift", "drop", "oneway") if getattr(self, k)]
        if self.shift and self.scale != SHIFT_SCALE:
            parts.append(f"scale={self.scale:g}")
        return ",".join(parts) or "none"


class ShiftField:
    """A smooth error D(x) (m) over the plane: on each axis a constant offset and SHIFT_WAVES waves of about `scale`
    m in random directions, scaled so that the RMS of |D| is `rms` (over random phases). The same rng gives the same
    field at any rms."""

    def __init__(self, rms, scale, rng, waves=SHIFT_WAVES):
        lam = scale * rng.uniform(0.7, 1.4, (2, waves))
        ang = rng.uniform(0.0, 2.0 * math.pi, (2, waves))
        self.k = np.stack([np.cos(ang), np.sin(ang)], -1) * (2.0 * math.pi / lam)[..., None]     # (2, waves, 2)
        self.phi = rng.uniform(0.0, 2.0 * math.pi, (2, waves + 1))
        self.amp = float(rms) / math.sqrt(waves + 1)
        self.rms = float(rms)

    def __call__(self, xy):
        p = np.asarray(xy, float)
        arg = np.einsum("...j,cwj->...cw", p, self.k) + self.phi[:, 1:]
        d = self.amp * (np.cos(self.phi[:, 0]) + np.cos(arg).sum(-1))
        return d


def _arc_succ(edges):
    """What a car may drive on a map of `edges` (MapEdge or None): {(edge index, 0 a to b | 1 b to a): the arcs it
    may go on into at its end}, no U-turn back along the same edge (as on the world's lanes)."""
    starts = defaultdict(list)
    for k, e in enumerate(edges):
        if e is not None:
            starts[e.a].append((k, 0))
            if not e.oneway:
                starts[e.b].append((k, 1))
    succ = {}
    for k, e in enumerate(edges):
        if e is not None:
            for d in (0,) if e.oneway else (0, 1):
                succ[(k, d)] = [x for x in starts[e.b if d == 0 else e.a] if x != (k, 1 - d)]
    return succ


def _giant_scc(edges):
    """The arcs (_arc_succ) of the largest strongly connected part of what a car may drive on `edges`: those it can
    drive from any one of them to any other."""
    succ = _arc_succ(edges)
    pred = defaultdict(list)
    for v, ws in succ.items():
        for w in ws:
            pred[w].append(v)
    order, seen = [], set()
    for s in succ:
        if s in seen:
            continue
        seen.add(s)
        stack = [(s, iter(succ.get(s, ())))]
        while stack:
            v, it = stack[-1]
            for w in it:
                if w not in seen:
                    seen.add(w)
                    stack.append((w, iter(succ.get(w, ()))))
                    break
            else:
                stack.pop()
                order.append(v)
    comp, best = set(), set()
    for s in reversed(order):
        if s in comp:
            continue
        part, stack = {s}, [s]
        comp.add(s)
        while stack:
            for w in pred[stack.pop()]:
                if w not in comp:
                    comp.add(w)
                    part.add(w)
                    stack.append(w)
        if len(part) > len(best):
            best = part
    return best


def perturbed(m: RoadNavMap, err: MapError, seed=0, keep=()) -> RoadNavMap:
    """Map m with the errors `err` in it: a RoadNavMap with edges dropped (err.drop) and one-ways wrong (err.oneway),
    and its ShiftField (err.shift, m.shift) for the target points it gives (keisim/guidance.py; the roads'
    connections and turns do not change with it, so plans and following them on the world's lanes use the map's own
    geometry).

    The errors go in one by one in a random order, up to their share of m's edges; one that would cut the map (a road
    of m's largest strongly connected part, as a car drives it without U-turns, that would no longer be reachable
    from all the others and they from it: a road cut off, or a dead end made) is left out, as real maps hardly ever
    have such errors (out.errors_made["skipped"]). keep: indices of m's edges to leave as they are (RoadNavMap.
    for_trip: the trip's start and destination roads). The same seed and town give the same map, and (the other
    errors the same) a larger share has the errors of a smaller one and more, so that the shares compare like with
    like; the shift field has the same shape at any size."""
    err = MapError.parse(err)
    key = zlib.crc32(str(m.town.name).encode())
    keep = set(keep)

    def rng(stream):
        return np.random.default_rng([int(seed), key, stream])

    n = len(m.edges)
    u_drop = rng(1).random(n)
    r2 = rng(2)
    u_ow, side = r2.random(n), r2.random(n) < 0.5
    edges = list(m.edges)
    giant0 = _giant_scc(edges)
    changed, dropped, flipped, skipped = set(), 0, 0, 0

    def connected(es):
        live = set(_arc_succ(es))
        return (giant0 & live) <= _giant_scc(es)

    for k in np.argsort(u_drop, kind="stable"):
        if u_drop[k] >= err.drop:
            break
        if k in keep:
            continue
        trial = edges.copy()
        trial[k] = None
        if connected(trial):
            edges, dropped = trial, dropped + 1
            changed.add(int(k))
        else:
            skipped += 1
    for k in np.argsort(u_ow, kind="stable"):
        if u_ow[k] >= err.oneway:
            break
        e = edges[k]
        if k in keep or e is None:
            continue
        if e.oneway:                      # a one-way road two-way on the map
            new = replace(e, oneway=False, stop_ba=False)
        elif side[k]:                     # a two-way road one-way on the map, one way or the other
            new = replace(e, oneway=True, stop_ba=False)
        else:
            new = replace(e, a=e.b, b=e.a, pts=np.asarray(e.pts)[::-1], oneway=True, stop_ab=e.stop_ba, stop_ba=False)
        trial = edges.copy()
        trial[k] = new
        if e.oneway or connected(trial):
            edges, flipped = trial, flipped + 1
            changed.add(int(k))
        else:
            skipped += 1
    out = RoadNavMap(m.town, [e for e in edges if e is not None], m.node_xy, m.signals, m.node_r, m.turn_label,
                     world=m.world)
    out.source = m.source
    out.no_turn, out.only_turn = m.no_turn, m.only_turn
    out.restrictions, out.skipped = m.restrictions, m.skipped
    out.shift = ShiftField(err.shift, err.scale, rng(3)) if err.shift > 0 else None
    out.error, out.base, out.seed = err, m, int(seed)
    out.changed, out.errors_made = changed, {"dropped": dropped, "oneway_wrong": flipped, "skipped": skipped}
    return out
