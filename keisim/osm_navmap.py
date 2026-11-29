"""The navigation map of a real town, built from its OpenStreetMap data apart from the world (navigation P1).

    from keisim.osm_navmap import OsmNavMap
    nav = OsmNavMap(town)                  # town: keisim.realworld.osm_town(...)
    nr = nav.plan(start, goal)             # planned on the map, then matched onto the town's lanes (nr.route)

The world (keisim/realworld.py road_graph) is OSM cleaned up into what KeiSim can drive. Junctions closer than ~21 m
are contracted, dead ends pruned, only the largest strongly connected part kept, the two carriageways of a road
folded into one, and sharp arms dropped. This map keeps OSM as it is:

- every way of the classes the town was built from (realworld.road_kind with the town's drop_kinds), cut at the
  nodes that ways share;
- one-way roads one way, also in the towns whose world left them out (realworld.TWO_WAY_TOWNS);
- OSM's own node positions, `maxspeed` where tagged, the traffic_signals and 止まれ (highway=stop) nodes;
- the turn restrictions (type=restriction relations, realworld.fetch_restrictions). The world has none.

So the map and the world disagree a little, the way a real map and the real street do: a junction a few metres off,
a road on the map that the world does not have.

OsmNavMap.plan_map is an A* search over the map's directed arcs, with the costs of navigation.NavCost (a turn, a
signal and a 止まれ at the map's junctions of 3+ arms). OsmNavMap.plan then follows that MapRoute on the world's lanes
(navigation.follow_map_route), junction by junction, taking the exit whose lane runs nearest the map path. Where no
exit fits, or the map path leaves the world's road (the road is not in the world), the map's turn there is banned and
the map route planned again from where the car would be (NavRoute.events), as a car finding the road missing would.
"""
from __future__ import annotations

import heapq
import json
import math
import os
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from .geometry import Polyline
from .navigation import (GOAL_SLACK, MIN_AHEAD, SNAP_MAX, START_HEADING, LanePos, Maneuver, NavCost, TownNavMap,
                         follow_map_route)
from .realworld import EDGE_MARGIN, SIGNAL_RADIUS, oneway_of, road_kind
from .roadnet import RoadSpec
from .route import LC_START_MARGIN, Route

STOP_RADIUS = 25.0        # m: a highway=stop node this close before a junction, on the arc into it: its 止まれ
TURN_DEG = 30.0           # at a map junction, a turn of less than this is straight on
HEAD_PROBE = 10.0         # m along an arc for its heading at a junction
MAX_EVENTS = 20           # replans after a mismatch with the world, at most
BAN_AHEAD = 8.0           # m: a world lane ends about this far before the junction's middle (its stop line)
SNAP_HEADING_W = 0.2      # m per degree: a pose snaps to the arc of least distance + this x heading difference


def _wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def maxspeed_of(tags):
    """m/s of an OSM `maxspeed` tag ("40", "40 km/h", "25 mph"), or None."""
    v = str(tags.get("maxspeed", "")).strip()
    try:
        num = float(v.split()[0])
    except (ValueError, IndexError):
        return None
    if "mph" in v:
        num *= 1.609344
    return num / 3.6 if num > 0 else None


@dataclass
class MapRoute:
    """A route on the map. pieces: [(arc, s from, s to)]; turns: [(arc in, node, arc out, turn, path s at the node)]
    at every node passed (turn None at the nodes of 2 edges); path: the map's line (Polyline); cost [s]; goal_xy:
    where the destination meets the map."""
    pieces: list
    turns: list
    path: Polyline
    cost: float
    goal_xy: tuple
    maneuvers: list = field(default_factory=list)

    @property
    def length(self):
        return self.path.length


class OsmNavMap:
    """The OSM navigation map of a real town (see the module docstring). osm, restrictions: Overpass JSON (default:
    the town's cache, data/osm/<name>.json, and data/osm/<name>_restrictions.json if it is there). drop_kinds: OSM
    classes to leave out (default: those the town left out)."""

    def __init__(self, town, osm=None, restrictions=None, drop_kinds=None, cost: NavCost | None = None):
        self.town = town
        self.world = TownNavMap(town, cost)
        self.cost = self.world.cost
        self._turn = self.world._turn
        meta = getattr(town, "osm", None) or {}
        proj = getattr(town, "proj", None)
        if proj is None:
            raise ValueError("an OSM navigation map needs a town from keisim.realworld.osm_town")
        cache = meta.get("cache")
        if osm is None:
            if not cache:
                raise ValueError("no OSM data: pass osm= (the town was not built from a cached Overpass answer)")
            with open(cache) as f:
                osm = json.load(f)
        if restrictions is None and cache:
            rpath = cache[:-5] + "_restrictions.json" if cache.endswith(".json") else cache + "_restrictions.json"
            if os.path.exists(rpath):
                with open(rpath) as f:
                    restrictions = json.load(f)
        drop = tuple(meta.get("drop_kinds", ("primary",)) if drop_kinds is None else drop_kinds)
        self._build(osm, proj, meta.get("bbox"), drop)
        self.restrictions, self.skipped = [], defaultdict(int)
        self.no_turn, self.only_turn = set(), defaultdict(set)
        self._read_restrictions(restrictions or {})
        self._segments()

    # ------------------------------------------------------------------ the map
    def _build(self, osm, proj, bbox, drop):
        nodes = {el["id"]: el for el in osm["elements"] if el["type"] == "node"}
        ways = [el for el in osm["elements"] if el["type"] == "way"
                and road_kind(el.get("tags", {}), drop, oneway=True) and all(i in nodes for i in el["nodes"])]
        use = defaultdict(int)
        for wy in ways:
            for nid in wy["nodes"]:
                use[nid] += 1
        lim = None
        if bbox:
            s, w, n, e = bbox
            lo, hi = proj.xy(s, w) - EDGE_MARGIN, proj.xy(n, e) + EDGE_MARGIN
            lim = (lo, hi)
        cfg = self.town.cfg
        self.node_xy = {}
        edges = []                                 # (a, b, pts, ids, kind, way, oneway, speed)
        for wy in ways:
            tags = wy["tags"]
            kind = road_kind(tags, drop, oneway=True)
            d = oneway_of(tags)
            ids = wy["nodes"][::-1] if d < 0 else wy["nodes"]
            cut = [0] + [i for i in range(1, len(ids) - 1) if use[ids[i]] > 1] + [len(ids) - 1]
            v = maxspeed_of(tags) or RoadSpec.of_kind(kind, cfg, bool(d)).speed_limit
            for k in range(len(cut) - 1):
                seg = ids[cut[k]:cut[k + 1] + 1]
                if len(seg) < 2 or seg[0] == seg[-1]:
                    continue
                pts = proj.xy([nodes[i]["lat"] for i in seg], [nodes[i]["lon"] for i in seg])
                if lim is not None and any(not (np.all(lim[0] <= p) and np.all(p <= lim[1])) for p in (pts[0], pts[-1])):
                    continue
                for nid, p in ((seg[0], pts[0]), (seg[-1], pts[-1])):
                    self.node_xy[nid] = (float(p[0]), float(p[1]))
                edges.append((seg[0], seg[-1], pts, seg, kind, wy["id"], d != 0, v))
        self.arc_from, self.arc_to, self.arc_poly, self.arc_way, self.arc_kind = [], [], [], [], []
        self.arc_speed, self.arc_rev, self.arc_stop, self.arc_edge = [], [], [], []
        self.out = defaultdict(list)
        self.deg = defaultdict(int)
        stops = {i for i, el in nodes.items() if el.get("tags", {}).get("highway") == "stop"}
        for k, (a, b, pts, ids, kind, way, one, v) in enumerate(edges):
            self.deg[a] += 1
            self.deg[b] += 1
            dirs = [(a, b, pts, ids)] if one else [(a, b, pts, ids), (b, a, pts[::-1], ids[::-1])]
            first = len(self.arc_from)
            for u, w, p, nids in dirs:
                P = Polyline(p)
                along = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
                stop = any(nid in stops and P.length - along[j] <= STOP_RADIUS for j, nid in enumerate(nids[:-1]))
                self.out[u].append(len(self.arc_from))
                self.arc_from.append(u)
                self.arc_to.append(w)
                self.arc_poly.append(P)
                self.arc_way.append(way)
                self.arc_kind.append(kind)
                self.arc_speed.append(float(v))
                self.arc_stop.append(bool(stop))
                self.arc_edge.append(k)
            self.arc_rev.extend([first + 1, first] if len(dirs) == 2 else [None])
        self.n_arcs = len(self.arc_from)
        self.v_max = max(self.arc_speed) if self.arc_speed else 10.0
        self.arc_len = [P.length for P in self.arc_poly]
        sig = np.array([proj.xy(el["lat"], el["lon"]) for el in nodes.values()
                        if el.get("tags", {}).get("highway") == "traffic_signals"]).reshape(-1, 2)
        self.signals = {n for n, xy in self.node_xy.items() if self.deg[n] >= 3 and len(sig)
                        and float(np.min(np.hypot(*(sig - np.asarray(xy)).T))) <= SIGNAL_RADIUS}
        self._h_in = [self._chord(P, P.length - min(HEAD_PROBE, P.length / 2), P.length) for P in self.arc_poly]
        self._h_out = [self._chord(P, 0.0, min(HEAD_PROBE, P.length / 2)) for P in self.arc_poly]

    @staticmethod
    def _chord(P, s0, s1):
        q = P.interp(np.array([s0, s1]))
        return math.atan2(q[1, 1] - q[0, 1], q[1, 0] - q[0, 0])

    def _read_restrictions(self, data):
        ways = set(self.arc_way)
        for rel in data.get("elements", []):
            tags = rel.get("tags", {}) if rel.get("type") == "relation" else {}
            if tags.get("type") != "restriction":
                continue
            val = tags.get("restriction:motorcar") or tags.get("restriction")
            if not val or "motorcar" in str(tags.get("except", "")):
                self.skipped["not for cars"] += 1
                continue
            mem = rel.get("members", [])
            fr = [m["ref"] for m in mem if m["role"] == "from" and m["type"] == "way"]
            to = [m["ref"] for m in mem if m["role"] == "to" and m["type"] == "way"]
            via = [m for m in mem if m["role"] == "via"]
            if len(fr) != 1 or len(to) != 1 or len(via) != 1:
                self.skipped["incomplete"] += 1
                continue
            if via[0]["type"] != "node":
                self.skipped["via a way"] += 1
                continue
            n, fr, to = via[0]["ref"], fr[0], to[0]
            if fr not in ways or to not in ways or n not in self.out:
                self.skipped["not on the map"] += 1
                continue
            if val.startswith("no_") and fr != to:
                self.no_turn.add((fr, n, to))
            elif val.startswith("only_"):
                self.only_turn[(fr, n)].add(to)
            else:
                self.skipped["other"] += 1
                continue
            self.restrictions.append({"id": rel.get("id"), "restriction": val, "from": fr, "via": n, "to": to})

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

    # ------------------------------------------------------------------ positions
    def snap(self, xy, heading=None, slack=GOAL_SLACK, max_dist=SNAP_MAX):
        """Map arcs near point xy: [(distance, arc, s)], nearest first, with the arcs up to `slack` m farther (the
        other direction of the road, a road beside it). heading: only arcs running within START_HEADING of it, the
        one nearest in place and heading together (SNAP_HEADING_W: two roads leaving a junction a few degrees apart
        are both near the car for a while; the one it runs along is the one going its way)."""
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

    def turn_of(self, a, b):
        """'left' | 'straight' | 'right' from arc a into arc b at their node."""
        dh = _wrap(self._h_out[b] - self._h_in[a])
        if abs(dh) <= math.radians(TURN_DEG):
            return "straight"
        return "left" if dh > 0 else "right"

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
        turn = self.turn_of(a, b)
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
        return MapRoute(pieces, turns, path, float(labels[found][3]), g_xy, mans)

    # ------------------------------------------------------------------ the route on the world's lanes
    def plan(self, start, goal, ahead=MIN_AHEAD):
        """The fastest route on the map from `start` (LanePos on the world's lanes, or a pose) to `goal` (x, y),
        followed on the world's lanes: a NavRoute (source "osm", route set; events: the mismatches on the way and
        what was banned for them), or None."""
        town, lanes = self.town, self.town.lanes
        if not isinstance(start, LanePos):
            near = self.world.snap(start[:2], heading=float(start[2]))
            if not near:
                return None
            start = near[0][1]
        L0 = lanes[start.lane]
        s_start = float(np.clip(start.s, 0.0, L0.length - 1.0))
        cur, entry, s_lo = start.lane, s_start, s_start + LC_START_MARGIN
        seq, bans, events, plans = [cur], set(), [], []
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
            p = L.poly.interp(s_b)
            mr = self.plan_map((p[0], p[1], float(L.poly.heading(s_b))), goal, bans, 0.0)
        k_goal = len(seq) - 1
        seq.extend(self.world._tail(g_lane, s_lo, g_s))
        r = Route(town, seq, s_start)
        r.s_end = float(min(r.poly.length - 1.0, r.offsets[k_goal] + g_s - r.s0[k_goal]))
        nr = self.world._nav_route(r, goal, g_lane, plans[0].cost)
        nr.source, nr.events, nr.map_routes = "osm", events, plans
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
        """Counts: arcs, junctions, signals, 止まれ, the restrictions used and those left out."""
        return {"arcs": self.n_arcs, "junctions": sum(1 for n in self.node_xy if self.deg[n] >= 3),
                "signals": len(self.signals), "stop_arcs": int(sum(self.arc_stop)),
                "restrictions": len(self.restrictions), "restrictions_skipped": dict(self.skipped),
                "km": round(sum(self.arc_len[k] for k in range(self.n_arcs)
                                if self.arc_rev[k] is None or k < self.arc_rev[k]) / 1000.0, 2)}
