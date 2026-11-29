"""Navigation: a route from where the car is to a destination, instead of a random walk (keisim/route.py).

    from keisim.navigation import TownNavMap
    nav = TownNavMap(town)
    nr = nav.plan(start=(x, y, yaw), goal=(gx, gy))        # or start=LanePos(lane, s); goal=nav.xy_of_latlon(lat, lon)
    env.reset(town_seed=town, route=nr.route)              # the expert, the metrics and the model inputs as before

The layers (docs/navigation.md): a navigation map (NavMap) that routes are planned on, the route it gives (NavRoute:
the path, the manoeuvres with the direction of each junction exit, the destination), and the lane-level Route the car
drives (keisim.route.Route). The navigation map and the world the car drives in are kept apart on purpose: a map
built from OpenStreetMap, a map with errors put in, or a map learned from the cameras will not share the world's
lane ids. TownNavMap is the one map that is the world itself (the town's own lane graph), so its routes carry their
Route; a NavRoute from any other map will need matching onto the world's lanes first (not written yet).

TownNavMap.plan is an A* search over the town's road lanes. Its moves at the end of a lane are those of
route.lane_moves (junction connectors, lane changes into a sibling first, right-turn lanes, ramps), so every route
it finds is one random_route could also have drawn. The cost is travel time: each lane at its speed limit, plus a
few seconds for a turn (more for the one across the oncoming traffic), a signal, a 止まれ and a lane change
(NavCost). The route ends where the destination meets the road (on whichever lane of that road comes first, either
direction) and goes on past it as random routes go on past their end, so the path ahead of the car never runs out.
"""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field

import numpy as np

from .route import LC_START_MARGIN, Route, lane_moves, link_map

GOAL_SLACK = 5.0         # m: the lanes this much farther from the destination than the nearest are destinations too
#                          (the other lanes of its road, both directions)
SNAP_MAX = 40.0          # m: a destination (or a start pose) farther than this from every road lane is refused
START_HEADING = math.radians(60.0)    # a start pose snaps to lanes heading within this of its yaw
MIN_AHEAD = 15.0         # m: a destination on the start lane counts only this far ahead of the start
TAIL = 30.0              # m of path past the destination (random routes go on past their end too)


@dataclass
class NavCost:
    """Travel time [s] of a route: the lanes at their speed limits, plus these. `turn` is for left-hand traffic
    (the right turn crosses the oncoming lanes); right-hand towns swap left and right. Turns count only at junctions
    with a choice (3+ arms), not at bends."""
    turn: dict = field(default_factory=lambda: {"left": 3.0, "straight": 0.0, "right": 8.0})
    signal: float = 8.0          # per signalised junction passed (about half of a red, on average)
    stop_sign: float = 4.0       # per 止まれ stop line
    lane_change: float = 3.0     # per lane change before a junction


@dataclass(frozen=True)
class LanePos:
    lane: int
    s: float


@dataclass
class Maneuver:
    """One instruction of a NavRoute. kind: 'left' | 'straight' | 'right' (at a junction with a choice) or 'arrive'.
    s: route arc length where it begins (the junction's entry; for 'arrive' the destination). exit_heading: the
    direction [rad] the route leaves the junction in, which says more than the turn does (two exits can both be
    'left' at a skewed junction, README「指示のあいまいさ」)."""
    kind: str
    s: float
    pos: tuple
    exit_heading: float | None = None
    junction: int | None = None
    ramp: bool = False


@dataclass
class NavRoute:
    """A planned route. route: the lane-level Route to drive (set when it was planned on the world's own lanes,
    TownNavMap; a route from another map has None until it is matched onto them). goal: the destination asked for;
    goal_xy, goal_lane: where it meets the road. cost: travel time [s] (NavCost); length: metres from the start to
    the destination."""
    maneuvers: list
    goal: tuple
    goal_xy: tuple
    goal_lane: int
    cost: float
    length: float
    source: str = "town"
    route: Route | None = None

    def remaining(self, s):
        """Metres left to the destination from route arc length s."""
        return max(0.0, self.route.s_end - s) if self.route is not None else None

    def next_maneuver(self, s):
        """The first manoeuvre whose junction the car at route arc length s has not reached yet (else 'arrive')."""
        return next((m for m in self.maneuvers if m.kind == "arrive" or m.s > s), None)

    def to_dict(self, proj=None, step=5.0):
        """JSON-ready: the path every `step` m (and lat/lon with a realworld.Projection), the manoeuvres."""
        r = self.route
        out = {"source": self.source, "cost": round(self.cost, 1), "length": round(self.length, 1),
               "goal": [round(float(v), 2) for v in self.goal], "goal_xy": [round(float(v), 2) for v in self.goal_xy],
               "maneuvers": [{"kind": m.kind, "s": round(m.s, 1), "pos": [round(float(v), 2) for v in m.pos],
                              "exit_heading": None if m.exit_heading is None else round(m.exit_heading, 3),
                              "junction": m.junction, "ramp": m.ramp} for m in self.maneuvers]}
        if r is not None:
            s = np.append(np.arange(r.s_start, r.s_end, step), r.s_end)
            out["path"] = np.round(r.poly.interp(s), 2).tolist()
        if proj is not None:
            lat, lon = proj.latlon(*np.asarray(self.goal_xy, float))
            out["goal_latlon"] = [round(float(lat), 7), round(float(lon), 7)]
            if r is not None:
                lat, lon = proj.latlon(*np.asarray(out["path"]).T)
                out["path_latlon"] = np.round(np.stack([lat, lon], 1), 7).tolist()
        return out


class TownNavMap:
    """The navigation map of a town that is the town itself: its road lanes and the moves between them."""

    def __init__(self, town, cost: NavCost | None = None):
        self.town = town
        self.cost = cost or NavCost()
        far = "right" if town.cfg.left_hand_traffic else "left"
        t = self.cost.turn
        self._turn = dict(t) if far == "right" else {"left": t["right"], "straight": t["straight"], "right": t["left"]}
        lanes = town.lanes
        self.v_max = max(lanes[l].speed_limit for l in town.road_lanes)
        self._moves = {}          # (lane id, s_lo) -> expanded moves

    # ------------------------------------------------------------------ positions
    def xy_of_latlon(self, lat, lon):
        """A real town's (keisim.realworld.osm_town) point at lat / lon, in its metres."""
        proj = getattr(self.town, "proj", None)
        if proj is None:
            raise ValueError("this town has no lat/lon (only towns from keisim.realworld.osm_town do)")
        return tuple(float(v) for v in proj.xy(lat, lon))

    def snap(self, xy, heading=None, slack=GOAL_SLACK, max_dist=SNAP_MAX):
        """Road lanes near point xy: [(distance, LanePos)], nearest first; with them the lanes up to `slack` m
        farther (the road's other lanes). heading: only lanes running within START_HEADING of it, nearest only."""
        p = np.asarray(xy, float)
        out = []
        for lid in self.town.road_lanes:
            L = self.town.lanes[lid]
            s, _ = L.poly.project(p)
            d = float(np.hypot(*(L.poly.interp(s) - p)))
            if d > max_dist:
                continue
            if heading is not None:
                dh = abs((float(L.poly.heading(s)) - heading + math.pi) % (2 * math.pi) - math.pi)
                if dh > START_HEADING:
                    continue
            out.append((d, LanePos(lid, float(s))))
        out.sort(key=lambda x: (x[0], x[1].lane))
        if not out:
            return []
        if heading is not None:
            return out[:1]
        return [x for x in out if x[0] <= out[0][0] + slack]

    # ------------------------------------------------------------------ search
    def _expand(self, lane_id, s_lo):
        """The moves from the end of road lane `lane_id` (lane changes from lane-local s_lo on, route.lane_moves):
        [(add, next lane, entry s on it, next s_lo, cost of the move, turn, leave)], add: the lanes the route
        appends; leave: where on lane_id the move leaves it (its end; a ramp taken from it: the ramp's diverge)."""
        key = (lane_id, round(s_lo, 3))
        if key in self._moves:
            return self._moves[key]
        town, lanes, c = self.town, self.town.lanes, self.cost
        cur = lanes[lane_id]
        J = town.junctions[cur.end_junction]
        out = []
        for turn, src, seq in lane_moves(town, cur, s_lo):
            last = lanes[seq[-1]]
            cost = 0.0
            leave = cur.length
            if seq[0] == src and src != lane_id:          # a change into a sibling first
                cost += c.lane_change
            if last.kind == "conn":
                add = list(seq) + [last.succ[0]]
                nxt, entry, nxt_lo = last.succ[0], 0.0, 0.0
                cost += last.length / last.speed_limit
            else:                                         # a ramp: [.., ramp, the lane it merges into]
                R = lanes[seq[-2]]
                add = list(seq)
                nxt = last.id
                entry = nxt_lo = float(link_map(R, last, R.length))
                cost += R.length / R.speed_limit
                if src == lane_id:                        # the ramp runs from its diverge on cur to its merge
                    leave = float(cur.links[R.id][0])
            if len(J.arms) >= 3:
                cost += self._turn.get(turn, 0.0)
                if J.signalized:
                    cost += c.signal
            if lanes[src].stop_sign_s is not None:
                cost += c.stop_sign
            out.append((add, nxt, entry, nxt_lo, cost, turn, leave))
        self._moves[key] = out
        return out

    def plan(self, start, goal, cost_limit=None, heuristic=True):
        """The fastest route from `start` (LanePos, or a pose (x, y, yaw) snapped onto the nearest lane heading its
        way) to `goal` (x, y); None if there is none (or the start or the destination is off the roads).
        heuristic False: plain Dijkstra (the same route, more lanes looked at; for the tests)."""
        town, lanes = self.town, self.town.lanes
        if not isinstance(start, LanePos):
            near = self.snap(start[:2], heading=float(start[2]))
            if not near:
                return None
            start = near[0][1]
        L0 = lanes[start.lane]
        s_start = float(np.clip(start.s, 0.0, L0.length - 1.0))
        goals = {}
        for _, gp in self.snap(goal):
            goals.setdefault(gp.lane, gp.s)
        if not goals:
            return None
        g_xy = np.asarray(goal, float)

        def h(lid, s):                                   # admissible: straight to the destination at the top speed
            if not heuristic:
                return 0.0
            return max(0.0, float(np.hypot(*(lanes[lid].poly.interp(s) - g_xy))) - SNAP_MAX) / self.v_max

        # states: (lane, entry s on it); labels: (lane, entry, s_lo, parent label index, lanes added, final, cost g);
        # the heap: (f = g + h, insertion order, label index)
        labels = []
        heap = []
        tie = 0

        def push(g, lid, entry, s_lo, parent, add, final=False):
            nonlocal tie
            labels.append((lid, entry, s_lo, parent, add, final, g))
            f = g + (0.0 if final else h(lid, entry))
            heapq.heappush(heap, (f, tie, len(labels) - 1))
            tie += 1

        push(0.0, start.lane, s_start, s_start + LC_START_MARGIN, -1, [start.lane])
        closed = set()
        found = None
        while heap:
            f, _, li = heapq.heappop(heap)
            lid, entry, s_lo, parent, add, final, g = labels[li]
            if final:
                found = li
                break
            key = (lid, round(entry, 2))
            if key in closed:
                continue
            closed.add(key)
            if cost_limit is not None and g > cost_limit:
                break
            L = lanes[lid]
            v = L.speed_limit
            sg = goals.get(lid)
            ahead = MIN_AHEAD if parent < 0 else 0.0
            if sg is not None and sg >= entry + ahead:
                push(g + (sg - entry) / v, lid, sg, s_lo, li, [], final=True)
            for add2, nxt, e2, lo2, c2, _, leave in self._expand(lid, s_lo):
                if (nxt, round(e2, 2)) in closed:
                    continue
                push(g + max(0.0, leave - entry) / v + c2, nxt, e2, lo2, li, add2)
        if found is None:
            return None
        # the lane sequence, from the labels' parents
        chain = []
        li = labels[found][3]
        while li >= 0:
            chain.append(li)
            li = labels[li][3]
        seq = []
        for li in reversed(chain):
            seq.extend(labels[li][4])
        g_lane, g_s, g_s_lo, cost = labels[found][0], labels[found][1], labels[chain[0]][2], labels[found][6]
        k_goal = len(seq) - 1
        seq.extend(self._tail(g_lane, g_s_lo, g_s))
        r = Route(town, seq, s_start)
        r.s_end = float(min(r.poly.length - 1.0, r.offsets[k_goal] + g_s - r.s0[k_goal]))
        return self._nav_route(r, goal, g_lane, cost)

    def _tail(self, lane_id, s_lo, s_goal):
        """Lanes past the destination for TAIL m of path beyond it: straight on in the same lane where it can."""
        lanes = self.town.lanes
        out, left = [], TAIL - (lanes[lane_id].length - s_goal)
        while left > 0:
            moves = self._expand(lane_id, s_lo)
            if not moves:
                break
            own = [m for m in moves if lanes[m[0][0]].kind != "road"]       # no change into a sibling first: the
            pick = min(own or moves, key=lambda m: (m[5] != "straight", m[4]))     # destination stays on the path
            out.extend(pick[0])
            lane_id, s_lo = pick[1], pick[3]
            left -= sum(lanes[x].length for x in pick[0])
        return out

    def _nav_route(self, r, goal, g_lane, cost):
        town = self.town
        mans = []
        for j in r.junctions:
            if not j["decision"] or j["s_in"] >= r.s_end:
                continue
            mans.append(Maneuver(j["turn"], float(j["s_in"]), tuple(float(v) for v in town.junctions[j["junction"]].pos),
                                 float(r.poly.heading(min(j["s_out"] + 1.0, r.poly.length))), int(j["junction"]),
                                 town.lanes[j["lane"]].kind == "ramp"))
        g_xy = tuple(float(v) for v in r.poly.interp(r.s_end))
        mans.append(Maneuver("arrive", float(r.s_end), g_xy))
        return NavRoute(mans, tuple(float(v) for v in goal), g_xy, int(g_lane), float(cost), float(r.s_end - r.s_start),
                        "town", r)


# ---------------------------------------------------------------------- routes for episodes
NAV_TRIES = 40
NAV_TOL = 0.25           # nav_route: a route within this share of the length asked for is taken at once


def nav_route(town, rng, length, goal=None, start=None, tries=NAV_TRIES, nav=None):
    """A route to a destination for an episode (KeiEnv.reset via_nav / goal): from a random start (as random_route
    draws it) to `goal` (x, y), or to a random destination whose route is about `length` m long (the first of
    `tries` draws within NAV_TOL of it, else the closest). start: a LanePos instead of the random one. Returns the
    NavRoute (None if no destination could be reached)."""
    nav = nav or TownNavMap(town)
    lanes = town.lanes
    cands = [l for l in town.road_lanes if lanes[l].length > 30.0]

    def draw_start():
        if start is not None:
            return start
        lid = cands[rng.integers(len(cands))]
        return LanePos(int(lid), float(rng.uniform(3.0, max(3.5, lanes[lid].length - 25.0))))

    if goal is not None:
        for _ in range(tries):
            nr = nav.plan(draw_start(), goal)
            if nr is not None:
                return nr
        return None
    best = None
    for _ in range(tries):
        st = draw_start()
        gl = cands[rng.integers(len(cands))]
        g_xy = lanes[gl].poly.interp(float(rng.uniform(5.0, max(5.5, lanes[gl].length - 5.0))))
        nr = nav.plan(st, tuple(g_xy))
        if nr is None:
            continue
        err = abs(nr.length - length) / max(length, 1.0)
        if best is None or err < best[0]:
            best = (err, nr)
        if err <= NAV_TOL:
            break
    return None if best is None else best[1]
