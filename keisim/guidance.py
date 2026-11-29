"""Guidance from a navigation map (navigation P2): the command and target point a driving model gets, worked out from
the map's route, as a car with a road map and GPS would, instead of from the world's lanes.

    env.reset(town_seed=town, via_nav=True, nav_map="road", map_error="shift=5", guide="map")
    env.command(), env.target_point()          # from the map (MapGuidance); the expert still drives the world's route

The world's guidance (route.Route.command, target_point_world): the turn at the next junction with a choice, and the
point TP_PAST_EXIT m past where the route leaves it, on the route's own lane (else the route's end). The map's
(MapGuidance), the same from the map's route (navmap.MapRoute): its next node of 3+ edges (MapRoute.decisions), the
turn the map labels the move there with, and the point TP_PAST_EXIT m past the node's radius along the map's line
(the middle of the road, not of a lane); past its last such node, the map's destination. Where the world could not
follow the map (NavRoute.events) the car finds out as it gets there: up to that point the guidance is the map's first
plan (the road that is not there), from it on the plan made there (NavRoute.map_switch).

A map with an error in its geometry (navmap.MapError shift) gives each point it is asked for that far off
(ShiftField): the car, which knows where it is (GPS), steers for a target point in the wrong place.

The route ahead (navigation P3, route_ahead, goal_dist) is the map's line as the map has it: a car with a shifted map
finds its place on the shifted line (by its GPS position) and measures the distance to the destination along it, so
the destination is where the map has it, ahead or behind the true one.
"""
from __future__ import annotations

import math

import numpy as np

from .config import CMD_STRAIGHT
from .geometry import Polyline
from .route import TURN_TO_CMD

TP_PAST_EXIT = 4.0       # m: as route.Route.target_point_world, the target point this far past the junction's exit
TRACK_BACK, TRACK_AHEAD = 4.0, 25.0    # m: the car's place on the map's line is looked for this far back / ahead
SHIFT_STEP = 2.0         # m: a shifted map's line, its points this far apart (the shift is smooth over ~300 m)
SHIFT_WINDOW = 40.0      # m: the car's place on it is looked for this far from its place on the map's own line


class MapGuidance:
    """Command and target point (town frame) from NavRoute `nav`'s map routes (nav.map_routes, nav.map_switch);
    shift: the map's ShiftField (navmap.perturbed), None for a map without an error in its geometry. update() it with
    the car's position and its arc length on nav.route (KeiEnv._track)."""

    def __init__(self, nav, shift=None):
        if not nav.map_routes:
            raise ValueError("guidance from a map needs a route planned on a road-level map (nav_map 'road' or 'osm')")
        self.plans = nav.map_routes
        self.switch = list(nav.map_switch) or [0.0]
        self.shift = shift
        self.i = 0
        self.u = None            # the car's arc length on the map's line of plan i
        self._lines = {}         # shifted maps: plan index -> the line as the map has it (route_ahead)
        self.u_shift = None      # ... and the car's arc length on it

    @property
    def plan(self):
        return self.plans[self.i]

    def update(self, xy, s):
        """The car at xy (town frame), at arc length s on the world's route."""
        while self.i + 1 < len(self.plans) and self.i + 1 < len(self.switch) and s >= self.switch[self.i + 1]:
            self.i += 1
            self.u = None
        P = self.plan.path
        lo, hi = (0.0, 60.0) if self.u is None else (self.u - TRACK_BACK, self.u + TRACK_AHEAD)
        hi = min(P.length, hi)
        self.u, _ = P.project(np.asarray(xy, float), min(max(0.0, lo), hi), hi)
        if self.shift is not None:
            L = self.line()
            lo, hi = max(0.0, self.u - SHIFT_WINDOW), min(L.length, self.u + SHIFT_WINDOW)
            self.u_shift, _ = L.project(np.asarray(xy, float), min(lo, hi), hi)

    def line(self):
        """The map's line of the current plan as the map has it (shifted; the plan's own path without a shift)."""
        if self.shift is None:
            return self.plan.path
        if self.i not in self._lines:
            P = self.plan.path
            p = P.interp(np.append(np.arange(0.0, P.length, SHIFT_STEP), P.length))
            self._lines[self.i] = Polyline(p + self.shift(p))
        return self._lines[self.i]

    def next_decision(self):
        """(path s at the node, turn, node radius) of the next junction with a choice the car has not left, or None."""
        u = 0.0 if self.u is None else self.u
        for d in self.plan.decisions:
            if d[0] + d[2] > u + 0.5:
                return d
        return None

    def command(self):
        d = self.next_decision()
        return CMD_STRAIGHT if d is None else TURN_TO_CMD[d[1]]

    def target_point_world(self, true=False):
        """The target point (town frame): as the map has it (with its error in geometry), or `true`: without."""
        P = self.plan.path
        d = self.next_decision()
        p = P.interp(P.length if d is None else min(d[0] + d[2] + TP_PAST_EXIT, P.length))
        if self.shift is None or true:
            return p
        return p + self.shift(p)

    def _on_line(self, true=False):
        if self.shift is None or true:
            return self.plan.path, (0.0 if self.u is None else self.u)
        return self.line(), (0.0 if self.u_shift is None else self.u_shift)

    def route_ahead(self, ds, true=False):
        """Points (town frame, (n, 2)) of the map's line ds m (n,) along it from where the car is on it, the last
        ones at the map's destination where it ends sooner: as the map has them (line()), or `true`: without its error
        in geometry."""
        L, u = self._on_line(true)
        return L.interp(np.minimum(u + np.asarray(ds, float), L.length))

    def goal_dist(self, true=False):
        """Metres along the map's line (as the map has it, or `true`) from where the car is on it to the map's
        destination."""
        L, u = self._on_line(true)
        return max(0.0, L.length - u)


def route_command(route, s):
    """The world route's command at s up to its destination: as Route.command, but straight on where its next
    junction with a choice is past the destination (the route goes on past it, so that the path ahead never runs
    out; the map's route ends there)."""
    j = route.next_decision(s)
    return CMD_STRAIGHT if j is None or j["s_in"] >= route.s_end else TURN_TO_CMD[j["turn"]]


def guidance_error(tp_map, tp_world, ego_xy):
    """(distance m between the two target points, the angle (deg) between them as the car at ego_xy sees them)."""
    a, b, e = (np.asarray(v, float) for v in (tp_map, tp_world, ego_xy))
    da = math.atan2(a[1] - e[1], a[0] - e[0]) - math.atan2(b[1] - e[1], b[0] - e[0])
    return float(np.hypot(*(a - b))), abs(math.degrees((da + math.pi) % (2.0 * math.pi) - math.pi))
