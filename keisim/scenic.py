"""Open, two-way scenic drives. Units are metres in KeiSim's east/north frame.

The graph, paint, rails, lanes and collisions are plain KeiSim. The optional
scenic field adds a landscape and a northing/height profile for KeiView. The
profiles describe fictional roads, not surveyed routes. Keep each road a
single-valued function of northing so the two verges never fold over.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import town_config
from .roadnet import RoadSpec, Town
from .route import Route

VERSION = "v1"  # the on-demand KeiView cache uses the town's name


@dataclass(frozen=True)
class Drive:
    # (north, east) knots of the centre line, then (north, elevation) grade levels.
    line: tuple
    levels: tuple
    speed: int       # km/h
    center: str = "dashed"
    edge: str = "lane"
    rail: str | None = "left"
    lane: float = 3.35
    shoulder: float = 0.55


DRIVES = {
    "coast": Drive(
        ((0, 0), (52, 5), (112, -15), (172, -39), (244, 5), (324, 26), (427, -55),
         (487, -47), (543, -7), (631, -35), (730, 20), (798, 8), (856, -33),
         (922, -41), (1032, 24), (1130, -18), (1200, -26)),
        ((0, 51), (176, 61), (358, 55), (670, 79), (925, 65), (1200, 81)), 45),
    "forest": Drive(
        ((0, 0), (138, 12), (226, 48), (315, 49), (448, -5), (523, 7), (665, 42),
         (756, 12), (840, 11), (965, 58), (1100, 56)),
        ((0, 42), (252, 49), (457, 43), (724, 58), (1100, 47)), 50, "yellow", rail=None),
    "alpine": Drive(
        ((0, 0), (55, 18), (133, -37), (180, -32), (254, 36), (304, 28),
         (388, -43), (452, -19), (520, -37), (592, 20), (690, 18), (760, -36),
         (849, -27), (912, 16), (1000, 0)),
        ((0, 109), (221, 94), (464, 113), (739, 135), (1000, 122)), 35, edge="none", lane=3.1),
    "desert": Drive(
        ((0, 0), (213, 0), (395, -39), (590, -44), (865, 40), (1050, 25), (1300, 26)),
        ((0, 29), (304, 20), (660, 32), (955, 16), (1300, 21)), 60, rail=None),
    "lake": Drive(
        ((0, 0), (100, -12), (207, 21), (306, 17), (460, -26), (634, 40),
         (720, 30), (813, 0), (900, 14)),
        ((0, 12), (195, 7), (380, 14), (690, 8), (900, 15)), 35, "none", "none", None, 3.0, 0.35),
    "sunset": Drive(
        ((0, 0), (98, -21), (182, 3), (255, 37), (329, 17), (447, -60), (517, -39),
         (650, 27), (787, -16), (909, 20), (1030, -42), (1150, -32)),
        ((0, 38), (229, 25), (438, 31), (792, 50), (965, 40), (1150, 44)), 50, "yellow"),
}


def centre_line(knots):
    """Natural cubic spline x(y), sampled at most 50 cm apart in northing."""
    y, x = np.asarray(knots, float).T
    h = np.diff(y)
    if not np.all(h > 0):
        raise ValueError("road knots must run south to north")
    a = np.diag(2 * (h[:-1] + h[1:]))
    a += np.diag(h[1:-1], 1) + np.diag(h[1:-1], -1)
    m = np.pad(np.linalg.solve(a, 6 * np.diff(np.diff(x) / h)), 1)
    yy = np.linspace(y[0], y[-1], int(np.ceil((y[-1] - y[0]) * 2)) + 1)
    i = np.clip(np.searchsorted(y, yy) - 1, 0, len(h) - 1)
    u = (yy - y[i]) / h[i]
    v = 1 - u
    xx = (x[i] * v + x[i + 1] * u
          + h[i] ** 2 / 6 * (m[i] * (v**3 - v) + m[i + 1] * (u**3 - u)))
    return np.column_stack((xx, yy))


def scenic_town(theme="coast"):
    """A normal Town for KeiEnv.reset(town_seed=town, route=scenic_route(town))."""
    if theme not in DRIVES:
        raise ValueError(f"unknown scenic drive {theme!r}, choose from {list(DRIVES)}")
    d = DRIVES[theme]
    pts = centre_line(d.line)
    cfg = town_config("roadtypes")
    cfg.lane_width, cfg.shoulder, cfg.sidewalk_width = d.lane, d.shoulder, 0.
    cfg.speed_limit = d.speed / 3.6
    spec = RoadSpec("residential", d.lane, d.shoulder, 0., cfg.speed_limit, d.center, d.edge, guardrail=d.rail)
    town = Town.from_graph(6100 + list(DRIVES).index(theme), cfg, [pts[0], pts[-1]], [(0, 1, pts, spec)],
                           buildings=[], name=f"scenic_{theme}_{VERSION}")
    town.extra_lots = False
    town.scenic = {"theme": theme, "levels": [list(pair) for pair in d.levels]}
    return town


def scenic_route(town, reverse=False, margin=12.0):
    """The complete left-hand lane, leaving a small margin at the dead ends."""
    road = town.roads[0]
    lid = (road.lanes_ba if reverse else road.lanes_ab)[0]
    length = town.lanes[lid].length
    if not 0 <= margin < length / 2:
        raise ValueError("invalid end margin")
    route = Route(town, [lid], margin, s_end=length - margin)
    route.tp_ahead = 50.
    return route
