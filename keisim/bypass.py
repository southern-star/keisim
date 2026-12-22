"""A suburban bypass between rice fields (郊外のバイパス): a fictional place for KeiSim Next (web/next).

A 片側2車線 bypass with a centre strip and right-turn lanes runs west to east. A prefectural road crosses it in the
middle, and the old road leaves it at one signal and comes back at the next. The bypass ends (for the time being, as
such roads do) at a T with signals on either side; from there a farm road without a centre line (広域農道) runs round the
fields to the south and a country road through the hamlets to the north, and both meet the prefectural road: no road
has a dead end. A river crosses the bypass, the farm road and the country road in the east (RIVER: bridges). The
cross-sections, signals and ramps are those of the towns KeiPilot was trained on (config.ROAD_KINDS, TownConfig:
suburban, bigjunction, ramps, arrows). No buildings: KeiSim Next puts the shops, the fields and the hills round it.
Metres, x east, y north.
"""
from __future__ import annotations

import numpy as np

from .config import town_config
from .roadnet import RoadSpec, Town

VERSION = "v1"
SEED = 7301

# junction centres: the bypass from west to east, the old road's junction, the farm road's and the country road's
NODES = {"W": (-600.0, -34.0), "J1": (-330.0, 0.0), "J2": (0.0, 0.0), "J3": (330.0, 0.0), "E": (600.0, 38.0),
         "N": (0.0, 216.0), "S": (14.0, -270.0), "M": (0.0, 430.0)}
RIVER = (454.0, 484.0)          # the river's banks (x), from north to south; web/next/src/world/bypass/plan.js has them too
# knots of the centre lines (Catmull-Rom through them)
LINES = {
    "bypass_w": ("W", "J1", [(-600, -34), (-520, -20), (-440, -7), (-370, 0), (-330, 0)]),
    "bypass_1": ("J1", "J2", [(-330, 0), (-220, 0), (-110, 0), (0, 0)]),
    "bypass_2": ("J2", "J3", [(0, 0), (110, 0), (220, 0), (330, 0)]),
    "bypass_e": ("J3", "E", [(330, 0), (370, 0), (440, 8), (520, 23), (600, 38)]),
    "cross_n": ("J2", "N", [(0, 0), (0, 40), (0, 110), (0, 176), (0, 216)]),
    "cross_s": ("J2", "S", [(0, 0), (0, -40), (3, -120), (9, -200), (14, -270)]),
    "old_w": ("J1", "N", [(-330, 0), (-330, 40), (-331, 92), (-316, 146), (-274, 188), (-214, 208), (-150, 213),
                          (-80, 216), (-40, 216), (0, 216)]),
    "old_e": ("N", "J3", [(0, 216), (40, 216), (90, 217), (160, 208), (222, 186), (264, 154), (300, 122), (324, 80),
                          (330, 40), (330, 0)]),
    "cross_nn": ("N", "M", [(0, 216), (0, 256), (0, 320), (0, 390), (0, 430)]),
    "farm_w": ("W", "S", [(-600, -34), (-593, -74), (-588, -140), (-568, -206), (-514, -256), (-430, -286), (-330, -300),
                          (-220, -296), (-110, -280), (-26, -271), (14, -270)]),
    "farm_e": ("S", "E", [(14, -270), (54, -270), (130, -278), (230, -296), (330, -304), (430, -296), (520, -262),
                          (580, -200), (606, -120), (611, -40), (607, -2), (600, 38)]),
    "country_w": ("W", "M", [(-600, -34), (-607, 6), (-614, 80), (-606, 170), (-574, 262), (-506, 336), (-410, 384),
                             (-300, 408), (-170, 424), (-40, 430), (0, 430)]),
    "country_e": ("M", "E", [(0, 430), (40, 430), (150, 430), (270, 420), (380, 394), (480, 346), (556, 278),
                             (594, 204), (606, 134), (604, 82), (600, 38)]),
}


def spline(knots, step=1.0):
    """Centripetal-like Catmull-Rom through the knots, resampled every `step` m."""
    p = np.asarray(knots, float)
    q = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    out = []
    for i in range(1, len(q) - 2):
        a, b, c, d = q[i - 1:i + 3]
        la, lb, lc = np.linalg.norm(b - a), np.linalg.norm(c - b), np.linalg.norm(d - c)
        m0 = (c - a) / (la + lb) * lb
        m1 = (d - b) / (lb + lc) * lb
        t = np.linspace(0, 1, 40, endpoint=False)[:, None]
        out.append((2 * t**3 - 3 * t**2 + 1) * b + (t**3 - 2 * t**2 + t) * m0 + (-2 * t**3 + 3 * t**2) * c
                   + (t**3 - t**2) * m1)
    out = np.vstack([*out, p[-1:]])
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(out, axis=0).T))])
    u = np.linspace(0, s[-1], int(round(s[-1] / step)) + 1)
    return np.column_stack([np.interp(u, s, out[:, 0]), np.interp(u, s, out[:, 1])])


def bypass_town():
    """A normal Town for KeiEnv.reset(town_seed=town) and scripts/export_town.py --bypass."""
    cfg = town_config("arrows")
    cfg.ramps, cfg.right_arrow, cfg.scramble = 1.0, 1.0, 0.0
    cfg.two_phase_green = (16.0, 22.0)
    bypass = RoadSpec.of_kind("main", cfg)
    cross = RoadSpec("street", 3.5, 0.5, 2.5, 40 / 3.6, "dashed", "lane")
    old = RoadSpec("residential", 3.0, 0.75, 0.0, 40 / 3.6, "dashed", "lane")
    farm = RoadSpec.of_kind("residential", cfg)
    names = list(NODES)
    roads = [(names.index(a), names.index(b), spline(k),
              bypass if n.startswith("bypass") else cross if n.startswith("cross") else
              farm if n.startswith("farm") else old)
             for n, (a, b, k) in LINES.items()]
    town = Town.from_graph(SEED, cfg, list(NODES.values()), roads, buildings=[], name=f"bypass_{VERSION}",
                           signalized=[names.index(j) for j in ("W", "J1", "J2", "J3", "E")])
    town.trees = []
    town.extra_lots = False
    town.parcel_reach = 0.01        # no far-town ring in KeiView
    return town
