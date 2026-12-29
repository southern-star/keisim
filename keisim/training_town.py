"""The training town (トレーニングタウン): a made-up Japanese city quarter for KeiSim Next (web/next, ?place=training), with
what KeiPilot found hard in the towns built after real places, each where a town has a reason for it.

One round of about 1.2 km, all left turns, passes four quarters:
  dining   a one-way street of bars and restaurants, 5.6 m from wall to wall: red and yellow signs beside and behind the
           lights, and at night on a wet road each of them twice (銀座: 15.9 km/h, with the wet road as it is 2.3)
  five     a five-way crossing. Coming out of the dining street at 50 degrees, the lights of the avenue and of the
           cross street hang as large in the picture as the car's own (丸の内)
  avenue   two lanes each way between two rows of ginkgos that stand up to the crossings, with lights in sight behind
           the next one (丸の内: 20.3 km/h, with leaves and lights as they are 4.1)
  homes    streets of houses: 止まれ at a street with the right of way, whose near lane brings its cars from the right,
           round the corner of a wall (西大井: 4 contacts in 6 tries)
Another street runs round all of it, so that nothing has a dead end. Houses, trees, signs and people are not here:
KeiSim Next makes them up anew from a number (?seed=). Metres, x east, y north.
"""
from __future__ import annotations

import math

import numpy as np

from .bypass import spline
from .realworld import town_config
from .roadnet import RoadSpec, Town

VERSION = "v1"
SEED = 7407
KMH = 1 / 3.6

NODES = {"AW": (-338.0, -6.0), "A2": (-170.0, 0.0), "A1": (0.0, 0.0), "X5": (150.0, 0.0), "AE": (338.0, 10.0),
         "XN": (158.0, 156.0), "NN": (3.0, 150.0), "R1": (-174.0, -86.0), "R2": (-178.0, -172.0), "WS": (-182.0, -268.0),
         "M1": (-90.0, -89.0), "M2": (-93.0, -172.0), "MS": (-96.0, -270.0), "S1": (-2.0, -90.0), "S2": (-6.0, -172.0),
         "SS": (-9.0, -272.0), "C1": (152.0, -180.0), "CS": (149.0, -272.0), "B2": (240.0, -112.0), "BE": (337.0, -108.0)}
# name -> (street, from, to, knots between them); one-way ones are driven from `from` to `to`
LINES = {
    "ave_w": ("avenue", "AW", "A2", [(-300, -5), (-220, -1), (-200, 0)]),
    "ave_1": ("avenue", "A2", "A1", [(-140, 0), (-85, 0), (-30, 0)]),
    "ave_2": ("avenue", "A1", "X5", [(30, 0), (75, 0), (120, 0)]),
    "ave_e": ("avenue", "X5", "AE", [(180, 0), (240, 2), (300, 7)]),
    "cross_n": ("cross", "X5", "XN", [(150, 30), (152, 80), (157, 126)]),
    "cross_s": ("cross", "X5", "C1", [(144.5, -30), (147, -70), (152, -120), (152, -150)]),
    "cross_ss": ("cross", "C1", "CS", [(152, -210), (151, -240)]),
    "dining_1": ("dining", "C1", "B2", [(176, -181), (205, -178), (228, -162), (239, -138)]),
    "dining_2": ("dining", "B2", "X5", [(238, -92), (226, -74), (205, -56), (173, -27.4)]),
    "bars": ("bars", "BE", "B2", [(300, -110), (262, -112)]),
    "school_n": ("school", "NN", "A1", [(3, 120), (1, 70), (0, 25)]),
    "school_1": ("school", "A1", "S1", [(0, -25), (0, -60)]),
    "school_2": ("school", "S1", "S2", [(-3, -115), (-5, -145)]),
    "school_s": ("school", "S2", "SS", [(-7, -200), (-8, -235)]),
    "west_1": ("west", "A2", "R1", [(-170, -28), (-172, -58)]),
    "west_2": ("west", "R1", "R2", [(-175, -112), (-177, -145)]),
    "west_s": ("west", "R2", "WS", [(-179, -200), (-180, -235)]),
    "home_1": ("homes", "R2", "M2", [(-150, -173), (-120, -173)]),
    "home_2": ("homes", "M2", "S2", [(-65, -171), (-35, -171)]),
    "home_3": ("homes", "S2", "C1", [(25, -172), (62, -174), (105, -180), (128, -180.5)]),
    "back_1": ("back", "R1", "M1", [(-145, -87), (-115, -88)]),
    "back_2": ("back", "M1", "S1", [(-60, -90), (-28, -90)]),
    "lane_1": ("lane", "M1", "M2", [(-90, -115), (-92, -145)]),
    "lane_s": ("lane", "M2", "MS", [(-94, -200), (-95, -235)]),
    # round about it all, so that no street has a dead end (the other cars would queue up there)
    "ring_1": ("ring", "WS", "MS", [(-155, -268), (-125, -269)]),
    "ring_2": ("ring", "MS", "SS", [(-70, -271), (-35, -272)]),
    "ring_3": ("ring", "SS", "CS", [(20, -272), (75, -274), (122, -273)]),
    "ring_4": ("ring", "CS", "BE", [(176, -271), (240, -264), (300, -232), (330, -180), (336, -135)]),
    "ring_5": ("ring", "BE", "AE", [(338, -82), (338, -50), (338, -20)]),
    "ring_6": ("ring", "AE", "XN", [(338, 40), (330, 90), (296, 136), (240, 155), (186, 157)]),
    "ring_7": ("ring", "XN", "NN", [(130, 155), (80, 152), (30, 150)]),
    "ring_8": ("ring", "NN", "AW", [(-25, 150), (-120, 152), (-230, 148), (-300, 124), (-332, 74), (-338, 24)]),
    "ring_9": ("ring", "AW", "WS", [(-338, -36), (-336, -110), (-318, -200), (-270, -252), (-210, -267)]),
}
SIGNALS = ("A2", "A1", "X5", "C1", "AW", "AE")
# the way round, and the quarter each piece of it belongs to
ROUND = ("dining_2", "ave_2", "ave_1", "west_1", "west_2", "home_1", "home_2", "home_3", "dining_1")
DISTRICTS = {"dining": ("dining_1", "dining_2"), "avenue": ("ave_1", "ave_2"),
             "homes": ("west_1", "west_2", "home_1", "home_2", "home_3")}


def specs():
    return {"avenue": RoadSpec("main", 3.25, 0.85, 4.5, 40 * KMH, "yellow", "lane", lanes=2),
            "cross": RoadSpec("street", 3.2, 0.8, 2.5, 40 * KMH, "dashed", "lane"),
            "school": RoadSpec("street", 3.1, 0.6, 2.0, 30 * KMH, "dashed", "lane"),
            "west": RoadSpec("street", 3.1, 0.6, 2.0, 30 * KMH, "dashed", "lane"),
            "ring": RoadSpec("street", 3.1, 0.7, 2.0, 40 * KMH, "dashed", "lane"),
            "homes": RoadSpec("residential", 2.75, 0.4, 0.0, 30 * KMH, "none", "none"),
            "back": RoadSpec("residential", 2.75, 0.4, 0.0, 30 * KMH, "none", "none"),
            "lane": RoadSpec("alley", 2.6, 0.25, 0.0, 20 * KMH, "none", "none"),
            "dining": RoadSpec("residential", 3.2, 1.2, 0.0, 30 * KMH, "none", "none", oneway=True),
            "bars": RoadSpec("alley", 3.2, 0.9, 0.0, 20 * KMH, "none", "none", oneway=True)}


def training_town(seed=SEED):
    """A normal Town for KeiEnv.reset(town_seed=town) and scripts/export_training.py. seed: only the timing of the lights."""
    cfg = town_config()
    names, lines, sp = list(NODES), list(LINES), specs()
    roads = [(names.index(a), names.index(b), spline([NODES[a], *k, NODES[b]]), sp[s]) for s, a, b, k in LINES.values()]
    five = {"radius": 21.0, "phases": {lines.index(k): p for k, p in
                                       (("ave_2", 0), ("ave_e", 0), ("cross_n", 1), ("cross_s", 1), ("dining_2", 2))}}
    town = Town.from_graph(seed, cfg, list(NODES.values()), roads, buildings=[], name=f"training_{VERSION}",
                           signalized=[names.index(j) for j in SIGNALS], junctions={names.index("X5"): five})
    town.trees, town.extra_lots, town.max_vehicle_dims = [], False, (6.0, 2.0)
    town.parcel_reach = 0.01        # no far-town ring in KeiView
    return town


def numbered_town(number):
    """The training town as KeiSim Next draws it for ?seed=number (keisim/render/next.py), to collect teaching material
    in: houses, trees, signs and people of that number, and lights that turn at other moments. Only cars of the sizes
    KeiSim Next has models for."""
    town = training_town(int(number))
    town.number, town.max_vehicle_dims = int(number), (4.8, 1.85)
    return town


def quarter(town, x, y, lane):
    """The quarter a car at (x, y) on lane number `lane` is in: "five" within 14 m of the five-way crossing, a key of
    DISTRICTS, or "between" (the streets that join them, and the other junctions)"""
    J = town.junctions[list(NODES).index("X5")]
    if math.hypot(x - J.pos[0], y - J.pos[1]) < J.radius + 14.0:
        return "five"
    if town.lanes[lane].kind != "road":
        return "between"
    name = list(LINES)[town.lanes[lane].road]
    return next((q for q, roads in DISTRICTS.items() if name in roads), "between")


class Held:
    """A ShardWriter whose frames wait for `steps` steps of the drive: the last ones before a contact are no example of
    how to drive and are dropped (the expert grazes a car that waits at the mouth of a narrow street now and then)."""

    def __init__(self, writer, steps):
        self.writer, self.steps, self.queue = writer, steps, []

    @property
    def k(self):
        return self.writer.k

    def add(self, *args, step, **labels):
        self.queue.append((int(step), args, {"step": step, **labels}))
        self.release(int(step) - self.steps)

    def release(self, until=math.inf):
        """Writes the frames up to the step `until`: all of them at the end of a drive without a contact."""
        while self.queue and self.queue[0][0] <= until:
            _, args, labels = self.queue.pop(0)
            self.writer.add(*args, **labels)

    def drop(self):
        """After a contact: forgets the frames that wait and returns how many they were."""
        n = len(self.queue)
        self.queue.clear()
        return n

    def flush(self):
        self.release()
        self.writer.flush()


def round_route(town, rng, length):
    """A route of about `length` m from a random point of a random quarter, each as likely: along the round (from the
    dining street it goes over the five-way crossing into the avenue), or from 40 to 80 m before the five-way crossing,
    on any of its approaches, over it and on at random."""
    from .route import _finish, random_route
    k = int(rng.integers(len(DISTRICTS) + 1))
    if k == len(DISTRICTS):
        ins = [i for arm in town.junctions[list(NODES).index("X5")].arms for i in arm["ins"]]
        i = ins[int(rng.integers(len(ins)))]
        return random_route(town, rng, length, start_lane=i, s_start=town.lanes[i].length - float(rng.uniform(40.0, 80.0)))
    lanes = round_lanes(town)
    lanes.append(next(c for c in town.lanes[lanes[-1]].succ if town.lanes[c].succ[0] == lanes[0]))     # and on into the next round
    roads = [k for k, i in enumerate(lanes) if town.lanes[i].kind == "road" and town.lanes[i].length > 30.0]
    names = list(LINES)
    part = [j for j in roads if names[town.lanes[lanes[j]].road] in list(DISTRICTS.values())[k]]
    w = np.array([town.lanes[lanes[j]].length for j in part])
    k = part[int(rng.choice(len(part), p=w / w.sum()))]
    L = town.lanes[lanes[k]].length
    s0 = float(rng.uniform(3.0, max(3.5, L - 25.0)))
    way, total = [lanes[k]], L - s0
    while total < length + 60.0 or town.lanes[way[-1]].kind != "road":
        k = (k + 1) % len(lanes)
        way.append(lanes[k])
        total += town.lanes[lanes[k]].length
    return _finish(town, way, s0, total, length)


def round_lanes(town):
    """The lanes of one round (roads and connectors), beginning after the dining street's side lane."""
    ids = [list(LINES).index(k) for k in ROUND]

    def go(lanes, k):
        if k == len(ids):
            return lanes if any(town.lanes[c].succ[0] == lanes[0] for c in town.lanes[lanes[-1]].succ) else None
        for c in town.lanes[lanes[-1]].succ:
            n = town.lanes[c].succ[0]
            if town.lanes[n].road == ids[k] and (found := go([*lanes, c, n], k + 1)):
                return found
        return None
    for lid in town.roads[ids[0]].lanes_ab:
        if found := go([lid], 1):
            return found
    raise ValueError("the lanes of the training town do not make a round")
