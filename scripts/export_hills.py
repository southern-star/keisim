"""Build the street graph, parcels and elevation profile of KeiView Hills.

    python scripts/export_hills.py
"""
import json
import math
from copy import deepcopy
from pathlib import Path

import numpy as np

from export_town import export_town
from keisim.realworld import town_config
from keisim.roadnet import RoadSpec, Town

FACADE = (0, 21.6)      # the middle house at the head of the T, which export_hills turns to the cross street
PATH = Path(__file__).resolve().parents[1] / "web/towns/town_hills.json"
HILLS2_PATH = PATH.with_name("town_hills2.json")
MIN_DEPTH = 4.5         # of a Hills 2 house with parking in front of it (m)


def make_hills():
    # Three level cross streets joined by hills. The uphill lane ends at a T,
    # with a second climb starting further east, across the street.
    nodes = [(-86, -90), (0, -90), (86, -90),
             (-86, 12), (0, 12), (34, 12), (86, 12),
             (-86, 90), (34, 90), (86, 90)]
    hill = RoadSpec("residential", 3.4, .75, 0, 25 / 3.6, "none", "none", oneway=True)
    street = RoadSpec("residential", 2.95, .75, 0, 30 / 3.6, "none", "none")
    lane = RoadSpec("alley", 2.8, .25, 0, 20 / 3.6, "none", "none")
    links = [(1, 4, hill), (0, 1, street), (1, 2, street), (3, 4, street),
             (4, 5, street), (5, 6, street), (7, 8, street), (8, 9, street),
             (0, 3, lane), (3, 7, lane), (2, 6, lane), (6, 9, lane), (5, 8, lane)]
    roads = [(a, b, np.array([nodes[a], nodes[b]], float), spec) for a, b, spec in links]
    cfg = town_config()
    cfg.speed_limit = 30 / 3.6
    # Leave the corners open and keep neighbouring plots clear of one another.
    boxes = []
    rng = np.random.default_rng(4701)
    for a, b, line, spec in roads:
        tangent = line[1] - line[0]
        length = np.linalg.norm(tangent)
        tangent /= length
        yaw = math.atan2(tangent[1], tangent[0])
        normal = np.array([-tangent[1], tangent[0]])
        for side in (-1, 1):
            # A street's end plots start behind the backs of the plots on the lane it meets (that lane's half
            # width, the deepest setback and the deepest house), so the plots at a corner never overlap.
            margin = lane.half_width + 2.65 + 8.2 + .3 if tangent[0] else 9
            count = max(1, round((length - 2 * margin) / 9.1))
            span = (length - 2 * margin) / count
            for i in range(count):
                setback = rng.uniform(1.45, 2.65)
                depth = rng.uniform(6.5, 8.2)
                centre = line[0] + tangent * (margin + (i + .5) * span)
                centre += side * normal * (spec.half_width + setback + depth / 2)
                boxes.append(dict(x=centre[0], y=centre[1], yaw=yaw, l=span - .8,
                                  w=depth, h=rng.uniform(5.9, 6.9)))
    # Continue the frontage across the head of the T, where there is no side street.
    for x, y, h in [(-8, 21.4, 6.2), (*FACADE, 6.8), (8, 21.3, 6.1)]:
        boxes.append(dict(x=x, y=y, yaw=0., l=7.2, w=7., h=h))
    town = Town.from_graph(4701, cfg, nodes, roads, buildings=boxes, name="hills")
    town.extra_lots = False
    town.max_vehicle_dims = (5.6, 1.95)
    return town


def export_hills():
    """The town as web/towns/town_hills.json holds it (tests/test_realworld.py compares the two)."""
    data = export_town(make_hills(), walk=True)
    # The middle house fronts the cross street exactly at the junction, beyond
    # the cut ends of both road segments. Nearest-road matching picks the hill.
    away = lambda b: math.hypot(b["x"] - FACADE[0], b["y"] - FACADE[1])
    facade = min(data["buildings"], key=away)
    assert away(facade) < .05, "the house at the head of the T is missing"
    cross = next(r for r in data["roads"] if (r["a"], r["b"]) == (3, 4))      # the street west of the T, by its nodes
    facade.update(road=cross["id"], s=-cross["center"][0][0], side=1, setback=2.4, gable=True)
    data["walk"]["max_peds"] = 8
    data["hills"] = {"levels": [[-90, 0], [12, 5.1], [90, 8.1]], "startRoad": 0}
    data["far_town"] = False
    return data


def varied_homes(original):
    """Keep the road graph and lot boundaries. Move the fronts back within each parcel."""
    data = deepcopy(original)
    data["name"] = "hills2"
    data["summary"] = data["summary"].replace("Town(hills,", "Town(hills2,")
    data["hills"]["homes"] = True
    rng = np.random.default_rng(2047)
    # Both sides of the approach, south to north. Keep sight lines at the T.
    # "garden@3.6" gives the front too, instead of drawing it: the third plot on the left was an open driveway, and
    # beside it, 30 m up the hill, KeiPilot Mc v0.13.0 braked to walking pace in most runs of tools/pilot_check.mjs
    # (seldom in real time). A written front leaves the random numbers of all the other plots as they were.
    approach = ("garden carport timber terrace drive garden cottage garden terrace "
                "timber cottage garden@3.6 garden terrace timber garden terrace terrace").split()
    types = ["garden", "carport", "timber", "terrace", "drive", "cottage", "terrace"]
    # The plots are picked by their road, side and place along it, not by their number in the list.
    climb = sorted((b for b in data["buildings"] if b["road"] == data["hills"]["startRoad"]),
                   key=lambda b: (b["side"], b["s"]))
    assert len(climb) == len(approach), "the plots along the climb changed: lay its homes out again"
    chosen = {id(b): kind for b, kind in zip(climb, approach)}
    # Concentrate driveway cuts on the cross streets. The last 25 m of the
    # one-way climb need a continuous edge so the T is easy to distinguish.
    foot = next(r["id"] for r in data["roads"] if (r["a"], r["b"]) == (0, 1))      # the street west of the foot of the hill
    south = sorted((b for b in data["buildings"] if (b["road"], b["side"]) == (foot, -1)), key=lambda b: b["s"])
    cross_street = {id(south[0]): "carport", id(south[3]): "carport"}
    for b in data["buildings"]:
        kind = chosen.get(id(b)) or str(rng.choice(types))
        kind = cross_street.get(id(b), kind)
        kind, _, fixed = kind.partition("@")                                  # "kind@front", see approach
        if b.get("gable"):
            kind = "timber"
        if kind == "terrace":
            continue
        b["home"] = kind
        parking = kind in ("drive", "carport")
        # Keep the original rear wall. The exported building box and its surface
        # mask must follow the visible facade, including the lower single-storey homes.
        # A house with parking stays MIN_DEPTH deep: on a shallow plot its rear wall moves back, never beyond the
        # deepest plot make_hills lays out (setback 2.65 + depth 8.2), so the plots at the corners stay apart.
        front = 5.35 if parking else float(fixed) if fixed else round(rng.uniform(3.05, 4.05), 2)
        depth = max(b["w"] - (front - b["setback"]), MIN_DEPTH if parking else 0)
        move = front + depth / 2 - b["setback"] - b["w"] / 2                  # of the centre, away from the road
        b["x"] = round(b["x"] - math.sin(b["yaw"]) * b["side"] * move, 3)
        b["y"] = round(b["y"] + math.cos(b["yaw"]) * b["side"] * move, 3)
        b["w"] = round(depth, 2)
        b["setback"] = front
        if kind == "cottage":
            b["h"] = round(rng.uniform(3.05, 3.55), 2)
        if kind == "timber":
            b["h"] = round(rng.uniform(5.25, 5.8), 2)
    return data


if __name__ == "__main__":
    hills = export_hills()
    for path, town in [(PATH, hills), (HILLS2_PATH, varied_homes(hills))]:
        path.write_text(json.dumps(town, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
