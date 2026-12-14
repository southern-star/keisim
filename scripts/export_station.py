"""Export the one-way station forecourt and its feeder streets."""
import json
from pathlib import Path

import numpy as np

from export_town import export_town
from keisim.realworld import town_config
from keisim.roadnet import RoadSpec, Town


def station_town():
    # Clockwise loop. Road 0 comes round the western planter to the station frontage.
    nodes = [(-52, 0), (28, 24), (28, -24), (0, -24), (-28, -24),
             (0, -68), (-64, -68), (-64, -110), (0, -110), (64, -110), (64, -68)]
    # Give cyclists room outside the edge line, including through the western bend.
    loop = RoadSpec("residential", 4.0, 1.55, 2.6, 25 / 3.6, edge="classic", oneway=True)
    street = RoadSpec("residential", 3.1, .55, 1.9, 30 / 3.6)

    def arc(cx, start, end):
        theta = np.deg2rad(np.linspace(start, end, int(abs(end - start) / 5) + 1))
        return np.column_stack((cx + 24 * np.cos(theta), 24 * np.sin(theta)))

    roads = [(0, 1, np.vstack((arc(-28, 180, 90), nodes[1])), loop),
             (1, 2, arc(28, 90, -90), loop),
             (2, 3, np.array(nodes[2:4]), loop), (3, 4, np.array(nodes[3:5]), loop),
             (4, 0, arc(-28, -90, -180), loop)]
    for a, b in [(3, 5), (5, 6), (6, 7), (7, 8), (8, 9), (9, 10), (10, 5), (5, 8)]:
        roads.append((a, b, np.array([nodes[a], nodes[b]], float), street))
    # Put the main hall in the exported footprint as well as the visual scene.
    hall = dict(x=0, y=44, yaw=0., l=68., w=15., h=8.2)
    shops = [dict(x=67., y=y, yaw=np.pi / 2, l=length, w=11., h=h)
             for y, length, h in [(-26., 17., 6.8), (-7., 17., 10.2), (11., 16., 6.2), (29., 16., 13.)]]
    # Meter the two feeder intersections; the south entrance (3) remains stop-controlled.
    town = Town.from_graph(4710, town_config(), nodes, roads, signalized=(5, 8),
                           buildings=[hall, *shops], name="station")
    town.extra_lots = False
    town.trees = [dict(x=x, y=-34., trunk_h=2.6, r=2.1, ch=3.) for x in (-39,-24,-9,7,21,36)]
    town.trees += [dict(x=x, y=0., trunk_h=2.6, r=2.55, ch=3.) for x in (-21,-10,10,21)]
    data = export_town(town, walk=True)
    # The normal navigator starts a quarter of the way along the longest lane (road 0).
    data["station"] = {"goal": [24, 24], "entry": {"lane": 6, "s": 2.0},
                       "quiet": {"cars": 3, "walkers": 3, "bikes": 3},
                       # Preserve the original 19 cars on the western rendering benchmark.
                       "busy": {"cars": 22, "westCars": 19, "walkers": 40, "bikes": 30}}
    data["far_town"] = False
    return data


if __name__ == "__main__":
    path = Path(__file__).resolve().parents[1] / "web/towns/town_station.json"
    path.write_text(json.dumps(station_town(), ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
