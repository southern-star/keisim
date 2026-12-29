"""keisim/training_town.py, and what Town.from_graph(junctions=...) does for its five-way crossing."""
import json
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from keisim.realworld import town_config  # noqa: E402
from keisim.roadnet import RoadSpec, Town  # noqa: E402
from keisim.training_town import (DISTRICTS, LINES, NODES, ROUND, Held, numbered_town, quarter, round_lanes,  # noqa: E402
                                  round_route, training_town)


def test_the_round_passes_every_quarter_and_closes():
    town = training_town()
    lanes = round_lanes(town)
    roads = [list(LINES)[town.lanes[i].road] for i in lanes[::2]]
    assert roads == list(ROUND)
    assert set(roads) == {r for q in DISTRICTS.values() for r in q}
    for a, b in zip(lanes, lanes[1:] + lanes[:1]):
        assert any(b == n or b in town.lanes[n].succ for n in town.lanes[a].succ)


def test_no_street_has_a_dead_end():
    ends = [n for _, a, b, _ in LINES.values() for n in (a, b)]
    assert all(ends.count(n) >= 2 for n in NODES)
    town = training_town()
    assert all(lane.succ for lane in town.lanes)


def test_the_dining_street_has_a_phase_of_its_own_at_the_five_way_crossing():
    town = training_town()
    J = town.junctions[list(NODES).index("X5")]
    phase = {list(LINES)[a["road"]]: g for a, g in zip(J.arms, J.groups)}
    assert J.phases == 3 and J.radius == 21.0
    assert phase == {"ave_2": 0, "ave_e": 0, "cross_n": 1, "cross_s": 1, "dining_2": 2}
    assert town.junctions[list(NODES).index("A1")].phases == 2


def test_junctions_changes_only_what_it_names():
    pos = [(0.0, 0.0), (120.0, 0.0), (0.0, 120.0), (-120.0, 0.0), (0.0, -120.0)]
    spec = RoadSpec("street", 3.1, 0.6, 2.0, 30 / 3.6, "dashed", "lane")
    roads = [(0, k, [pos[0], pos[k]], spec) for k in range(1, 5)]

    def build(**kw):
        return Town.from_graph(5, town_config(), pos, roads, signalized=[0], buildings=[], **kw)
    a, b, c = build(), build(junctions={}), build(junctions={0: {"radius": 15.0}})
    for t in (a, b):
        assert [lane.pts.tolist() for lane in t.lanes] == [lane.pts.tolist() for lane in a.lanes]
        assert t.junctions[0].phases == 2
    assert c.junctions[0].radius == 15.0 != a.junctions[0].radius and c.junctions[0].phases == 2


def test_the_exported_file_is_this_town():
    with open(os.path.join(ROOT, "web", "towns", "town_training_v1.json")) as f:
        data = json.load(f)
    town = training_town()
    assert len(data["roads"]) == len(LINES) and data["training"]["round"] == [list(LINES).index(k) for k in ROUND]
    five = data["training"]["five"]
    assert math.dist(five[:2], NODES["X5"]) < 0.1 and five[2] == 21.0
    assert [r["center"][0] for r in data["roads"]] == [[round(float(v), 2) for v in r.center[0]] for r in town.roads]


def test_a_route_along_the_round_is_a_way_without_gaps_from_every_quarter():
    town, rng, starts = numbered_town(12), np.random.default_rng(0), set()
    for _ in range(80):
        r = round_route(town, rng, 400.0)
        for a, b in zip(r.lanes, r.lanes[1:]):
            assert b in town.lanes[a].succ or b in town.lanes[a].links           # (links: a lane change)
        starts.add(quarter(town, *r.poly.interp1(r.s_start), r.lanes[0]))
        assert 330.0 < r.s_end - r.s_start < 480.0
    assert starts >= {*DISTRICTS, "between"}         # (between: the other approaches of the five-way crossing)


def test_numbers_change_the_lights_and_not_the_streets():
    a, b = numbered_town(3), numbered_town(4)
    assert [lane.pts.tolist() for lane in a.lanes] == [lane.pts.tolist() for lane in b.lanes]
    assert [J.offset for J in a.junctions if J.signalized] != [J.offset for J in b.junctions if J.signalized]


def test_the_frames_before_a_contact_are_not_recorded():
    class Writer:
        k, got = 0, []

        def add(self, rgb, **labels):
            self.got.append((rgb, labels["step"], labels["v"]))

        def flush(self):
            self.k += 1

    w = Writer()
    held = Held(w, 40)
    for step in range(0, 100, 5):
        held.add(f"a{step}", step=step, v=1.0)
    assert [g[1] for g in w.got] == list(range(0, 56, 5))         # 40 steps wait
    assert held.drop() == 8 and len(w.got) == 12
    held.release()                                                # the next drive starts at step 0 again
    for step in (0, 5):
        held.add(f"b{step}", step=step, v=2.0)
    held.release()
    assert [g[0] for g in w.got[-3:]] == ["a55", "b0", "b5"]
    held.add("c0", step=0, v=3.0)
    held.flush()
    assert w.got[-1] == ("c0", 0, 3.0) and held.k == 1
