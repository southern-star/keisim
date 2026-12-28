"""Round 26 (docs/roadmap.md 2s): routes that start before a turn with a zebra past it, collect.py's frames of people
past a turn, the stands on the way out round parked cars, the people ruler and the gate."""
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "tools")]
from test_keisim import _parked_env  # noqa: E402

from keisim.config import EnvConfig, town_config  # noqa: E402
from keisim.env import KeiEnv  # noqa: E402
from keisim.route import RIGHT_AHEAD, signal_turn_route  # noqa: E402
from keisim.roadnet import Town  # noqa: E402


@pytest.mark.parametrize("style", ["twophase", "bigjunction"])
def test_signal_turn_route(style):
    town = Town(3, town_config(style))
    for turn in ("left", "right"):
        for seed in range(4):
            r = signal_turn_route(town, np.random.default_rng(seed), 200.0, turn)
            jn = next(j for j in r.junctions if j["s_in"] > r.s_start)
            assert jn["turn"] == turn and jn["signalized"] and jn["s_in"] - r.s_start <= RIGHT_AHEAD
            assert ("exit", turn) in [(k, t) for _, k, t in r.zebras(town)]


def people_env(seed, turn, late=0.0):
    """The expert drives to a turn with many people on the zebras -> [(t, v, target, people_kind, scene)], infractions."""
    from collect import PeopleKeep, PeopleLate, people_kind
    cfg = EnvConfig()
    cfg.town = town_config("twophase")
    cfg.traffic.box_rule = cfg.traffic.release_hidden = True
    cfg.traffic.crosswalks, cfg.traffic.crosswalk_spawn, cfg.traffic.ego_cross_rate = 0.7, 2.5, 0.0
    cfg.render_rgb = cfg.render_seg = False
    env = KeiEnv(cfg)
    env.reset(500 + seed, seed, route_length=200.0, render=False, via_signal=turn)
    keep, lt, out, info = PeopleKeep(), PeopleLate(np.random.default_rng(0), late), [], {}
    for _ in range(1200):
        a = env.expert_action()
        k, scene = keep(env, env.plan)
        assert k == people_kind(env, env.plan)
        out.append((env.world.t, env.world.ego.v, env.plan["target_speed"], k, scene))
        *_, done, info = env.step(lt(env, a, 0.1))
        if done:
            break
    return out, info["infractions"], lt.n


def test_people_past_a_turn():
    seen = {"left": 0, "right": 0}
    for turn in seen:
        for seed in range(4):
            rows, bad, n = people_env(seed, turn)
            assert not bad and n == 0
            for t, v, vt, k, scene in rows:
                if k:
                    seen[k[1]] += 1
                    assert scene and {"stop": v >= 1 and vt < 0.5, "slow": v >= 1 and 0.5 <= vt < v - 0.5,
                                      "wait": v < 1 and vt < 0.5}[k[0]]
            assert np.mean([r[4] for r in rows]) < 0.8              # the rest of the drive is no scene
    assert min(seen.values()) > 5, seen


def test_people_late_is_a_late_stop_not_a_new_route():
    def stops(late):
        n = m = 0
        for seed in range(6):
            rows, _, k = people_env(seed, "left", late)
            n, m = n + k, m + sum(r[3] == ("stop", "left") for r in rows)
        return n, m
    (n0, m0), (n1, m1) = stops(0.0), stops(1.0)
    assert n0 == 0 and n1 >= 2 and m1 > m0


def test_new_stop_counts_moments():
    from collect import PeopleKeep
    p = PeopleKeep()
    assert [p.new_stop(t) for t in (5.0, 5.2, 6.0, 9.5, 9.7)] == [True, False, False, True, False]


def test_stands_on_the_way_out():
    from collect import ParkedStand
    env = _parked_env(parked=8.0)
    part = beside = 0
    for town in (520, 522, 524, 526):
        env.reset(town, 9901, route_length=700.0, render=False)
        sp, was, info = ParkedStand(env, np.random.default_rng(town), 1.0, (0.6, 1.2), out=1.0), False, {}
        for _ in range(1800):
            a, _ = sp(env, env.expert_action(), 0.1)
            st = sp.on and env.world.ego.v < 0.05
            if st and not was:
                near = min((o for o in env.expert.last_parked if o["behind"] < 0), key=lambda o: abs(o["ahead"]))
                beside += near["ahead"] <= 0
                part += near["ahead"] > 0 and 0.1 < -env.lat / near["need"] < 0.8
            was = st
            *_, done, info = env.step(a)
            if done:
                break
        assert not info["infractions"]
    assert part >= 2 and beside >= 1, (part, beside)


def test_stands_unchanged_without_out():
    """--stand_parked_out 0 draws nothing: round 25's random stream."""
    from collect import ParkedStand
    env = NS(expert=NS(last_parked=[{"g": 0, "go": True, "ahead": 30.0, "need": 1.7}]), plan={"target_speed": 5.0},
             lat=0.0, world=NS(ego=NS(v=2.0)))
    a, b = np.random.default_rng(1), np.random.default_rng(1)
    ParkedStand(env, a, 1.0, (1.0, 2.0))(env, [0.0, 0.2, 0.0], 0.1)
    b.random(), b.uniform(2.5, 12.0)
    assert a.random() == b.random()


def test_ruler_scenes_and_moments():
    from people_read_report import moments, scenes
    reason, cmd = np.array([9, 3, 9, 0, 9]), np.array([0, 2, 0, 0, 1])
    v, sp = np.array([3.0, 0.1, 0.1, 0.0, 3.0]), np.array([0.0, 0.0, 3.0, 4.0, 0.0])
    c = scenes(reason, cmd, v, sp)
    assert c["moving", "left"].tolist() == [True, False, False, False, False]
    assert c["standing", "right"].tolist() == [False, True, False, False, False]
    assert c["go", "both"].tolist() == [False, False, False, True, False]           # straight on: in none
    assert moments([0, 0, 0, 0, 1], [1, 1, 1, 2, 1], np.array([0, 20, 60, 61, 62])).tolist() == [0, 0, 1, 2, 3]


def test_gate():
    from round26_gate import gate
    def res(n_ok, n, cw=0):
        return {(0, i, 0): {"status": "success" if i < n_ok else "blocked",
                            "infractions": [{"type": "crosswalk"}] if i < cw else []} for i in range(n)}
    def words(kv=20, sim=31, cw=8, miss=0.08):
        people = {"a": {"moving both": [0.15]}, "b": {"moving both": [miss]}}
        return [ok for _, ok, _ in gate((res(13, 40), res(kv, 40)), (res(33, 40), res(sim, 40)),
                                        (res(60, 60, 17), res(60, 60, cw)), people, ("a", "b"), 7, 0.6, 8, 30)]
    assert words() == [True] * 4
    assert words(kv=19) == [False, True, True, True] and words(miss=0.1) == [True, False, True, True]
    assert words(cw=9) == [True, True, False, True] and words(sim=29) == [True, True, True, False]


def test_scripts_agree():
    """Both halves name the Mac's sets; mc27p starts from mc26p; the rulers are in no training; seeds differ."""
    r = ROOT / "docs" / "multicam" / "rounds"
    mac, gpu = (r / "round26.sh").read_text(), (r / "round26_gpu.sh").read_text()
    names = [" ".join(x for x in re.findall(r'^\s*SETS="([^"]+)"', t, re.M)).replace("$SETS ", "").split() for t in (mac, gpu)]
    assert names[0] == names[1] and len(names[0]) == 6 and all(f"col {n} " in mac for n in names[0])
    assert "--init $M26 --out runs/keipilot_mc27p" in gpu and "ho9_gw" not in gpu and "ho26" not in gpu
    assert not any(n.startswith("ho") for n in names[0])
    seeds = re.findall(r"--seed (\d+)", mac + gpu)
    assert len(set(seeds)) == len(seeds) == 12
    old = (r / "round25_gpu.sh").read_text()
    pk = [re.findall(r"^PK=.*$", t, re.M) for t in (old, gpu)]
    assert pk[1][:3] == pk[0] and pk[1][3:] == ['PK="$PK --stand_parked_out 0.5"']
    from collect import parse_args
    cw = " ".join(re.findall(r'^CW="(?:\$CW )?([^"]*)"', mac, re.M))
    a = parse_args((cw + " --town_style twophase --people_late 0.4").split())
    assert (a.via_signal, a.via_signal_left, a.people_plain_keep, a.crosswalk_spawn) == (1.0, 0.35, 0.1, 2.5)
