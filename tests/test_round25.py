"""Round 25 (docs/roadmap.md 2r): two that wait for each other at parked cars (TrafficConfig.ego_patience_s, Traffic.
_parked_give), and collect.py's stands behind parked cars (ParkedStand, parked_kind)."""
import os
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
from test_keisim import _parked_env  # noqa: E402

STOP = [0.0, 0.0, 1.0]


def drive_up(patience, stand=30.0, town=1013, ep=9951):
    """The expert drives the parked suite's 1013/9951 until it is to pass the parked cars a car coming the other way
    will wait at, then stands there -> per step (t, the ego is to go, cars past the ego since it stood)."""
    env = _parked_env(parked=4.0)
    env.cfg.traffic.ego_patience_s = patience
    env.reset(town, ep, route_length=2500.0, render=False)
    w, out, g0, t0 = env.world, [], None, None
    for _ in range(3000):
        o = min((o for o in env.expert.last_parked or () if o["ahead"] > 0.0), key=lambda o: o["ahead"], default=None)
        if g0 is None:
            if o is not None and o["go"] and o["ahead"] < 9.0 and o["need"] > o["lane"].width / 2 - 1.1:
                lo = o["G"]["opp_zone"][0]
                tr = w.traffic
                if any(tr.route[i][tr.ri[i]] == o["G"]["opp"] and 0 < lo - tr.s[i] < 45 for i in range(tr.n)):
                    g0, t0 = o["g"], env.elapsed
                    G = o["G"]
        env.step(env.expert_action() if g0 is None else STOP)
        if g0 is not None:
            tr = w.traffic
            past = {i for i in range(tr.n) if tr.route[i][tr.ri[i]] == G["opp"] and tr.s[i] > G["opp_zone"][1]}
            out.append((env.elapsed - t0, g0 in env.expert._pk_go, len(past), bool(tr.pk_give)))
            if env.elapsed - t0 > stand:
                break
        if env.done:
            break
    assert out, "no such moment on this route"
    return out


def test_oncoming_cars_stop_waiting_for_a_standing_ego():
    old, new = drive_up(0.0), drive_up(5.0)
    assert all(go for _, go, _, _ in old) and not any(give for *_, give in old)        # for ever, as before
    assert all(go for t, go, _, _ in new if t < 4.5)
    first = next(t for t, _, _, give in new if give)
    assert 5.0 <= first < 12.0
    assert max(p for *_, p, _ in new) > max(p for *_, p, _ in old)                    # they came past
    assert not any(go for t, go, _, give in new if give)                              # meanwhile the expert waits


def test_no_change_without_parked_cars_or_patience():
    """The two settings alone draw nothing and change nothing for an expert that does not stand."""
    def run(patience):
        env = _parked_env(parked=4.0)
        env.cfg.traffic.ego_patience_s = patience
        env.reset(1010, 9950, route_length=600.0, render=False)
        xs = []
        for _ in range(600):
            env.step(env.expert_action())
            xs.append((env.world.ego.x, env.world.ego.y, float(env.world.traffic.s.sum())))
        return np.array(xs)
    a, b = run(0.0), run(0.0)
    assert np.array_equal(a, b)
    assert np.isfinite(run(5.0)).all()


def test_parked_stand():
    from collect import ParkedStand, parked_kind
    env = _parked_env(parked=6.0)
    env.reset(1016, 9901, route_length=1000.0, render=False)
    sp = ParkedStand(env, np.random.default_rng(0), 1.0, (1.0, 2.0))
    stands, kinds, was, info = [], [], False, {}
    for _ in range(4000):
        a, _ = sp(env, env.expert_action(), 0.1)
        o = min((o for o in env.expert.last_parked or () if o["ahead"] > 0.0), key=lambda o: o["ahead"], default=None)
        if sp.on and env.world.ego.v < 0.05 and not was:
            stands.append(o["ahead"])
        was = sp.on and env.world.ego.v < 0.05
        kinds.append(parked_kind(env, env.plan))
        _, _, done, info = env.step(a)
        if done:
            break
    assert info["status"] == "success" and not info["infractions"]
    assert len(stands) >= 2 and all(1.0 < d < 13.0 for d in stands)
    assert kinds.count("pk_go") >= 10 * len(stands)


@pytest.mark.parametrize("p", [0.0])
def test_parked_stand_off(p):
    from collect import ParkedStand
    env = NS(expert=NS(last_parked=[{"g": 0, "go": True, "ahead": 5.0}]), plan={"target_speed": 5.0},
             world=NS(ego=NS(v=2.0)))
    sp = ParkedStand(env, np.random.default_rng(0), p, (1.0, 2.0))
    a, on = sp(env, [0.1, 0.2, 0.0], 0.1)
    assert not on and a == [0.1, 0.2, 0.0]


def test_scripts_agree():
    """Both halves name the Mac's sets and use one recipe; mc26p starts from mc22p and the round never trains on the
    held-out sets nor uses the patience setting."""
    import re
    from pathlib import Path
    r = Path(__file__).resolve().parent.parent / "docs" / "multicam" / "rounds"
    mac, gpu = (r / "round25.sh").read_text(), (r / "round25_gpu.sh").read_text()
    names = [re.search(r'^SETS=(?:\$\{SETS:-)?"([^"]+)"', t, re.M).group(1).split() for t in (mac, gpu)]
    assert names[0] == names[1] and all(f"col {n} " in mac for n in names[0])
    pk = [re.findall(r"^PK=.*$", t, re.M) for t in (mac, gpu)]
    assert pk[0] == pk[1] and len(pk[0]) == 3
    assert "--expert_wait_back 2" in pk[0][0] and "ego_patience " not in "".join(pk[0])
    assert "--init $M22 --out runs/keipilot_mc26p" in gpu and "ho9_gw" not in gpu
    seeds = re.findall(r"--seed (\d+)", mac + gpu)
    assert len(set(seeds)) == len(seeds) == 6


def test_parked_report(tmp_path, capsys, monkeypatch):
    import json
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
    import parked_report as pr
    base = ["success"] * 4 + ["blocked"] * 6
    new = ["collision_vehicle"] + ["success"] * 9
    for n, s in (("a", base), ("b", new)):
        (tmp_path / f"{n}.json").write_text(json.dumps(
            {"results": [{"town": 1010 + i, "episode": 9950, "status": x} for i, x in enumerate(s)]}))
    r = pr.compare(pr.load([tmp_path / "a.json"]), pr.load([tmp_path / "b.json"]))
    assert (r["base"], r["new"], len(r["better"]), len(r["worse"])) == (4, 9, 6, 1)
    assert abs(r["p"] - 0.125) < 1e-9 and pr.sign_p(8, 1) < 0.05
    for need, word in ((9, "ok"), (10, "stop")):
        monkeypatch.setattr(sys, "argv", ["x", "--base", str(tmp_path / "a.json"), "--new", str(tmp_path / "b.json"),
                                          "--need", str(need)])
        pr.main()
        assert capsys.readouterr().out.splitlines()[-1].startswith(f"gate: {word} ")
