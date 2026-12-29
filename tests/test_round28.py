"""Round 28 (docs/roadmap.md 2u): why the expert waits behind parked cars, collect.py's frames of waiting right after the
car ahead, the car led out on purpose, the ruler of the waits, the gate and the two scripts."""
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "tools"), str(ROOT / "tests")]
import collect  # noqa: E402
import parked_wait_report as pw  # noqa: E402
import round28_gate as gate  # noqa: E402
import ruler_report as rr  # noqa: E402
from test_keisim import _parked_env  # noqa: E402

ROUNDS = ROOT / "docs" / "multicam" / "rounds"


def scene(lead=None, go=False, ahead=10.0, v=4.0, target=0.0, lat=0.0, g=0, reason="parked"):
    """The ego behind a group of parked cars from 100 to 105 m on its lane; lead: m the car ahead's rear is past them."""
    cars = [] if lead is None else [105.0 + lead + 2.0]
    tr = NS(s=np.array(cars), dims=np.array([[4.0, 1.8]] * len(cars)), pk_go={},
            cars_by_lane=lambda: {7: list(range(len(cars)))})
    o = {"g": g, "go": go, "ahead": ahead, "behind": -ahead - 9.0, "need": 1.7, "lane": NS(id=7, width=3.2),
         "G": {"s_lo": 100.0, "s_hi": 105.0}}
    return NS(world=NS(traffic=tr, ego=NS(v=v, LENGTH=4.0, pose=(0, 0, 0)), t=0.0), lat=lat, episode_seed=5, route=None, s_ego=0.0,
              expert=NS(last_parked=[o], last_bikes=None, path_local=lambda *a: a[-1]),
              follower=lambda path, vt, v, dt: ("out", path, vt), plan={"target_speed": target, "reason": reason})


def test_wait_cause():
    cause = lambda **k: collect.wait_cause(e := scene(**k), e.expert.last_parked[0])  # noqa: E731
    assert [cause(lead=x) for x in (-6.0, -0.1, 0.0, 27.9, 28.0, None)] == ["car", "car", "after", "after", "oncoming", "oncoming"]
    assert cause(lead=5.0, go=True) is None
    e = scene(lead=5.0)
    e.world.traffic.s[0] = 80.0                         # behind the ego: not the car ahead
    assert collect.lead_past(e, e.expert.last_parked[0]) is None


def test_wait_cause_is_the_experts_check():
    """On real drives: the oncoming lane clear and still no go is exactly the car ahead, "car" or "after"."""
    from keisim.parked import PK_DECIDE
    from keisim.traffic import Traffic
    env, seen = _parked_env(parked=8.0), {"car": 0, "after": 0, "oncoming": 0}
    env.cfg.traffic.near_route, env.cfg.traffic.vehicle_spacing = 80.0, (22.0, 45.0)
    for town in (520, 522, 524):
        env.reset(town, 9901, route_length=600.0, render=False)
        for _ in range(1500):
            a = env.expert_action()
            o, tr, e = collect.next_parked(env), env.world.traffic, env.world.ego
            if o is not None and not o["go"] and o["ahead"] <= PK_DECIDE and o is env.expert.last_parked[0]:
                from keisim.parked import PK_PASS_V, PK_ZONE
                t_me = Traffic._reach(o["s_hi"] + PK_ZONE[1] - (env.s_ego - e.LENGTH / 2), e.v, PK_PASS_V, 1.5)
                c = collect.wait_cause(env, o)
                seen[c] += 1
                if c == "oncoming":
                    assert not tr.parked_oncoming_clear(o["lane"], o["G"], t_me)
                else:
                    s_me = o["G"]["s_lo"] - (o["ahead"] + e.LENGTH / 2)
                    assert not tr.parked_oncoming_clear(o["lane"], o["G"], t_me, s_me=s_me)
            *_, done, _ = env.step(a)
            if done:
                break
    assert sum(seen.values()) > 20 and seen["oncoming"] and seen["car"] + seen["after"], seen


def test_moving_waits_are_kept_only_with_a_reach():
    kind = lambda reach, **k: collect.parked_kind(scene(**k), {"target_speed": k.get("target", 0.0), "reason": "parked"}, reach)  # noqa: E731
    assert kind(0.0) is None and kind(22.0) == "pk_brake"           # rounds 25 to 27 took it for plain driving
    assert kind(22.0, ahead=22.5) is None
    assert kind(22.0, v=0.0) == kind(0.0, v=0.0) == "pk_wait"
    assert kind(22.0, go=True, target=5.0, v=0.0) == "pk_go" and kind(22.0, go=True, target=5.0) is None


def test_waits_belong_to_parked_cars_nobody_stands_in_the_way_of():
    w = collect.ParkedWaits()
    assert not w(scene(lead=-3.0)) and w(scene(lead=3.0))
    assert w(scene(go=True))                                        # setting off afterwards belongs to it
    e = scene(go=True, ahead=-15.0)
    e.expert.last_parked[0]["behind"] = 2.0
    assert not w(e)                                                 # past them
    e.expert.last_parked = []
    assert not w(e) and not w.at
    assert not collect.ParkedWaits()(scene(go=True)) and collect.ParkedWaits()(scene())


def test_led_out_and_handed_back():
    late = collect.ParkedLate(e := scene(lead=3.0), 1.0)
    how, path, vt = late(e, "expert", 0.1)
    assert how == "out" and path[0]["go"] and vt == 4.0 and not e.expert.last_parked[0]["go"] and late.n == 1
    e.lat = -1.2                                                    # out far enough
    assert late(e, "expert", 0.1) == "expert" and late(e, "expert", 0.1) == "expert" and late.n == 1     # once per group
    late = collect.ParkedLate(e := scene(lead=3.0), 1.0)
    n = 0
    while late(e, "expert", 0.1) != "expert":
        n += 1
    assert 10 <= n <= 26                                            # HOLD
    for k in (dict(lead=-3.0), dict(), dict(lead=3.0, go=True), dict(lead=3.0, ahead=17.0), dict(lead=3.0, v=1.0)):
        late = collect.ParkedLate(e := scene(**k), 1.0)
        assert late(e, "expert", 0.1) == "expert" and not late.n, k
    late = collect.ParkedLate(e := scene(lead=3.0), 0.0)
    assert late(e, "expert", 0.1) == "expert"


def test_a_stand_out_there_ends_the_drive():
    late = collect.ParkedLate(e := scene(lead=3.0), 1.0)
    late(e, "expert", 0.1)
    e.world.ego.v, e.lat = 0.0, -0.8
    for _ in range(79):
        late(e, "expert", 0.1)
    assert not late.stuck
    late(e, "expert", 0.1), late(e, "expert", 0.1)
    assert late.stuck
    e.world.ego.v = 1.0
    late(e, "expert", 0.1)
    assert not late.stuck


def test_led_out_on_real_drives():
    """The label stays the expert's (wait), the car is out of the lane's middle when it has to stop, nobody is hit."""
    env, n, out = _parked_env(parked=8.0), 0, 0
    env.cfg.traffic.near_route, env.cfg.traffic.vehicle_spacing = 80.0, (22.0, 45.0)
    for town in (500, 502, 520, 522, 524, 526, 528, 530):
        env.reset(town, 9901, route_length=600.0, render=False)
        late = collect.ParkedLate(env, 1.0)
        for _ in range(1500):
            a = env.expert_action()
            b = late(env, a, 0.1)
            if late.now is not None:
                o = collect.next_parked(env)
                assert not o["go"] and o["g"] == late.now[0]
            o = collect.next_parked(env)
            out += late.n > 0 and o is not None and not o["go"] and env.world.ego.v > 0.5 and -env.lat > 0.3
            *_, done, info = env.step(b)
            if done or late.stuck:
                break
        n += late.n
        assert not env.status.startswith("collision")
    assert n >= 2 and out >= 5, (n, out)


def test_options():
    base = "--mode expert --parked 8".split()
    a = collect.parse_args(base)
    assert (a.parked_wait_reach, a.parked_wait_keep, a.parked_late) == (0.0, 1.0, 0.0)      # off: the old sets' frames
    for bad in ("--parked_late 0.5", ):
        with pytest.raises(SystemExit):
            collect.parse_args(bad.split())
    assert set(collect.PK_AFTER) <= set(collect.STAT_KEYS) and "pk_brake_moments" in collect.STAT_KEYS


def res(ok, wait=(), model=(), cw=0, n=40):
    out = {}
    for i in range(n):
        r = {"status": "success" if i in ok else "blocked", "infractions": [{"type": "crosswalk"}] if i < cw else []}
        if i in wait or i in model:
            r = {"status": "blocked", "infractions": [], "blocked_by": {"cause": "traffic" if i in wait else "model"}}
        out[0, i, 0] = r
    return out


def test_follows():
    base = res(range(28), wait=range(33, 40))
    assert len(gate.waiting(base)) == 7
    ok = lambda k, m=(): gate.follows(base, res(range(28), wait=range(40 - k, 40), model=m))[0][1]  # noqa: E731
    assert ok(6) and not ok(7) and not ok(9)
    assert ok(3, m=range(28, 34))                                   # standing against the expert's "go" is another failure


def rows(rate, n=136, eps=60):
    u = np.random.default_rng(0).random(n)
    return [(i % eps, float(u[i] < rate), 3) for i in range(n)]


def test_gate():
    num = lambda **k: {x: rows(k.get(x.replace(" ", "_"), 0.3)) for x in rr.MAIN + rr.WATCH}  # noqa: E731
    kv0, sim0, cw0 = res(range(28), wait=range(33, 40)), res(range(34)), res(range(60), cw=8, n=60)

    def words(kv=32, wait=3, sim=31, cw=12, miss=0.25, use=True, **k):
        r = gate.gate((kv0, res(range(kv), wait=range(40 - wait, 40))), (sim0, res(range(sim))),
                      (cw0, res(range(60), cw=cw, n=60)), (num(), num(**k)), (rows(0.5), rows(miss)) if use else None)
        return [ok for _, ok, _ in r]
    assert words() == [True] * 6 and words(use=False, miss=0.9) == [True] * 5
    assert words(miss=0.4) == [False] + [True] * 5
    assert words(kv=31) == [True, False, True, True, True, True] and words(wait=4)[2] is False
    assert words(sim=30)[3] is False and words(cw=13)[4] is False
    assert words(parked_sim_go=0.6)[5] is False                     # more "wait" must not cost the "go"


def test_ruler_cuts():
    d = {"town": np.full(5, 500), "episode": np.array([1, 1, 1, 1, 2]), "step": np.arange(5),
         "v": np.array([3.0, 0.0, 0.0, 3.0, 0.0]), "speed": np.array([0.0, 0.5, 4.0, 2.0, 0.0])}
    label = {"a": [[500, 1, 0, "after", 7], [500, 1, 1, "after", 7], [500, 1, 2, "go", 7], [500, 1, 3, "after", 7]],
             "b": [[500, 2, 4, "after", 7]]}
    c = pw.cuts(["x/a"] * 4 + ["x/b"], d, label)
    assert c["after"][0].tolist() == [0, 1, 4] and c["go"][0].tolist() == [2]           # 3: slowing only
    r = rr.by_moment(pw.missed("after", np.array([2.0, 0.2, 0.0])), *c["after"][1:])
    assert [(x, n) for _, x, n in r] == [(0.5, 2), (0.0, 1)]
    assert pw.missed("go", np.array([0.2, 3.0])).tolist() == [1.0, 0.0]


def test_replay_must_be_the_sets_drives():
    got = {k: np.array(v) for k, v in {"town": [1, 1], "episode": [2, 2], "step": [0, 2], "v": [1.0, 2.0], "speed": [3.0, 0.0]}.items()}
    same = [[1, 2, 0, 1.0, 3.0, None, None], [1, 2, 2, 2.0, 0.0, "car", 0]]
    assert pw.differ(same, got) == 0 and pw.differ(same[:1], got) == 2
    assert pw.differ([same[0], [1, 2, 2, 2.0, 0.1, "car", 0]], got) == 1


def test_ruler_recipes_are_round_27s(tmp_path):
    text = (ROUNDS / "round27.sh").read_text()
    part = text[text.index('C="--rig'):text.index("col() {")]
    (tmp_path / "r.sh").write_text(part + "".join(f"\necho {n} $(recipe {n})" for n in pw.RECIPES) + "\n")
    out = subprocess.run(["bash", str(tmp_path / "r.sh")], capture_output=True, text=True, check=True).stdout
    for line in out.splitlines():
        n, *argv = line.split()
        assert vars(collect.parse_args(argv)) == vars(collect.parse_args(pw.RECIPES[n].split()))


def test_scripts_agree():
    mac, gpu = (ROUNDS / "round28.sh").read_text(), (ROUNDS / "round28_gpu.sh").read_text()
    for t in ("round28.sh", "round28_gpu.sh"):
        subprocess.run(["bash", "-n", str(ROUNDS / t)], check=True)
    names = [re.search(r'^SETS="([^"]+)"', t, re.M)[1].split() for t in (mac, gpu)]
    assert names[0] == names[1] and len(names[0]) == 4 and all(f"col {n} " in mac for n in names[0])
    assert "--init $M26 --out runs/keipilot_mc29p --epochs 4 " in gpu.replace("\\\n      ", "")
    assert not re.search(r"\bho\d", gpu) and "mc26p/last.pt" in gpu
    assert gpu.index("kv_parked mc28p") < gpu.index("stage train train") < gpu.index("kv_parked mc29p")
    assert mac.index("round28_gate.py follows") < mac.index("pull_run runs/keipilot_mc29p")
    seeds = [int(x) for x in re.findall(r"--seed (\d+)", mac)]
    old = " ".join(p.read_text() for p in ROUNDS.glob("round2[5-7]*.sh"))
    assert len(set(seeds)) == 4 and not {str(s) for s in seeds} & set(re.findall(r"--seed (\d+)", old))
    want = " ".join(re.findall(r'^\s*T="(?:\$T )?(.*)"$', (ROUNDS / "round26_gpu.sh").read_text(), re.M))
    assert " ".join(re.findall(r'^\s*T="(?:\$T )?(.*)"$', gpu, re.M)) == want           # mc27p's settings


def test_new_sets():
    mac = (ROUNDS / "round28.sh").read_text()
    pk = " ".join(re.findall(r'^PK="(?:\$PK )?([^"]*)"', mac, re.M))
    a = collect.parse_args((pk + " --town_style twophase --parked_late 0.7").split())
    assert a.parked_wait_reach == 22 and a.parked_wait_keep < 0.5 and a.parked_late > 0 and a.town_hi <= 400 and a.jam_fixes
    assert not re.search(r"col \S+dagger\S* .*\$LATE", mac)                             # the expert's drives only
