"""Round 32 (docs/roadmap.md 2aa): the scenes that end past the zebra of a turn, in the environment, collect.py and
evaluate.py, the gate and the two scripts."""
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "tools"), str(ROOT / "tests")]
import collect  # noqa: E402
import evaluate  # noqa: E402
import round32_gate as gate  # noqa: E402
from keisim.config import EnvConfig, town_config  # noqa: E402
from keisim.env import KeiEnv  # noqa: E402
from keisim.navigation import NoRouteError  # noqa: E402
from keisim.roadnet import Town  # noqa: E402
from keisim.route import signal_turn_route, turn_exit  # noqa: E402
from test_round28 import rows  # noqa: E402

ROUNDS = ROOT / "docs" / "multicam" / "rounds"
ok = lambda R: [r[1] for r in R]  # noqa: E731


# ------------------------------------------------------------------------------------------------ the scenes

def drive(turn, turn_end=None, steps=2500):
    cfg = EnvConfig()
    cfg.town = town_config("twophase")
    cfg.traffic.box_rule = cfg.traffic.release_hidden = True
    cfg.traffic.crosswalks, cfg.traffic.crosswalk_spawn = 0.7, 2.5
    cfg.render_rgb = cfg.render_seg = False
    env = KeiEnv(cfg)
    env.reset(503, 7, route_length=200.0, render=False, via_signal=turn, turn_end=turn_end)
    out = []
    for _ in range(steps):
        out.append((env.s_ego, env.world.ego.v, env.plan["target_speed"], *env.target_point(), env.world.peds.xy.sum()))
        *_, done, _ = env.step(env.expert_action())
        if done:
            break
    return env, np.array(out)


@pytest.mark.parametrize("turn", ["left", "right"])
def test_a_scene_is_the_start_of_the_whole_route(turn):
    """It ends 8 m past the zebra; until then the car, what the model is given and the people are the whole route's."""
    env, a = drive(turn, 8.0)
    z = turn_exit(env.route, env.world.town)
    assert env.status == "success" and z[1] + 8.0 <= env.s_ego < z[1] + 10.0 and env.s_ego < env.route.s_end - 20
    full, b = drive(turn, None, len(a) + 5)
    assert full.scene_end is None and len(b) == len(a) + 5 and np.array_equal(a, b[:len(a)])


def test_turn_exit():
    for style in ("twophase", "bigjunction"):
        town = Town(3, town_config(style))
        for turn in ("left", "right"):
            r = signal_turn_route(town, np.random.default_rng(1), 200.0, turn)
            jn = next(j for j in r.junctions if j["s_in"] > r.s_start)
            a, b = turn_exit(r, town)
            assert a < b and jn["s_out"] - 8 <= a <= jn["s_out"] + 12


def test_no_such_turn():
    env = KeiEnv(EnvConfig())
    with pytest.raises(NoRouteError):
        env.reset(3, 1, render=False, turn_end=8.0)                 # no via_signal: a random route


def test_collect_options():
    base = "--town_style twophase --crosswalks 0.7 --people_plain_keep 0.1"
    assert collect.parse_args(f"{base} --via_signal 1 --turn_end 8".split()).turn_end == 8.0
    assert collect.parse_args(base.split()).turn_end is None
    for bad in ("--turn_end 8", "--via_signal 0.5 --turn_end 8", "--via_signal 1 --turn_end -1", "--via_signal 1 --turn_end 8 --nav_prob 0.5"):
        with pytest.raises(SystemExit):
            collect.parse_args(f"{base} {bad}".split())


def test_collect_scenes(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["collect.py", *"--town_style twophase --crosswalks 0.7 --crosswalk_spawn 2.5 --via_signal 1 --turn_end 8 "
                        "--route_min 200 --route_max 200 --people_plain_keep 0.1 --focus_yield 0.05 --frames 60 --workers 1 --seed 4".split(),
                        "--out", str(tmp_path / "s")])
    collect.main()
    s = json.loads((tmp_path / "s" / "stats_w00.json").read_text())
    assert s["frames"] == 60 and s["turn_scenes"] >= 2 and f"{s['turn_scenes']} turns driven" in capsys.readouterr().out
    assert json.loads((tmp_path / "s" / "meta.json").read_text())["turn_end"] == 8.0


def test_suites():
    T = ["turns", "turns_bj", "turns2", "turns2_bj"]
    assert [k for k in evaluate.SUITES if k.startswith("turns")] == T and all(len(set(evaluate.SUITES[k])) == 1000 for k in T)
    assert not set(evaluate.SUITES["turns"]) & set(evaluate.SUITES["turns2"])
    for k in T:
        assert all(400 <= t < 900 for t, _ in evaluate.SUITES[k])           # collect.py's towns are 0-399
        assert sum(e % 2 for _, e in evaluate.SUITES[k]) == 500
        assert evaluate.SUITE_DEFAULTS[k]["town_style"] == ("bigjunction" if k.endswith("bj") else "twophase")


def test_evaluate_scenes(tmp_path):
    """The command line, with the expert: the results the gate reads."""
    out = tmp_path / "x.json"
    subprocess.run([sys.executable, str(ROOT / "scripts/evaluate.py"), *"--agent expert --suite turns --workers 2 --only 500:9700 500:9701 --out".split(),
                    str(out)], check=True, capture_output=True, cwd=ROOT)
    R = json.loads(out.read_text())["results"]
    assert [r["turn"] for r in R] == ["left", "right"] and all(r["status"] == "success" and r["people_s"] >= 0 and r["time"] < 200 for r in R)


# ------------------------------------------------------------------------------------------------ the gate

def res(n=100, cw=(), stuck=(), hit=(), red=(), time=40.0):
    """{route: result}; cw, stuck, hit, red: the routes with them."""
    def one(i):
        inf = [{"type": t, "t": 1.0} for t, s in (("crosswalk", cw), ("red_light", red), ("vehicle", hit)) if i in s]
        return {"status": "blocked" if i in stuck else "collision_vehicle" if i in hit else "success", "infractions": inf, "time": time, "people_s": 2.0}
    return {(0, i, 0): one(i) for i in range(n)}


def test_enough():
    assert ok(gate.enough(res(cw=range(25)))) == [True] and ok(gate.enough(res(cw=range(24)))) == [False]


def test_turns():
    base = res(2000, cw=range(40), stuck=range(100, 110), red=(200,))
    judge = lambda **k: ok(gate.turns(base, res(2000, **{"cw": range(20), "stuck": range(100, 110), "red": (200,), **k})))  # noqa: E731
    assert judge() == judge(cw=range(24)) == [True] * 4
    assert judge(cw=range(25)) == [False, True, True, True]                                 # above 0.6 times
    assert judge(cw=[*range(8), *range(500, 516)]) == [True] * 4
    assert judge(stuck=range(100, 120)) == [True, False, True, True] and judge(stuck=range(100, 113)) == [True] * 4
    assert judge(time=42.1) == [True, True, False, True] and judge(time=41.9) == [True] * 4
    assert judge(red=range(200, 210)) == judge(hit=range(300, 310)) == [True, True, True, False]
    few = res(2000, cw=range(5))
    assert ok(gate.turns(few, res(2000, cw=range(2))))[0] is False                          # fewer, but not clearly
    with pytest.raises(SystemExit):
        gate.turns(base, res(1999))


def test_keep():
    base, k = res(277, cw=range(40)), "people sim moving"
    R = {k: rows(0.10, n=400)}
    judge = lambda new, r=0.10: ok(gate.keep((base, new), (R, {k: rows(r, n=400)})))  # noqa: E731
    assert judge(res(277, cw=range(47))) == [True] * 3 and judge(res(277, cw=range(48))) == [False, True, True]
    assert judge(res(277, red=range(100, 110))) == [True, False, True] and judge(base, 0.40) == [True, True, False]
    with pytest.raises(SystemExit):
        gate.keep((res(276), res(276)), (R, R))


def test_material(tmp_path):
    for i, n in enumerate((150, 250)):
        d = tmp_path / f"d{i}"
        d.mkdir()
        (d / "stats_w00.json").write_text(json.dumps({"pp_stop_left_moments": n, "pp_stop_right_moments": 0, "turn_scenes": 9, "frames": 9}))
    D = [str(tmp_path / "d0"), str(tmp_path / "d1")]
    assert ok(gate.material(D)) == [True] and ok(gate.material(D[1:])) == [False]
    with pytest.raises(SystemExit):
        gate.material([str(tmp_path)])


def test_trained():
    base = {"data": ["data/a"], "dir_weight": ["data/a=2"], "epochs": 20, "lr": 3e-4, "init": "x", "out": "y"}
    new = {**base, "data": ["data/a", "data/n"], "epochs": 4, "init": "z", "out": "w", "dir_share": ["data/n=0.1"], "red_rule": "line"}
    assert not gate.trained(base, new, ["data/n=0.1"])
    for k, v in (("epochs", 20), ("data", ["data/a"]), ("dir_share", []), ("dir_weight", []), ("lr", 1e-4), ("red_rule", "entry")):
        assert list(gate.trained(base, {**new, k: v}, ["data/n=0.1"])) == [k]


def test_gate_command(tmp_path):
    """The gate as round32.sh calls it: the last line is the one the script reads."""
    for n, cw in (("base", 40), ("good", 10), ("bad", 30)):
        R = [{**r, "town": k[1], "episode": k[2]} for k, r in res(300, cw=range(cw)).items()]
        (tmp_path / f"{n}.json").write_text(json.dumps({"results": R}))
    f = lambda n: str(tmp_path / f"{n}.json")  # noqa: E731
    run = lambda *a: subprocess.run([sys.executable, str(ROOT / "tools/round32_gate.py"), *a, "--json", f("out")],  # noqa: E731
                                    capture_output=True, text=True, check=True).stdout.splitlines()[-1]
    assert run("scenes", "--res", f("base")) == "gate: ok (1 of 1 met)"
    assert run("turns", "--base", f("base"), "--new", f("good")) == "gate: ok (4 of 4 met)"
    assert run("turns", "--base", f("base"), "--new", f("bad")) == "gate: stop (3 of 4 met)"


# ------------------------------------------------------------------------------------------------ the scripts

def script(name):
    return (ROUNDS / name).read_text().replace("\\\n", " ")


def options(t, name):
    return " ".join(re.findall(rf'^{name}="(?:\${name} )?([^"]*)"', t, re.M))


def test_scripts():
    mac, gpu, old = script("round32.sh"), script("round32_gpu.sh"), script("round28_gpu.sh")
    for t in ("round32.sh", "round32_gpu.sh"):
        subprocess.run(["bash", "-n", str(ROUNDS / t)], check=True)
    order = ("same_code ||", "stage turns_base drive $B", "judge scenes ", "judge scenes2 ", "remote_bg round32_gpu", "stage collect collect", "judge material ",
             "stage push push", "stage turns_mc22p", "stage pull", "stage turns_new drive $N", "judge turns ", "stage rulers", "stage routes", "judge keep ")
    at = [mac.index(x) for x in order]
    assert at == sorted(at)
    # the same scenes on both machines and in the ruler, but for the towns; nothing held out in the training
    assert options(mac, "TS") == options(gpu, "TS")
    a = collect.parse_args(f"{options(mac, 'TS')} --town_style twophase".split())
    assert (a.turn_end, a.crosswalk_spawn) == (evaluate.TURN_SCENE["turn_end"], evaluate.TURN_SCENE["crosswalk_spawn"])
    assert a.route_min == a.route_max == evaluate.SUITE_DEFAULTS["turns"]["route_length"] and a.crosswalks == evaluate.SUITE_DEFAULTS["turns"]["crosswalks"]
    assert (a.town_lo, a.town_hi, a.via_signal) == (0, 400, 1.0) and not re.search(r"\bho\d?_|\bho\d", gpu)
    strip = lambda t: re.sub(r"--ckpt \S+|--device \S+", "", options(t, "G")).split()  # noqa: E731
    assert strip(mac) == strip(gpu) and "--beta_rate 0" in options(mac, "G")
    seeds = re.findall(r"--seed (\d+)", mac + gpu)
    assert len(set(seeds)) == len(seeds) == 4 and not any(re.search(rf"--seed {s}\b", p.read_text()) for s in seeds
                                                          for p in ROUNDS.glob("round*.sh") if "round32" not in p.name)
    # the sets: collected, sent, waited for, trained on
    sets = [re.search(r'^SETS="([^"]*)"', t, re.M)[1].split() for t in (mac, gpu)]
    assert sets[0] == sets[1] and all(f"col {n} " in mac for n in sets[0])
    share = dict(x.split("=") for x in " ".join(re.findall(r'^  S="(?:\$S )?([^"]*)"', gpu, re.M)).split())
    assert set(share) == {f"data/{n}" for n in sets[0] + re.findall(r"^  col (\S+)", gpu, re.M)} and len(share) == 4
    assert sum(map(float, share.values())) == pytest.approx(0.1)
    # mc28p's settings, from mcavg3p's weights, 4 epochs
    T = lambda t: re.findall(r'^\s*T="(?:\$T )?(--.*)"$', t, re.M)  # noqa: E731
    assert T(gpu) == T(old) and "--epochs 4 " in gpu and "--samples_per_epoch 200000 " in gpu and "--init $B " in gpu
    assert "B=runs/keipilot_mcavg3p/last.pt" in gpu and "M28=runs/keipilot_mc28p/last.pt" in gpu


def test_routes_are_the_277():
    s = re.search(r'^ROUTES="([^"]*)"', script("round32.sh"), re.M)[1].split()
    assert sum(len(evaluate.SUITES["parked" if x == "parked_600m" else x]) for x in s) == gate.ROUTES


def test_judge_and_drive(tmp_path):
    """round32.sh's two helpers, with programs of our own behind them: 0 ok, 1 stop, the script ends without a reading."""
    t = (ROUNDS / "round32.sh").read_text()
    body = "\n".join(re.search(rf"^{f}\(\) \{{.*?^\}}", t, re.M | re.S)[0] for f in ("drive", "judge"))
    body += "\n" + re.search(r"^files\(\) .*$", t, re.M)[0]
    (tmp_path / "runs/twopc").mkdir(parents=True)
    (tmp_path / "e").mkdir()
    sh = lambda c: subprocess.run(["bash", "-c", f"E=e H=h W=1 L=\n{body}\n{c}"], cwd=tmp_path, capture_output=True, text=True)  # noqa: E731
    for word, want in (("gate: ok (1 of 1 met)", "got 0"), ("gate: stop (0 of 1 met)", "got 1")):
        assert sh(f"GATE=\"echo '{word}' #\"; g() {{ echo '{word}'; }}; GATE=g; judge x y; echo got $?").stdout.splitlines()[-1] == want
    r = sh("g() { echo nothing; }; GATE=g; judge x y; echo got $?")
    assert r.returncode == 1 and "got" not in r.stdout
    (tmp_path / "e/keipilot_m_h_a.json").write_text("{}")
    r = sh("uv() { echo \"$@\"; }; drive m a parked_600m turns_bj")
    L = r.stdout.splitlines()
    assert len(L) == 2 and "--suite parked --route_length 600 --max_steps 4000" in L[0] and L[0].endswith("--out e/keipilot_m_h_parked_600m.json")
    assert "--suite turns_bj" in L[1]
