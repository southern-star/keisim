"""Round 31 (docs/red_stop_round.md): train.py --red_rule, the gate and the two scripts."""
import copy
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "tools"), str(ROOT / "tests")]
import round31_gate as gate  # noqa: E402
from keipilot.data import CF_KEYS, SS_KEYS, DrivingDataset, ShardWriter, load_shards, red_entry_target, write_meta  # noqa: E402
from keisim.config import TL_GREEN, TL_RED, TL_YELLOW  # noqa: E402
from keisim.expert import stop_profile, target_for_speed  # noqa: E402
from test_round28 import res, rows  # noqa: E402
from test_round29 import drives, read  # noqa: E402

ROUNDS = ROOT / "docs" / "multicam" / "rounds"
ok = lambda R: [r[1] for r in R]  # noqa: E731


# ------------------------------------------------------------------------------------------------ the rule

def light(d, st=TL_RED, **k):
    return {"target_nolight": 11.0, "lt_over": False, "lt_d": d, "lt_st": st, "lt_trem": math.nan, "lt_blocked": False,
            "ss_d": math.nan, "ss_go": math.nan, "lt_in": 5.0, **k}


def test_red_rule():
    V = np.arange(0, 11.6, 0.1)
    for d in np.arange(0.1, 45, 0.3):
        for v in V:
            old, new = target_for_speed(v, light(d)), red_entry_target(v, light(d))
            if old < 11.0:                          # it stops already: the same answer
                assert new == old
            elif d + 4.0 > v * v / 12 + 0.3:        # out of reach at the line, not before the junction's entry
                assert new == pytest.approx(min(stop_profile(d - 2.5), 11.0) if stop_profile(d - 2.5) >= 0.3 else 0.0)
            else:                                   # too late for that too: go, as the expert does
                assert new == 11.0
            for lab in (light(d, TL_YELLOW), light(d, TL_GREEN), light(d, 3), light(math.nan, 3), light(d, TL_GREEN, lt_blocked=True)):
                assert red_entry_target(v, lab) == target_for_speed(v, lab)
    # what the rule is for (docs/red_stop_round.md): 6 m before the line at 9 m/s
    assert target_for_speed(9.0, light(6.0)) == 11.0 and red_entry_target(9.0, light(6.0)) == pytest.approx(3.0)


def test_red_rule_past_the_line():
    past = light(math.nan, 3, lt_over=True)
    assert [target_for_speed(v, past) for v in (0, 2.9, 3.0, 4.9)] == [0, 0, 11, 11]
    assert [red_entry_target(v, past) for v in (0, 2.9, 3.0, 4.9, 5.0, 9.0)] == [0, 0, 0, 0, 11, 11]
    # never faster than the old rule, and the old recordings without lt_in take 5 m
    for d in (0.5, 3.0, 8.0):
        assert red_entry_target(8.0, light(d, lt_in=math.nan)) == red_entry_target(8.0, light(d))
        assert red_entry_target(8.0, light(d, target_nolight=0.0)) == 0.0


def shards(path, name, d, n=60):
    rng = np.random.default_rng(0)
    w = ShardWriter(str(path / name), "expert_w00", frames_per_shard=1000)
    for i in range(n):
        w.add(rng.integers(0, 256, (160, 320, 3), dtype=np.uint8), np.zeros((160, 320), np.uint8), cmd=np.int8(1),
              tp=np.array([20.0, 0.0], np.float32), path=np.stack([np.arange(1, 11) * 2.0, np.zeros(10)], 1).astype(np.float32),
              speed=np.float32(11), tl=np.int8(TL_RED), v=np.float32(9), reason=np.int8(0), town=np.int32(1), episode=np.int64(i // 10),
              step=np.int32(2 * (i % 10)), weather=np.int8(0), virtual=np.bool_(False), target_nolight=np.float32(11),
              lt_over=np.bool_(False), lt_d=np.float32(d), lt_st=np.int8(TL_RED), lt_trem=np.float32(np.nan), lt_blocked=np.bool_(False),
              lt_in=np.float32(5))
    w.flush()
    write_meta(str(path / name), label_version=9)
    return str(path / name)


def test_dataset(tmp_path):
    data, _ = load_shards([shards(tmp_path, "a", 6.0, 10)], with_prev=False)
    speed = lambda **k: float(DrivingDataset(data, np.arange(10), train=False, **k)[0]["speed"])  # noqa: E731
    assert speed() == speed(red_rule="line") == 11.0 and speed(red_rule="entry") == pytest.approx(3.0)
    with pytest.raises(KeyError):
        speed(red_rule="x")
    assert target_for_speed(9.0, {k: data[k][0] for k in CF_KEYS + SS_KEYS}) == 11.0        # the data stay as they are


def test_train_red_rule(tmp_path):
    d = shards(tmp_path, "a", 6.0)

    def run(out, *extra):
        cmd = [sys.executable, str(ROOT / "scripts" / "train.py"), "--data", d, "--out", str(tmp_path / out), "--epochs", "1", "--bs", "4",
               "--workers", "1", "--max_iters", "2", "--device", "cpu", "--speed_input", "--cf_prob", "0.5", "--val_frac", "0.2", *extra]
        return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=ROOT, env={**os.environ, "OMP_NUM_THREADS": "2"})
    jobs = [run("off"), run("on", "--red_rule", "entry")]
    out = [j.communicate()[0] for j in jobs]
    assert [j.returncode for j in jobs] == [0, 0], out
    assert "red rule" not in out[0]
    n, own, other = map(int, re.search(r"red rule entry: of (\d+) training frames.*differs in (\d+) at their own speed, in (\d+) at a random", out[1]).groups())
    assert n == own == 50 and 0 < other < 50
    import torch
    assert [torch.load(tmp_path / k / "last.pt", map_location="cpu", weights_only=False)["args"]["red_rule"] for k in ("off", "on")] == ["line", "entry"]


# ------------------------------------------------------------------------------------------------ the gate

def lights(held=20, late=20, green=230, soon=0, left=0):
    """24 lanes x 6 towns x 2 pictures: so many over the line, the others stand 1.5 m before it."""
    out = []
    for kind, over in (("held", held), ("late", late), ("green", green)):
        k = 0
        for place in gate.REAL + ("training:1",):
            for same in ("all", "now"):
                for lane in range(20):
                    o = {"place": place, "same": same, "kind": kind, "lane": lane, "end": "stood", "d": 1.5}
                    if place in gate.REAL:
                        if k < over:
                            o.update(end="passed", d=-3.1)
                        elif kind == "held" and k >= 240 - soon:
                            o.update(d=8.1)
                        elif kind == "held" and k >= 240 - soon - left:
                            o.update(end="left", d=20)
                        k += 1
                    else:
                        o.update(end="passed", d=-3.1)         # the training town is printed, not judged
                    out.append(o)
    return out


def test_stop():
    base = lights(held=50, late=50)
    judge = lambda **k: ok(gate.stop(base, lights(**k)))  # noqa: E731
    assert judge(held=12, late=50, green=230, soon=9) == [True] * 4
    assert judge(held=13, late=50) == [False, True, True, True]
    assert judge(held=12, late=55) == [True] * 4 and judge(held=12, late=56) == [True, False, True, True]          # 5 worse: p = 0.06; 6: 0.03
    assert judge(held=12, soon=10) == [True, True, False, True]
    assert judge(held=12, green=225) == [True] * 4 and judge(held=12, green=224) == [True, True, True, False]
    assert judge(held=12, late=0, green=240) == [True] * 4                                                          # clearly better is fine
    a, b = lights(late=50), lights(late=60)                                 # lanes that changed the other way count against it
    for o in [o for o in b if o["kind"] == "late" and o["place"] in gate.REAL][:4]:
        o.update(end="stood", d=1.5)
    assert gate.changed(gate.approaches(a), gate.approaches(b), "late") == (4, 10) and ok(gate.stop(a, b))[1]      # p = 0.18
    for o in [o for o in b if o["kind"] == "late" and o["place"] in gate.REAL][:50]:
        if o["lane"]:
            o.update(end="left", d=20)
    assert gate.changed(gate.approaches(a), gate.approaches(b), "late") == (1, 10) and not ok(gate.stop(a, b))[1]  # left: not compared
    assert judge(held=11, left=19) == [True] * 4 and judge(held=12, left=19) == [False, True, True, True]      # 11 and 12 of 221
    with pytest.raises(SystemExit):
        gate.stop(base, lights()[:-1])                                      # an approach is missing
    for bad in (lights() + lights()[:1], [o for o in lights() if o["place"] != "ginza"]):
        with pytest.raises(SystemExit):
            gate.stop(bad, bad)                                             # one twice; a town missing in both


def test_keep():
    base, mid = read(46, 28, 1.4, 8, 9), read(as_green=3)
    k = "people sim moving"
    R = {k: rows(0.10, n=400)}
    judge = lambda new=None, r=0.12: ok(gate.keep(base, mid, new or read(as_green=3), R, {k: rows(r, n=400)}))  # noqa: E731
    assert judge() == [True] * 5 and judge(read(as_green=3, speed=9)) == [True] * 5         # the target speed is not judged: the rule moves it
    for i, bad in enumerate((dict(red=89), dict(green=89), dict(ghosts=9), dict(as_green=4))):
        assert judge(read(**{"as_green": 3, **bad})) == [j != i for j in range(5)]
    assert judge(r=0.40) == [True] * 4 + [False]


def test_towns():
    base, tb = drives(red=2, done=5)
    mid, _ = drives(red=3, now_red=2)

    def judge(hits=None, **k):
        new, tn = drives(**{"all_stand": 15, "all_kmh": 18.0, "red": 2, **k})
        if hits is not None:
            new[hits]["r"]["hits"] = 1
        return ok(gate.towns(base, mid, new, tb, tb, tn))
    assert judge() == [True] * 5
    for i, bad in ((0, dict(red=3)), (0, dict(now_red=1)), (1, dict(hits=0)), (1, dict(hits=3)), (2, dict(all_stand=16)), (3, dict(now_kmh=20.9)),
                   (4, dict(done=11))):
        assert judge(**bad) == [j != i for j in range(5)], bad
    with pytest.raises(SystemExit):
        gate.towns(base, mid[:-1], base, tb, tb, tb)


def test_trained():
    base = {"data": ["data/a", "data/t"], "dir_weight": ["data/a=2"], "epochs": 4, "init": "x", "out": "y", "dir_share": ["data/t=0.2"]}
    new = {**base, "init": "y", "out": "z", "dir_share": ["data/t=0.1"], "red_rule": "entry"}
    assert not gate.trained(base, new, "data/t", 0.1)
    for k, v in (("epochs", 5), ("data", ["data/t"]), ("dir_share", ["data/t=0.2"]), ("red_rule", "line"), ("dir_weight", [])):
        assert list(gate.trained(base, {**copy.deepcopy(new), k: v}, "data/t", 0.1)) == [k]


def test_gate_command(tmp_path):
    """The gate as round31.sh calls it: the last line is the one the script reads."""
    import json
    for n, d in (("base", lights(held=50, late=50)), ("good", lights(held=5)), ("bad", lights(held=30))):
        (tmp_path / f"{n}.json").write_text(json.dumps(d))
    for n, word in (("good", "gate: ok (4 of 4 met)"), ("bad", "gate: stop (3 of 4 met)")):
        r = subprocess.run([sys.executable, str(ROOT / "tools/round31_gate.py"), "stop", "--base", str(tmp_path / "base.json"), "--new",
                            str(tmp_path / f"{n}.json"), "--json", str(tmp_path / "out.json")], capture_output=True, text=True, check=True)
        assert r.stdout.splitlines()[-1] == word
    cw, p = res(range(60), cw=7, n=60), res(range(26), n=40)
    assert ok(gate.r29.routes((cw, cw), (p, p))) == [True, True]


# ------------------------------------------------------------------------------------------------ the scripts

def script(name):
    return (ROUNDS / name).read_text().replace("\\\n", " ")


def test_scripts():
    mac, gpu, old, old_gpu = (script(f"round{n}.sh") for n in ("31", "31_gpu", "29", "29_gpu"))
    for t in ("round31.sh", "round31_gpu.sh"):
        subprocess.run(["bash", "-n", str(ROUNDS / t)], check=True)
    order = ("same_code ||", "since $O/towns_mc22p", "remote_bg round31_gpu", "stage base_stop approach mc30p", "stage base_town22 town mc22p keipilot_mc ||",
             "stage base_town30 town mc30p keipilot_mc30p", "stage pull", "stage stop approach mc32p",
             "gate A", "stage read", "stage rulers", "gate B", "stage towns towns mc32p", "gate C", "stage routes routes mc32p", "gate D")
    at = [mac.index(x) for x in order]
    assert at == sorted(at)
    assert "collect.py" not in mac + gpu and "push_set" not in mac and not re.search(r"\bho_|\bho\d", gpu)      # nothing new, nothing held out
    # mc30p's settings, but for the two that change
    T = lambda t: re.findall(r'^\s*T="(?:\$T )?(.*)"$', t, re.M)  # noqa: E731
    assert T(gpu) == T(old_gpu) and "--epochs 4 " in gpu and "--samples_per_epoch 200000 " in gpu
    assert "SHARE=0.1" in gpu and "--dir_share $TOWN=$SHARE --red_rule entry" in gpu and "--init $M30 " in gpu
    # the drives and the routes as in round 29
    body = lambda t, f: re.search(rf"^{f}\(\) \{{.*?^\}}", t, re.M | re.S)[0]  # noqa: E731
    f = lambda t: re.findall(r"--suite.*?--out|--sidewalk_bikes[^\"]*", body(t, "routes"))  # noqa: E731
    g = lambda t: re.findall(r"--only same.*?--at 4|--seeds.*?--at 4", t)  # noqa: E731
    assert f(mac) == f(old) and len(f(mac)) == 4 and sorted(g(mac)) == sorted(g(old)) and len(g(mac)) == 2
    assert body(mac, "drive").replace("uv run python tools/round29_gate.py", "$GATE") == body(old, "drive")


def test_since(tmp_path):
    """round31.sh takes round 29's drives only while what they ran on has not changed; the new tool beside it does not count."""
    f = re.search(r"^since\(\) \{.*?^\}", (ROUNDS / "round31.sh").read_text(), re.M | re.S)[0]
    sh = lambda c: subprocess.run(["bash", "-c", c], cwd=tmp_path, capture_output=True, text=True)  # noqa: E731
    G = "git -c user.name=t -c user.email=t@t"
    assert sh(f"git init -q . && mkdir -p web/next/tools && echo 1 > web/app.js && git add . && {G} commit -qm a && git rev-parse HEAD > ../x.commit "
              f"&& echo 1 > web/next/tools/stop.mjs && git add . && {G} commit -qm b").returncode == 0
    check = f"{f}\nsince ../x web ':!web/next/tools/stop.mjs' ':!web/next/src/world/training'"
    assert "since $O/towns_mc22p web ':!web/next/tools/stop.mjs' ':!web/next/src/world/training' ||" in script("round31.sh")
    sh(f"mkdir -p web/next/src/world/training && echo 1 > web/next/src/world/training/builder.js && git add . && {G} commit -qm t")
    assert sh(check).returncode == 0 and sh(f"{f}\nsince ../x web").returncode == 1
    sh(f"echo 2 > web/app.js && git add . && {G} commit -qm c")
    assert sh(check).returncode == 1
