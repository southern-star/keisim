"""Round 29 (docs/roadmap.md 2w): train.py --dir_share, the ruler of the training town's pictures, the gate and the two
scripts."""
import copy
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "tools"), str(ROOT / "tests")]
import next_read_report as nr  # noqa: E402
import round29_gate as gate  # noqa: E402
from test_round28 import res, rows  # noqa: E402
from train import dir_shares  # noqa: E402

ROUNDS = ROOT / "docs" / "multicam" / "rounds"
ok = lambda R: [r[1] for r in R]  # noqa: E731


# ------------------------------------------------------------------------------------------------ the samples

def test_dir_shares():
    w, src = np.array([1.0, 2, 3, 4, 5, 6, 7]), np.array([0, 0, 1, 1, 2, 2, 2])
    train = np.array([1, 1, 1, 0, 1, 1, 0], bool)
    files = ["d/a/x.npz", "d/b/x.npz", "d/c/x.npz"]
    got = dir_shares(w, train, src, files, ["d/b=0.2", "d/c/=0.3"])
    new = w.copy()
    for f, m in got.values():
        new[m] *= f
    share = lambda k: new[train & (src == k)].sum() / new[train].sum()  # noqa: E731
    assert [round(share(k), 9) for k in (0, 1, 2)] == [0.5, 0.2, 0.3]
    assert (new[:2] == w[:2]).all() and new[3] / w[3] == new[2] / w[2]       # the others as they were; one factor per set
    for bad in (["d/b=0"], ["d/b=0.5", "d/c=0.5"], ["d/none=0.1"]):
        with pytest.raises(SystemExit):
            dir_shares(w, train, src, files, bad)


def test_train_dir_share(tmp_path):
    """A set of the new renderer beside an old one: train.py takes both and prints the share it was asked for."""
    from keipilot.data import ShardWriter, write_meta
    rng = np.random.default_rng(0)
    for name, eps, mood in (("old", 8, 0), ("training_town", 4, 11)):
        w = ShardWriter(str(tmp_path / name), "expert_w00", frames_per_shard=1000)
        for ep in range(eps):
            for step in range(0, 20, 2):
                w.add(rng.integers(0, 256, (160, 320, 3), dtype=np.uint8), np.zeros((160, 320), np.uint8), cmd=np.int8(1),
                      tp=np.array([20.0, 0.0], np.float32), path=np.stack([np.arange(1, 11) * 2.0, np.zeros(10)], 1).astype(np.float32),
                      speed=np.float32(5), tl=np.int8(3), v=np.float32(4), reason=np.int8(0), town=np.int32(mood), episode=np.int64(ep),
                      step=np.int32(step), weather=np.int8(mood), virtual=np.bool_(False))
        w.flush()
        write_meta(str(tmp_path / name), label_version=9, renderer="next" if mood else "keisim")

    def run(out, *extra):
        cmd = [sys.executable, str(ROOT / "scripts" / "train.py"), "--data", str(tmp_path / "old"), str(tmp_path / "training_town"),
               "--out", str(tmp_path / out), "--epochs", "1", "--bs", "4", "--workers", "1", "--max_iters", "2", "--device", "cpu",
               "--speed_input", "--val_frac", "0.2", "--samples_per_epoch", "40", *extra]
        r = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, env={**os.environ, "OMP_NUM_THREADS": "2"})
        assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
        return r.stdout
    assert "of the samples" not in run("off")
    line = [x for x in run("on", "--dir_share", f"{tmp_path / 'training_town'}=0.2").splitlines() if "of the samples" in x]
    n = int(re.search(r"for (\d+) training frames, 20% of the samples", line[0])[1])
    assert f"each drawn {0.2 * 40 / n:.2f} times" in line[0]


# ------------------------------------------------------------------------------------------------ A, B

def test_summary():
    r = {"v": np.array([0.5, 5, 0, 3]), "lab_v": np.array([3.0, 5, 0, 0]), "ego": np.array([0.0, 5, 0, 2]), "path": np.ones(4),
         "tl": np.array([0, 0, 2, 3]), "lab_tl": np.array([2, 0, 0, 3]), "dist": np.array([10.0, 20, 14.9, np.inf]), "mood": np.array([10, 10, 11, 11])}
    s = nr.summary(r)
    assert s["all"]["go"] == [1, 1] and s["all"]["stop"] == [1, 1] and s["all"]["speed"] == pytest.approx(5.5 / 4)
    assert nr.rate(s["near"]["0-15"], nr.RED, nr.RED) == (0, 1) and nr.rate(s["near"]["15-30"], nr.RED, nr.RED) == (1, 1)
    assert nr.rate(s["all"]["lights"], nr.RED, nr.GREEN) == (1, 2) and nr.rate(s["near"]["0-15"], nr.GREEN, nr.GREEN) == (0, 1)
    assert set(s["moods"]) == {"10", "11"}


def read(red=95, green=95, speed=0.6, ghosts=5, as_green=1):
    t = [[0] * 5 for _ in range(5)]
    t[0][0], t[0][3], t[2][2], t[2][3] = red, 100 - red, green, 100 - green
    a = [[0] * 5 for _ in range(5)]
    a[0][0], a[0][2], a[3][3], a[3][0] = 100 - as_green, as_green, 100 - ghosts, ghosts
    return {"near": {"0-15": t}, "all": {"speed": speed, "lights": a}}


def test_pictures():
    base = read(46, 28, 1.4, 8, 9)
    assert ok(gate.pictures(base, read())) == [True] * 5
    assert ok(gate.pictures(base, read(red=90, green=90, speed=0.7, ghosts=8))) == [True] * 5
    for k, bad in enumerate((dict(red=89), dict(green=89), dict(speed=0.71), dict(ghosts=9), dict(as_green=2))):
        assert ok(gate.pictures(base, read(**bad))) == [i != k for i in range(5)]


def test_keep():
    k = "people sim moving"
    base = {k: rows(0.10, n=400)}
    assert ok(gate.keep(base, {k: rows(0.12, n=400)})) == [True] and ok(gate.keep(base, {k: rows(0.40, n=400)})) == [False]


# ------------------------------------------------------------------------------------------------ C, D

def drives(all_stand=30, all_kmh=14.0, now_kmh=22.0, red=0, now_red=0, done=12, failed=None):
    def r(**k):
        return {"sec": 100, "stand": 0, "kmh": 20.0, "red": 0, "hits": 0, "again": 0, "done": 0, **k}
    real = [{"place": f"p{c}", "q": "", "same": s, "run": n, "r": r(stand=all_stand if s else 1, kmh=all_kmh if s else now_kmh)}
            for c in range(14) for s in ("", "all") for n in range(3)]
    real[3]["r"]["red"], real[0]["r"]["red"] = red, now_red
    if failed is not None:
        real[failed]["r"] = {"failed": "x"}
    town = [{"quarter": q, "seed": s, "same": m, "r": r(done=int(4 * q + s <= done))} for q in range(4) for s in (1, 2, 3, 4) for m in ("all", "none")]
    return real, town


def test_towns():
    base, tb = drives(red=2, done=5)
    def judge(**k):
        new, tn = drives(**{"all_stand": 15, "all_kmh": 18.0, **k})
        return ok(gate.towns(base, new, tb, tn))
    assert judge() == [True] * 6 and judge(red=2) == [True] * 6
    for k, bad in enumerate((dict(all_stand=16), dict(all_kmh=14.0), dict(red=3), dict(now_kmh=20.9), dict(now_red=1), dict(done=11))):
        assert judge(**bad) == [i != k for i in range(6)], bad
    with pytest.raises(SystemExit):
        gate.towns(base, drives(failed=5)[0], tb, tb)
    with pytest.raises(SystemExit):
        gate.towns(base, base[:-1], tb, tb)


def test_mend():
    real, _ = drives(failed=5)
    good, _ = drives()
    out, bad = gate.mend(real, [])
    assert bad == ["p0"] and out == real
    out, bad = gate.mend(real, [good[5]])
    assert bad == [] and gate.whole(out, 84) and out[:5] == real[:5]


def test_routes():
    base = res(range(26), n=40)
    cw = res(range(60), cw=7, n=60)
    assert ok(gate.routes((cw, cw), (base, res(range(22), n=40)))) == [True, True]             # 4 worse, none better: p = 0.125
    assert ok(gate.routes((cw, res(range(60), cw=13, n=60)), (base, res(range(20), n=40)))) == [False, False]     # 6 and 0: p = 0.03
    assert ok(gate.routes((cw, res(range(60), cw=0, n=60)), (base, res(range(40), n=40)))) == [True, True]


def test_trained():
    base = {"data": ["data/a"], "dir_weight": ["data/a=2"], "epochs": 4, "init": "x", "out": "y"}
    new = {**base, **gate.OFF, "data": ["data/a", "data/t"], "init": "y", "out": "z", "dir_share": ["data/t=0.2"]}
    assert not gate.trained(base, new, "data/t", 0.2)
    for k, v in (("epochs", 5), ("give_soon", 1.0), ("data", ["data/t"]), ("dir_share", ["data/t=0.3"]), ("dir_weight", [])):
        assert list(gate.trained(base, {**copy.deepcopy(new), k: v}, "data/t", 0.2)) == [k]


# ------------------------------------------------------------------------------------------------ the scripts

def script(name):
    return (ROUNDS / name).read_text().replace("\\\n", " ")


def test_scripts():
    mac, gpu = script("round29.sh"), script("round29_gpu.sh")
    for t in ("round29.sh", "round29_gpu.sh"):
        subprocess.run(["bash", "-n", str(ROUNDS / t)], check=True)
    order = ("same_code ||", "stage collect_ho", "stage read_base", "stage collect col", "stage push", "remote_bg round29_gpu",
             "stage base_towns", "stage pull", "gate A", "gate B", "stage towns towns mc30p", "gate C", "stage routes routes mc30p", "gate D")
    at = [mac.index(x) for x in order]
    assert at == sorted(at)
    # the held-out towns and the material's never meet; the held-out set never goes to the PC that trains
    a, b = (list(map(int, re.search(rf"{n} --training_towns (\d+) (\d+)", mac).groups())) for n in ("ho_training_town", "col training_town"))
    assert a == [1, 9] and b == [10, 209]
    assert "push_set data/training_town " in mac and mac.count("push_set") == 1 and not re.search(r"\bho_|\bho\d", gpu)
    # mc22p's settings, as round21_gpu.sh gave them
    T = lambda t: re.findall(r'^\s*T="(?:\$T )?(.*)"$', t, re.M)  # noqa: E731
    assert T(gpu) == T(script("round21_gpu.sh")) and "--epochs 4 " in gpu and "--samples_per_epoch 200000 " in gpu
    assert "SHARE=0.2" in gpu and "--dir_share $NEW=$SHARE" in gpu and "--init $M22 " in gpu
    f = lambda t: re.findall(r"--suite.*?--out|--sidewalk_bikes[^\"]*", re.search(r"^routes\(\) \{.*?^\}", script(t), re.M | re.S)[0])  # noqa: E731
    assert f("round29.sh") == f("round26.sh")


def drive_function(tmp_path, places):
    """round29.sh's drive with a tool that fails at first; -> (exit status, the tool's calls)"""
    body = re.search(r"^drive\(\) \{.*?^\}", (ROUNDS / "round29.sh").read_text(), re.M | re.S)[0]
    (tmp_path / "web/next").mkdir(parents=True)
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin/node").write_text(f"""#!{sys.executable}
import json, os, sys
a = sys.argv[2:]; out = a[a.index("--out") + 1]
open("{tmp_path}/calls", "a").write(" ".join(a[:a.index("--out")]) + "\\n")
again = out.endswith(".again")
json.dump([dict(place=p, q="", same="", run=0, r=dict(failed="x") if p in ({places!r} if again else ["b", "c"]) else dict(sec=1)) for p in "abc"], open(out, "w"))
""")
    (tmp_path / "bin/node").chmod(0o755)
    r = subprocess.run(["bash", "-c", f'TOP={tmp_path}; GATE="{sys.executable} {ROOT}/tools/round29_gate.py"; {body}\ndrive gaps out.json --runs 3'],
                       cwd=tmp_path, env={**os.environ, "PATH": f"{tmp_path}/bin:{os.environ['PATH']}"})
    return r.returncode, (tmp_path / "calls").read_text().splitlines()


def test_drive_again(tmp_path):
    assert drive_function(tmp_path / "a", []) == (0, ["--runs 3", "b c --runs 3"])
    assert (tmp_path / "a/out.json").exists()
    rc, calls = drive_function(tmp_path / "b", ["c"])
    assert rc == 1 and len(calls) == 2 and not (tmp_path / "b/out.json").exists()
