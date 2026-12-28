"""Round 27 (docs/roadmap.md 2t): the rulers' moments and intervals, which numbers count, the gate, the frozen sets,
train.py's refusal of held-out sets, and the two scripts."""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "tools")]
import round27_gate as gate  # noqa: E402
import ruler_report as rr  # noqa: E402

ROUNDS = ROOT / "docs" / "multicam" / "rounds"


def rows(rate, n=200, seed=0, eps=50):
    """n moments in eps episodes, missed with probability `rate`; the same seed misses the same moments first."""
    u = np.random.default_rng(seed).random(n)
    return [(i % eps, float(u[i] < rate), 3) for i in range(n)]


def model(rate, seed=0, **other):
    return {k: rows(other.get(k.replace(" ", "_"), rate), seed=seed) for k in rr.MAIN + rr.WATCH}


def test_cuts():
    #                 moving stop, the next frame of it, a later moment, standing wait, standing go, other reason, slow
    d = {"v": np.array([3.0, 2.0, 4.0, 0.0, 0.0, 3.0, 3.0]), "speed": np.array([0.0, 0.0, 0.0, 0.0, 5.0, 0.0, 1.5]),
         "reason": np.array([9, 3, 9, 9, 0, 4, 9]), "town": np.full(7, 500), "episode": np.full(7, 1),
         "step": np.array([10, 12, 80, 90, 130, 140, 200])}
    c = rr.cuts("people", "sim", d, [None] * 7, ["a"] * 7)
    assert {k.split()[-1]: v[0].tolist() for k, v in c.items()} == {"moving": [0, 1, 2], "standing": [3], "go": [4]}
    assert len(set(c["people sim moving"][1])) == 2
    assert rr.cuts("light", "kv", d, [None] * 7, ["a"] * 7)["light kv moving"][0].tolist() == [5]


def test_failures_and_moments():
    o = {"speed": np.array([0.2, 1.2, 3.0]), "tta": np.array([7.0, 3.0, 5.5])}
    assert rr.failures("people sim moving", o).tolist() == [0, 1, 1]
    assert rr.failures("parked sim go", o).tolist() == [1, 0, 0]
    assert rr.failures("give sim miss", o).tolist() == [1, 0, 0]
    assert rr.failures("give sim false", o).tolist() == [0, 1, 0]
    assert rr.by_moment([0, 1, 1], [0, 0, 1], [4, 4, 4]) == [(4, 0.5, 2), (4, 1.0, 1)]     # each moment counts once


def test_the_same_draws_make_the_difference_narrower():
    a, b = rows(0.30), rows(0.20)
    d = rr.diff("people sim moving", a, b)
    own = [np.diff(rr.span(rr.draw("people sim moving", r)))[0] for r in (a, b)]
    assert d["diff"] < 0 and d["ci95"][1] < 0
    assert np.diff(d["ci95"])[0] < 0.8 * min(own)
    assert d["ci99"][0] < d["ci95"][0] and d["ci99"][1] > d["ci95"][1]
    assert rr.diff("x", a, a)["ci99"] == (0.0, 0.0)
    with pytest.raises(SystemExit):
        rr.diff("x", a, b[:-1])


def test_only_numbers_that_follow_the_driving_count():
    a = model(0.3)
    use = lambda **k: [n for n, (ok, _) in gate.select(a, model(0.3, **k)).items() if ok]  # noqa: E731
    free = ["give sim miss", "light sim moving", "light kv moving"]
    assert use() == free                                                    # no difference: only watched
    assert set(use(people_sim_moving=0.45, parked_sim_go=0.15, parked_kv_go=0.15)) == {
        *free, "people sim moving", "parked sim go", "parked kv go"}
    assert use(people_sim_moving=0.15, parked_sim_go=0.45) == free          # a difference against the driving
    assert use(people_kv_moving=0.45) == free and use(people_kv_moving=0.15) == free
    assert set(gate.DROVE) < set(rr.MAIN)


def test_ruler_gate():
    use = list(rr.MAIN)
    words = lambda new, noise: [ok for _, ok, _ in gate.ruler(use, model(0.40), new, noise)]  # noqa: E731
    assert words(model(0.25), model(0.38)) == [True] * 3
    assert words(model(0.38), model(0.40)) == [False, True, True]           # too little
    assert words(model(0.25), model(0.30)) == [True, False, True]           # the seed alone does as much
    assert words(model(0.25, drive_sim_path=0.6), model(0.38)) == [True, True, False]
    assert words(model(0.55), model(0.40)) == [False, False, False]
    assert not gate.ruler(use, model(0.4), model(0.4), model(0.4))[1][1]


def test_drive_gate():
    def res(ok, bad=()):
        return {(0, i, 0): {"status": "success" if i in ok else "blocked",
                            "infractions": [{"type": "vehicle"}] if i in bad else []} for i in range(100)}
    words = lambda b, n: [ok for _, ok, _ in gate.drive(b, n)[0]]  # noqa: E731
    base = res(range(80), range(10))
    assert words(base, res(range(80), range(10))) == [True, True]
    assert words(base, res(range(70), range(10))) == [False, True]
    assert words(base, res(range(80), range(20))) == [True, False]
    assert words(base, res(range(77), range(12))) == [True, True]           # 3 worse, none better: may be chance
    assert words(base, res(range(95), ())) == [True, True]


def test_recipe():
    base = {"lr": 1, "epochs": 4, "out": "a"}
    assert gate.recipe(base, {"lr": 1, "epochs": 20, "out": "b"}, ["out", "epochs"]) == {}
    assert gate.recipe(base, {"lr": 2, "epochs": 4, "out": "b", "new": 1}, ["out"]) == {"lr": (1, 2), "new": (None, 1)}


def test_frozen_sets(tmp_path):
    root = tmp_path / "data"
    for n in {n for v in rr.SETS.values() for n in v}:
        (root / n).mkdir(parents=True)
        (root / n / ".done").write_text("abc\n")
        (root / n / "w00.npz").write_bytes(n.encode())
    sets = {n: rr.describe(str(root / n)) for k in rr.SETS for n in rr.names(k, str(root))}
    f = tmp_path / "sets.json"
    f.write_text(json.dumps({"root": str(root), "sets": sets}))
    assert rr.frozen(str(f))[1] == rr.frozen(str(f))[1]
    more = root / "ho27_tl_tp_x1"
    more.mkdir()
    rr.frozen(str(f))                               # still being collected: not read
    (more / ".done").write_text("abc\n")
    with pytest.raises(SystemExit):
        rr.frozen(str(f))
    (more / ".done").unlink()
    (root / "ho27_pk_rt" / "w00.npz").write_bytes(b"other")
    with pytest.raises(SystemExit):
        rr.frozen(str(f))


def test_nothing_read_before_the_choice(tmp_path):
    (tmp_path / "keipilot_new.json").write_text("{}")
    r = subprocess.run([sys.executable, str(ROOT / "tools" / "round27_gate.py"), "select", "--dir", str(tmp_path), "--a", "a",
                        "--b", "b", "--not_yet", "keipilot_new", "--json", str(tmp_path / "use.json")], capture_output=True, text=True)
    assert r.returncode and "read before the numbers were chosen" in r.stderr and not (tmp_path / "use.json").exists()


@pytest.mark.parametrize("path", ["data/ho27_tl_tp", "data/ho9_gw_sapporo/"])
def test_train_refuses_held_out_sets(path):
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "train.py"), "--data", "data/other", path], cwd=ROOT,
                       capture_output=True, text=True)
    assert r.returncode and "never trained on" in r.stderr


def script_recipes(tmp_path):
    """{set: its collect.py arguments}, from round27.sh's own functions."""
    text = (ROUNDS / "round27.sh").read_text()
    part = text[text.index('C="--rig'):text.index("col() {")]
    names = sorted({n for v in rr.SETS.values() for n in v} - set(rr.FIXED))
    (tmp_path / "r.sh").write_text(part + "".join(f"\necho {n} $(recipe {n})" for n in names) + "\n")
    out = subprocess.run(["bash", str(tmp_path / "r.sh")], capture_output=True, text=True, check=True).stdout
    return {line.split()[0]: line.split()[1:] for line in out.splitlines()}


def test_new_sets(tmp_path):
    from collect import parse_args
    r = script_recipes(tmp_path)
    assert len(r) == 12
    text = (ROUNDS / "round27.sh").read_text()
    assert all(re.search(rf"pair .*\b{n}\b", text) for n in r)
    seeds = set()
    for n, argv in r.items():
        a = parse_args(argv)
        assert argv[-2] == "--seed" and (a.town_lo, a.town_hi) == (500, 900)
        assert (a.renderer == "keiview") == n.endswith("_kv")
        assert not a.ego_cross_rate and not a.virtual_prob and not getattr(a, "ckpt", None)
        seeds |= {a.seed + 100 * k for k in range(4)}
    assert len(seeds) == 48                         # the added ones (_x1 to _x3) have their own seeds


def test_scripts_agree():
    mac, gpu = (ROUNDS / "round27.sh").read_text(), (ROUNDS / "round27_gpu.sh").read_text()
    for t in ("round27.sh", "round27_gpu.sh"):
        assert os.access(ROUNDS / t, os.X_OK) == os.access(ROUNDS / t.replace("27", "26"), os.X_OK)
        subprocess.run(["bash", "-n", str(ROUNDS / t)], check=True)
    assert not re.search(r"\bho\d", gpu)                                    # no ruler near a training
    assert "train mc28p epochs --epochs 20 " in gpu and "--epochs 4 --seed 1 --split_seed 0" in gpu
    assert gpu.index("mc27ps1/DONE") < gpu.index("mc28p/DONE")
    assert mac.index("round27_gate.py select") < mac.index("read_models mc27ps1 mc28p")
    old = (ROUNDS / "round26_gpu.sh").read_text()
    want = " ".join(re.findall(r'^\s*T="(?:\$T )?(.*)"$', old, re.M)).split()
    got = " ".join(re.findall(r'^\s*T="(?:\$T )?(.*)"$', gpu, re.M)).split()
    assert got == [x for x in want if x in got] and "--tl_visible" in got


STUBS = r'''
mkdir -p data logs; R=.
uv() {
  local s="$*" n
  case "$s" in
    *collect.py*) echo "${s##*--seed }" >> calls; mkdir -p "${s##*--out }"; [[ $KIND != fail || "$s" != *"--seed 5402 "* ]];;
    *ruler_report.py*) n=$(($(cat n 2>/dev/null || echo 0) + 1)); echo $n > n
      case $KIND in
        two) [ $n -ge 3 ] && echo "count: ok" || echo "count: short ho27_tl_tp_kv ho27_tl_bj_kv";;
        never) echo "count: short ho27_tl_tp ho27_tl_bj";;
        old) echo "count: short ho26_cw_tp ho26_cw_bj";;
      esac;;
  esac
}
git() { echo commit; }
'''


@pytest.mark.parametrize("kind, done, seeds", [
    ("two", "0 0", [5401, 5402, 5511, 5512, 5611, 5612]),               # enough after two more collections
    ("never", "0 1", [5401, 5402, 5501, 5502, 5601, 5602, 5701, 5702]),  # three more at most, then stop
    ("old", "0 1", [5401, 5402]),                                       # rounds 23 and 26's sets are not added to
    ("fail", "1 1", None)])                                             # one of a pair fails: the pair fails
def test_collecting_more(tmp_path, kind, done, seeds):
    """round27.sh's own functions, with stand-ins for collect.py and the count."""
    text = (ROUNDS / "round27.sh").read_text()
    part = text[text.index('C="--rig'):text.index("hold() {")] + text[text.index("freeze() {"):text.index("if [ ! -s $R/sets.json ]")]
    (tmp_path / "t.sh").write_text(f"KIND={kind}\n{STUBS}\n{part}\npair ho27_tl_tp ho27_tl_bj; a=$?\n"
                                   "[ $KIND = fail ] && b=1 || { freeze >/dev/null; b=$?; }\necho $a $b\n")
    r = subprocess.run(["bash", "t.sh"], cwd=tmp_path, capture_output=True, text=True)
    assert r.stdout.split("\n")[-2] == done, r.stderr
    calls = sorted((tmp_path / "calls").read_text().split("\n")[:-1])
    if seeds:
        assert [int(c.split()[0]) for c in calls] == seeds
        assert all((tmp_path / c.split()[-1] / ".done").read_text() == "commit\n" for c in calls)
    else:
        assert (tmp_path / "data/ho27_tl_tp/.done").exists() and not (tmp_path / "data/ho27_tl_bj/.done").exists()
