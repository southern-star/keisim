"""Round 30 (docs/roadmap.md 2v): the two lines added to round 28's gate, and the two scripts."""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tests")]
import round28_gate as gate  # noqa: E402
from test_round28 import res, rows  # noqa: E402

ROUNDS = ROOT / "docs" / "multicam" / "rounds"


def test_go_is_held_to_the_named_model():
    base, limit = rows(0.03, n=405), rows(0.06, n=405)
    ok = lambda r: gate.go(base, rows(r, n=405), limit)[1]  # noqa: E731
    assert ok(0.03) and ok(0.06) and not ok(0.12)


def test_people_hit():
    base, new = res(range(60), n=60), res(range(58), n=60)
    for i in (58, 59):
        new[0, i, 0] = {"status": "collision_pedestrian", "infractions": [{"type": "pedestrian"}]}
    assert not gate.people(base, new, 1)[1] and gate.people(base, new, 2)[1]
    assert gate.people(new, res(range(60), cw=5, n=60), 0)[1]       # a zebra violation is not a person hit


def script(name):
    return (ROUNDS / name).read_text().replace("\\\n", " ")


def command(text, start):
    return " ".join(re.search(re.escape(start) + r".*", text)[0].split())


def test_scripts_agree():
    mac, gpu = script("round30.sh"), script("round30_gpu.sh")
    for t in ("round30.sh", "round30_gpu.sh"):
        subprocess.run(["bash", "-n", str(ROUNDS / t)], check=True)
    assert "--init $M26 --out runs/keipilot_mc31p --epochs 20 " in command(gpu, "$GPU uv run scripts/train.py")
    assert "M29=runs/keipilot_mc29p/last.pt" in gpu and "--base $M29 " in gpu and "--differ out epochs ||" in gpu
    assert not re.search(r"\bho\d", gpu)
    assert gpu.index("stage train train") < gpu.index("stage kv_mc31p")
    assert mac.index("same_code ||") < mac.index("remote_bg round30_gpu") < mac.index("pull_run runs/keipilot_mc31p")
    old = script("round28_gpu.sh")                                  # the same sets and settings as mc29p's
    pick = lambda t: (re.search(r'^SETS="([^"]+)"', t, re.M)[1], re.findall(r'^\s*T="(?:\$T )?(.*)"$', t, re.M))  # noqa: E731
    assert pick(gpu) == pick(old)


def test_gate_is_round_28s_and_two_more():
    new, old = (command(script(t), "uv run python tools/round28_gate.py gate") for t in ("round30.sh", "round28.sh"))
    for a, b in (("mc31p", "mc29p"), ("E31", "E29"), ("gate_r30", "gate_r28"), (" --go_as keipilot_mc28p --ped_max 1", "")):
        assert a in new
        new = new.replace(a, b)
    assert new == old


def test_routes_are_round_28s():
    f = lambda t, m, e: re.search(r"^routes\(\) \{.*?^\}", script(t), re.M | re.S)[0].replace(m, "M").replace(e, "E")  # noqa: E731
    assert f("round30.sh", "M31", "E31") == f("round28.sh", "M29", "E29")
    k = lambda t: [re.sub(r"mc31p|\$1", "X", x.strip()) for x in script(t).splitlines() if "evaluate.py" in x or "--step_log" in x]  # noqa: E731
    assert k("round30_gpu.sh")[:3] == k("round28_gpu.sh")[:3]
