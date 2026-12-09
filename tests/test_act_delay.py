"""evaluate.py --act_delay N (docs/raspi.md M4): a driving agent's action reaches the car N control steps late, full
brake until the first arrives. Needs onnxruntime and runs/keipilot.onnx (KEIPILOT_ONNX), else skips."""
import json
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ONNX = os.environ.get("KEIPILOT_ONNX", os.path.join(ROOT, "runs", "keipilot.onnx"))


def _speeds(tmp_path, n):
    """The ego's speed before each of the first 15 steps of 1000:9000 with --act_delay n."""
    logs = tmp_path / f"steps{n}"
    r = subprocess.run([sys.executable, "scripts/evaluate.py", "--agent", "onnx", "--onnx", ONNX, "--rig", "front",
                        "--onnx_threads", "2", "--workers", "1", "--only", "1000:9000", "--max_steps", "15",
                        "--act_delay", str(n), "--step_log", str(logs), "--out", str(tmp_path / f"ad{n}.json")],
                       cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    d = json.loads((logs / "1000_9000.json").read_text())
    res = json.loads((tmp_path / f"ad{n}.json").read_text())
    return [row[2] for row in d["rows"]], res


def test_act_delay_holds_the_car_then_passes_the_actions_on(tmp_path):
    pytest.importorskip("onnxruntime")
    if not os.path.exists(ONNX):
        pytest.skip(f"{ONNX} is not here (the released weights)")
    v0, r0 = _speeds(tmp_path, 0)
    v3, r3 = _speeds(tmp_path, 3)
    assert v0[0] == v3[0] == 0.0 and v0[2] > 0.0                 # the car starts standing; undelayed it moves off
    assert v3[:4] == [0.0] * 4 and v3[5] > 0.0                   # full brake for 3 steps, then the first action
    assert r3["args"]["act_delay"] == 3 and r0["args"]["act_delay"] == 0
