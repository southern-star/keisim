"""scripts/onnx_drive_only.py: a KeiPilot ONNX file without the seg (docs/raspi.md "seg を外した ONNX") gives the same
driving outputs, and OnnxAgent says plainly that it has no seg. Needs onnx, onnxruntime and runs/keipilot.onnx
(KEIPILOT_ONNX), else skips: uv run --with onnx pytest tests/test_onnx_drive_only.py"""
import os
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ONNX = os.environ.get("KEIPILOT_ONNX", os.path.join(ROOT, "runs", "keipilot.onnx"))


@pytest.fixture(scope="module")
def drive(tmp_path_factory):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    if not os.path.exists(ONNX):
        pytest.skip(f"{ONNX} is not here (the released weights)")
    dst = str(tmp_path_factory.mktemp("drive") / "drive.onnx")
    r = subprocess.run([sys.executable, "scripts/onnx_drive_only.py", ONNX, dst], cwd=ROOT, capture_output=True,
                       text=True, encoding="utf-8", errors="replace", timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    return dst


def test_the_driving_outputs_are_the_same(drive):
    import onnxruntime as ort
    a = ort.InferenceSession(ONNX, providers=["CPUExecutionProvider"])
    b = ort.InferenceSession(drive, providers=["CPUExecutionProvider"])
    names = [o.name for o in b.get_outputs()]
    assert "seg" not in names and set(names) == {o.name for o in a.get_outputs()} - {"seg", "depth"}
    assert len(b.get_inputs()) == len(a.get_inputs())
    rng = np.random.default_rng(1)
    for _ in range(3):
        feeds = {i.name: (rng.integers(0, 256, i.shape) if i.name.startswith("img") else rng.normal(size=i.shape))
                 .astype(np.float32) for i in a.get_inputs()}
        for x, y in zip(a.run(names, feeds), b.run(names, feeds)):
            assert np.array_equal(x, y)


def test_the_agent_drives_without_seg_and_refuses_it(drive):
    from keipilot.onnx_agent import OnnxAgent
    agent = OnnxAgent(drive, threads=1)
    assert not agent.model.seg
    img = np.zeros((160, 320, 3), np.uint8)
    action, p = agent.act(img, 0, np.array([10.0, 0.0]), 0.0, 0.1)
    assert action.shape == (3,) and "seg" not in p
    with pytest.raises(ValueError, match="no seg output"):
        agent.act(img, 0, np.array([10.0, 0.0]), 0.0, 0.1, with_seg=True)
