"""scripts/hailo_split.py: KeiPilot Mc's driving-only ONNX cut at its convolutions for the Hailo-8L (docs/raspi.md
"Hailo-8L", H1). The head, image by image, then the tail give the source's outputs; the head holds only what the
Hailo's compiler is given (Conv / Relu / MaxPool / Add, fp32 weights, one normalised image) and the tail takes no
image. Needs onnx, onnxruntime and runs/keipilot_mc.onnx (KEIPILOT_MC_ONNX), else skips; any machine:
  uv run --with onnx pytest tests/test_hailo_split.py"""
import importlib.util
import json
import os
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ONNX = os.environ.get("KEIPILOT_MC_ONNX", os.path.join(ROOT, "runs", "keipilot_mc.onnx"))


def _shape(v):
    return [d.dim_value for d in v.type.tensor_type.shape.dim]


def _run(*args):
    r = subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
                       errors="replace", timeout=600)
    assert r.returncode == 0, (r.stdout + r.stderr)[-2000:]
    return r.stdout


@pytest.fixture(scope="module")
def split(tmp_path_factory):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    if not os.path.exists(ONNX):
        pytest.skip(f"{ONNX} is not here (the released Mc weights)")
    d = tmp_path_factory.mktemp("split")
    drive = str(d / "mc_drive.onnx")
    _run("scripts/onnx_drive_only.py", ONNX, drive)
    _run("scripts/hailo_split.py", drive, "--out_dir", str(d), "--n_random", "4")
    with open(d / "mc_drive_split.json") as f:
        meta = json.load(f)
    return drive, str(d / "mc_drive_head.onnx"), str(d / "mc_drive_tail.onnx"), meta


@pytest.fixture(scope="module")
def hs():
    spec = importlib.util.spec_from_file_location("hailo_split", os.path.join(ROOT, "scripts", "hailo_split.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_script_checked_and_recorded_the_source(split):
    drive, head, tail, meta = split
    from keipilot.onnx_agent import file_sha256
    assert meta["source_sha256"] == file_sha256(drive)
    assert meta["head_sha256"] == file_sha256(head) and meta["tail_sha256"] == file_sha256(tail)
    assert max(meta["check"]["max_abs_diff"].values()) <= 1e-5 and meta["check"]["tl_argmax_agree"]


def test_the_head_is_what_the_hailo_compiler_takes(split, hs):
    import onnx
    _, head, _, meta = split
    g = onnx.load(head).graph
    assert {n.op_type for n in g.node} <= hs.HEAD_OPS
    assert all(t.data_type == onnx.TensorProto.FLOAT for t in g.initializer)       # the fp16 weights folded
    assert [(i.name, _shape(i)) for i in g.input] == [("x", [1, 3, 160, 320])]
    assert [(o.name, _shape(o)) for o in g.output] == [("proj3", [1, 256, 10, 20]), ("proj4", [1, 256, 5, 10])]
    # the normalization the DFC puts back is the source's own
    src = {t.name: onnx.numpy_helper.to_array(t) for t in onnx.load(split[0]).graph.initializer}
    np.testing.assert_allclose(meta["normalization_255"]["mean"], src["m.mean"].ravel() * 255, rtol=1e-6)
    np.testing.assert_allclose(meta["normalization_255"]["std"], src["m.std"].ravel() * 255, rtol=1e-6)


def test_the_tail_takes_no_image(split):
    import onnx
    _, _, tail, _ = split
    g = onnx.load(tail).graph
    assert [i.name for i in g.input] == ["proj3", "proj4", "cond", "speed", "stand"]
    assert not any(n.op_type == "Shape" for n in g.node)


def test_head_then_tail_gives_the_source(split, hs):
    import onnxruntime as ort
    drive, head, tail, _ = split
    sess = [ort.InferenceSession(p, providers=["CPUExecutionProvider"]) for p in (drive, head, tail)]
    mean = np.array([0.485, 0.456, 0.406], np.float32).reshape(1, 3, 1, 1)
    std = np.array([0.229, 0.224, 0.225], np.float32).reshape(1, 3, 1, 1)
    names = [o.name for o in sess[0].get_outputs()]
    for feeds in hs.random_feeds(3, 2, (160, 320), seed=7):                      # not the script's own seeds
        a = dict(zip(names, sess[0].run(names, feeds)))
        b = hs.run_split(sess[1], sess[2], feeds, mean, std)
        for n in names:
            assert np.abs(a[n] - b[n]).max() <= 1e-5, n
        assert a["tl_probs"].argmax() == b["tl_probs"].argmax()
