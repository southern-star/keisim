"""scripts/hailo_accuracy.py (docs/raspi.md "Hailo-8L", H3): the comparison against the fp32 source is itself exact
(the fp32 head through it gives no difference at all), it refuses files that are not the split's, and the gate reads
its bounds. Needs onnx, onnxruntime and runs/keipilot_mc.onnx (KEIPILOT_MC_ONNX), else skips; any machine:
  uv run --with onnx pytest tests/test_hailo_accuracy.py"""
import importlib.util
import json
import os
import shutil
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ONNX = os.environ.get("KEIPILOT_MC_ONNX", os.path.join(ROOT, "runs", "keipilot_mc.onnx"))


def _run(*args, ok=True):
    r = subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
                       errors="replace", timeout=600)
    if ok:
        assert r.returncode == 0, (r.stdout + r.stderr)[-2000:]
    return r


def _module():
    spec = importlib.util.spec_from_file_location("hailo_accuracy", os.path.join(ROOT, "scripts", "hailo_accuracy.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    if not os.path.exists(ONNX):
        pytest.skip(f"{ONNX} is not here (the released Mc weights)")
    d = tmp_path_factory.mktemp("acc")
    _run("scripts/onnx_drive_only.py", ONNX, str(d / "mc_drive.onnx"))
    _run("scripts/hailo_split.py", str(d / "mc_drive.onnx"), "--out_dir", str(d), "--n_random", "2")
    _run("scripts/hailo_calib.py", str(d / "c.npz"), "--towns", "1020", "--episodes", "9150", "--n", "3",
         "--per_episode", "3", "--stride", "5")
    return d


def test_the_fp32_head_through_the_comparison_differs_in_nothing(setup):
    d = setup
    _run("scripts/hailo_accuracy.py", str(d / "mc_drive_split.json"), "--compare", str(d / "c.npz"), "--head_onnx",
         "--json", str(d / "a.json"), "--threads", "2")
    with open(d / "a.json") as f:
        res = json.load(f)
    a = res["all"]
    assert res["frames"] == a["frames"] == 3 and res["heads"]["kind"] == "head_onnx"
    assert a["tl_agree"] == 1.0 and a["stop_agree"] == 1.0 and a["gate"]["pass"]
    for k in ("target_speed_abs_diff", "path_point_dist", "yield_tta_abs_diff", "tl_probs_abs_diff"):
        assert a[k]["max"] == 0.0, k
    assert min(a["head_snr_db"].values()) > 200                  # no noise at all (its floor is 1e-30)
    assert res["keisim"]["frames"] == 3 and res["keiview"] == {"frames": 0}


def test_files_that_are_not_the_splits_are_refused(setup, tmp_path):
    d = setup
    for f in ("mc_drive.onnx", "mc_drive_head.onnx", "mc_drive_split.json"):
        shutil.copy(d / f, tmp_path / f)
    shutil.copy(d / "mc_drive_head.onnx", tmp_path / "mc_drive_tail.onnx")          # the wrong file as the tail
    r = _run("scripts/hailo_accuracy.py", str(tmp_path / "mc_drive_split.json"), "--compare", str(d / "c.npz"),
             "--head_onnx", ok=False)
    assert r.returncode != 0 and "sha256" in r.stderr


def test_the_gate_reads_its_bounds():
    m = _module()
    good = {"tl_agree": 0.99, "target_speed_abs_diff": {"p95": 0.5}, "path_point_dist": {"p95": 0.3}}
    assert m.gate(good)["pass"]
    for k, v in (("tl_agree", 0.989), ("target_speed_abs_diff", {"p95": 0.51}), ("path_point_dist", {"p95": 0.31})):
        assert not m.gate({**good, k: v})["pass"], k
