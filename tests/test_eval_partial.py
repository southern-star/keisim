"""evaluate.py keeps the routes done so far (<out>.partial.json, rewritten after each route) so a run that stops
early, an error or the launcher's stop, still has them; a finished run leaves only its results file."""
import importlib.util
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_partial_path():
    ev = _load("evaluate_partial", "scripts/evaluate.py")
    assert ev.partial_path("runs/eval/x_test.json") == "runs/eval/x_test.partial.json"
    assert ev.partial_path("out") == "out.partial.json"


def test_a_run_saves_each_route_and_ends_with_its_results_file(tmp_path):
    out = str(tmp_path / "two.json")
    r = subprocess.run([sys.executable, "scripts/evaluate.py", "--agent", "expert", "--suite", "test",
                        "--only", "1000:9000", "1001:9000", "--max_steps", "40", "--out", out],
                       cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    partial = str(tmp_path / "two.partial.json")
    assert f"each route saved to {partial}" in r.stdout
    assert os.path.exists(out) and not os.path.exists(partial)      # the finished run: only its results file
    doc = json.load(open(out))
    assert doc["summary"]["routes"] == 2 and "partial" not in doc

    # what a run stopped after its first route would have left: the launcher shows it as the routes so far
    ev = _load("evaluate_partial2", "scripts/evaluate.py")
    args = type("A", (), {"agent": "expert", "realtime": False})()
    first = ev.results_doc(doc["results"][:1], args, None, 0.0, total=2)
    assert first["partial"] == {"done": 1, "routes": 2} and first["summary"]["routes"] == 1
    ev.write_json(partial, {**first, "args": doc["args"]})
    lau = _load("launcher_partial", "scripts/launcher.py")
    lines = lau.summarize(partial)
    assert lines[0].startswith("途中までの結果（1 / 2 ルート）") and lines[1].startswith("完走 ")
