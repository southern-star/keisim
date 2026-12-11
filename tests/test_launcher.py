"""scripts/launcher.py's form model, without a window: evaluate.py's options read from its parser, the arguments
the form makes, the parser's check of them, stopping a run with its children, and the summary of a results file."""
import importlib.util
import json
import os
import subprocess
import sys
import time

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location("launcher", os.path.join(ROOT, "scripts", "launcher.py"))
launcher = importlib.util.module_from_spec(_spec)
sys.modules["launcher"] = launcher               # dataclasses look their module up there
_spec.loader.exec_module(launcher)


@pytest.fixture(scope="module")
def form():
    mod, parser = launcher.load_evaluate()
    return mod, parser, launcher.options_of(parser)


def test_every_option_of_evaluate_has_a_field(form):
    mod, parser, options = form
    flags = {o.flag for o in options}
    assert {"--agent", "--remote", "--realtime", "--view", "--yield_hold", "--only", "--suite", "--town_style",
            "--weather", "--keiview_roads", "--osm_bbox"} <= flags
    assert len(options) == len([a for a in parser._actions if a.option_strings]) - 1     # all but --help
    kinds = {o.dest: o.kind for o in options}
    assert kinds["realtime"] == "flag" and kinds["view"] == "optional" and kinds["yield_hold"] == "star"
    assert kinds["only"] == "list" and kinds["osm_bbox"] == "list" and kinds["npc_past_line"] == "choice"
    assert kinds["suite"] == "choice" and kinds["max_steps"] == "value"
    assert hasattr(mod, "SUITES") and mod.SUITES["test"][0] == (1000, 9000)


def test_untouched_form_is_evaluates_defaults(form):
    _, parser, options = form
    vals = launcher.default_values(options)
    assert launcher.build_args(options, vals) == []
    ns = launcher.check_args(parser, [])
    assert ns.agent == "expert" and ns.view is None and ns.yield_hold is None


def test_preset_makes_the_documented_command(form):
    """The Pi preset gives the command docs/raspi.md runs for M5 / H5, and the parser reads it back."""
    _, parser, options = form
    vals = launcher.default_values(options)
    vals.update(dict(launcher.PRESETS)["Pi・実時間（KeiView）"])
    args = launcher.build_args(options, vals)
    assert args == ["--agent", "remote", "--remote", "tcp://192.168.50.2:5555", "--realtime", "--renderer", "keiview",
                    "--brake_hold", "--red_hold", "--start_hold", "--yield_hold", "4", "1", "3.5", "4", "0.5", "0.5",
                    "10", "--rig", "wide_narrow"]
    ns = launcher.check_args(parser, args)
    assert ns.realtime and ns.rig == "wide_narrow" and ns.yield_hold == [4, 1, 3.5, 4, 0.5, 0.5, 10]
    assert launcher.command_line(args).startswith("uv run scripts/evaluate.py --agent remote")


def test_optional_list_and_value_fields(form):
    _, parser, options = form
    vals = launcher.default_values(options)
    vals.update(view=[True, ""], yield_hold=[True, ""], only="1000:9000 1001:9001", out="runs/a b.json",
                suite="test", npc_past_line="2", weather="fog")
    args = launcher.build_args(options, vals)
    ns = launcher.check_args(parser, args)
    assert ns.view == 5.0 and ns.yield_hold == [] and ns.only == ["1000:9000", "1001:9001"]
    assert ns.out == "runs/a b.json" and ns.npc_past_line == 2 and ns.weather == "fog"
    assert "--suite" not in args                     # the default is not repeated


def test_bad_value_is_an_error_not_an_exit(form):
    _, parser, options = form
    vals = launcher.default_values(options)
    vals["max_steps"] = "abc"
    with pytest.raises(ValueError, match="max_steps"):
        launcher.check_args(parser, launcher.build_args(options, vals))
    vals = launcher.default_values(options)
    vals["view"] = [True, "a b"]
    with pytest.raises(ValueError):
        launcher.check_args(parser, launcher.build_args(options, vals))


def test_stop_ends_the_child_and_its_children(tmp_path):
    """停止: the run and what it started (KeiView's node and Chrome in a real run) all end."""
    pid_file = tmp_path / "grandchild.pid"
    code = ("import subprocess, sys, time; "
            "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
            f"open({str(pid_file)!r}, 'w').write(str(p.pid)); print('started', flush=True); time.sleep(60)")
    job = launcher.Job([sys.executable, "-c", code], launcher.child_env())
    assert job.lines.get(timeout=30) == "started"
    grandchild = int(pid_file.read_text())
    job.stop()
    assert not job.running() and job.stopped
    deadline = time.time() + 10
    while time.time() < deadline and _alive(grandchild):
        time.sleep(0.2)
    assert not _alive(grandchild)


def _alive(pid: int) -> bool:
    if os.name == "nt":
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
        return str(pid) in out
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    try:                                            # a zombie left to init counts as ended
        with open(f"/proc/{pid}/stat") as f:
            return f.read().split()[2] != "Z"
    except OSError:
        return True


def test_progress_lines_and_summary(tmp_path):
    m = launcher.ROUTE_LINE.match("town 1004 ep 9001:              timeout DS=0.93 RC=0.93 inf=[] (401s)")
    assert m.groups() == ("1004", "9001", "timeout")
    assert launcher.SAVED_LINE.match("saved runs/eval/x_test_keiview_rt.json (3920s)").group(1) == \
        "runs/eval/x_test_keiview_rt.json"
    summary = {"routes": 20, "DS": 0.9965, "IS": 1.0, "km": 12.1, "avg_speed_kmh": 12.7,
               "status": {"success": 19, "timeout": 1}, "blocked_by": {"traffic": 1}, "infraction_counts": {},
               "realtime": {"latency_steps": {"1": 37915}, "render_miss": 275, "ticks": 37935},
               "remote": {"timing": {"rtt": {"median": 21.7}, "pi_total": {"median": 16.6},
                                     "health_last": {"temp_c": 49.4, "hailo_c": 35.3}}}}
    path = tmp_path / "r.json"
    path.write_text(json.dumps({"summary": summary}), encoding="utf-8")
    text = "\n".join(launcher.summarize(str(path)))
    assert "完走 19 / 20" in text and "timeout 1" in text and "違反: なし" in text
    assert "{'1': 37915}" in text and "275 / 37935" in text and "往復 21.7 ms" in text


def test_picked_routes_get_a_results_file(form):
    """evaluate.py stops a run with --only and no --out: the launcher names one under runs/launcher/."""
    _, parser, options = form
    vals = launcher.default_values(options)
    assert launcher.auto_out(vals, "20261211_120000") is None
    vals["only"] = "1000:9000"
    assert launcher.auto_out(vals, "20261211_120000") == "runs/launcher/20261211_120000.json"
    vals["out"] = "runs/mine.json"
    assert launcher.auto_out(vals, "20261211_120000") is None


def test_dropdowns_show_descriptions_but_keep_the_values(form):
    mod, parser, options = form
    labels = launcher.CHOICE_LABELS["agent"]
    assert set(labels) == set(next(o for o in options if o.dest == "agent").choices)   # one per choice
    assert launcher.choice_display("remote", labels).startswith("remote — Raspberry Pi")
    assert launcher.choice_display("", launcher.CHOICE_LABELS["rig"]) == "（指定なし: モデルの既定）"
    for dest in ("rig", "renderer", "keiview_roads", "keiview_peds", "signal_heads", "town_style"):
        o = next(o for o in options if o.dest == dest)
        assert set(o.choices) <= set(launcher.CHOICE_LABELS[dest]), dest
    text = launcher.suite_label(mod.SUITES["parked"], mod.SUITE_DEFAULTS["parked"])
    assert text.startswith("20 ルート、roadtypes の町、2500 m、実時間で 1 ルート最長 33 分") and "路上駐車" in text
    assert launcher.suite_label(mod.SUITES["test"], {}) == "20 ルート、classic の町、600 m、実時間で 1 ルート最長 7 分"
