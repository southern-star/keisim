"""The longitudinal investigation (docs/longitudinal.md): evaluate.py --long_log and tools/long_report.py.
The model's part needs onnxruntime and runs/keipilot_mc.onnx (KEIPILOT_MC_ONNX), else it skips."""
import json
import os
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
MC = os.environ.get("KEIPILOT_MC_ONNX", os.path.join(ROOT, "runs", "keipilot_mc.onnx"))
SAFE = ["--brake_hold", "--red_hold", "--start_hold", "--yield_hold", "4", "1", "3.5", "4", "0.5", "0.5", "10"]


def _evaluate(tmp_path, name, *args):
    """evaluate.py on the first `--max_steps` steps of 1000:9000 -> (its result file, the folder of its logs)."""
    out = tmp_path / f"{name}.json"
    r = subprocess.run([sys.executable, "scripts/evaluate.py", "--workers", "1", "--only", "1000:9000", "--out", str(out),
                        *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    return json.loads(out.read_text())


def test_long_log_of_the_expert_and_the_run_without_it(tmp_path):
    import evaluate
    steps, long_dir = tmp_path / "steps", tmp_path / "long"
    with_log = _evaluate(tmp_path, "on", "--agent", "expert", "--max_steps", "150", "--step_log", str(steps),
                         "--long_log", str(long_dir))
    without = _evaluate(tmp_path, "off", "--agent", "expert", "--max_steps", "150", "--step_log", str(tmp_path / "steps0"))
    drop = lambda r: {k: v for k, v in r.items() if k != "wall"}
    assert drop(with_log["results"][0]) == drop(without["results"][0])           # the log does not change the drive
    s1 = json.loads((steps / "1000_9000.json").read_text())
    s0 = json.loads((tmp_path / "steps0" / "1000_9000.json").read_text())
    assert s1["rows"] == s0["rows"] and s1["keys"] == s0["keys"]                 # nor --step_log
    assert without["args"]["long_log"] is None

    d = json.loads((long_dir / "1000_9000.json").read_text())
    assert d["keys"] == evaluate.LONG_KEYS and len(d["rows"]) == 150 and d["dt"] == pytest.approx(0.1)
    assert set(d) == {"keys", "rows", "stops", "s_start", "result", "dt", "args"}
    K = {k: i for i, k in enumerate(d["keys"])}
    for row, srow in zip(d["rows"], s1["rows"]):
        assert len(row) == len(d["keys"])
        assert round(row[K["t"]], 1) == srow[0] and abs(row[K["v"]] - srow[2]) <= 0.0051      # --step_log's t and v
        assert row[K["reason"]] == srow[3] and row[K["tl_gt"]] == srow[4]
        assert len(row[K["action"]]) == 3
        assert (row[K["lead_v"]] is None) == (row[K["lead_o"]] < 0)              # a speed only for a car ahead
        assert (row[K["gap"]] is None) == (row[K["lead_o"]] == -1)
        assert row[K["target_model"]] is None and row[K["speed_probs"]] is None   # the expert drives
    assert any(row[K["lead_o"]] >= 0 for row in d["rows"])                       # 1000:9000 starts behind a car
    v = [row[K["v"]] for row in d["rows"]]
    assert max(v) > 3.0 and len({round(x, 4) for x in v}) > 50                    # 4 digits of the speed


def test_long_log_of_a_model(tmp_path):
    pytest.importorskip("onnxruntime")
    if not os.path.exists(MC):
        pytest.skip(f"{MC} is not here (the released weights)")
    long_dir = tmp_path / "long"
    _evaluate(tmp_path, "mc", "--agent", "onnx", "--onnx", MC, "--rig", "wide_narrow", "--onnx_threads", "2", *SAFE,
              "--max_steps", "12", "--long_log", str(long_dir))
    d = json.loads((long_dir / "1000_9000.json").read_text())
    K = {k: i for i, k in enumerate(d["keys"])}
    assert len(d["rows"]) == 12
    for row in d["rows"]:
        p = np.array(row[K["speed_probs"]])
        assert p.shape == (12,) and abs(p.sum() - 1.0) < 0.01
        decoded = 0.0 if p[0] > 0.5 else float((p * np.arange(12)).sum())
        assert abs(decoded - row[K["target_raw"]]) < 0.05                        # the decode in use, from the log
        assert row[K["target_model"]] <= row[K["target_raw"]] + 1e-6             # the layers only lower it
        assert len(row[K["held"]]) == 3 and set(row[K["held"]]) <= {0, 1}
        assert (row[K["target_model"]] < row[K["target_raw"]] - 1e-3) <= bool(any(row[K["held"]]))
        assert len(row[K["tl_probs"]]) in (4, 5) and row[K["yield_tta"]] is not None


# ----------------------------------------------------------------------------------------------- tools/long_report.py
def _run(v, reason="cruise", te=None, tl=3, stops=(), s0=0.0):
    """A route's log as long_report.load_run gives it, from a speed trace (10 Hz)."""
    v = np.asarray(v, float)
    n = len(v)
    s = s0 + np.concatenate([[0.0], np.cumsum(v[:-1] * 0.1)])
    r = {"n": n, "t": np.arange(n) * 0.1, "s": s, "v": v, "te": np.full(n, 8.0) if te is None else np.asarray(te, float),
         "tr": np.full(n, np.nan), "tm": np.full(n, np.nan), "gap": np.full(n, np.nan), "lv": np.full(n, np.nan),
         "lo": np.full(n, -1), "act": np.zeros((n, 3)), "held": np.zeros((n, 3), int), "probs": None, "model": False,
         "reason": np.array([reason] * n if isinstance(reason, str) else reason, dtype=object),
         "tl": np.full(n, tl) if np.isscalar(tl) else np.asarray(tl), "stops": [[x, 0] for x in stops], "town": 1,
         "episode": 2, "status": "success"}
    r["a"] = np.diff(v) / 0.1
    r["j"] = np.diff(r["a"]) / 0.1
    return r


def test_stop_and_start_events():
    import long_report as lr
    brake = np.maximum(8.0 - 2.0 * 0.1 * np.arange(41), 0.0)                   # 8 m/s to rest at 2 m/s^2: 4 s, 16 m
    go = np.minimum(2.0 * 0.1 * np.arange(1, 40), 7.0)                          # from rest at 2 m/s^2
    r = _run(np.concatenate([np.full(30, 8.0), brake, np.zeros(20), go]))
    (e,) = lr.stop_events(r)
    assert e["v0"] == pytest.approx(8.0) and e["dur"] == pytest.approx(4.0) and e["dist"] == pytest.approx(16.4, abs=0.1)
    assert e["mean_decel"] == pytest.approx(2.0) and e["max_decel"] == pytest.approx(2.0)
    assert e["last_decel"] == pytest.approx(2.0) and e["max_jerk"] == pytest.approx(20.0)      # the braking's onset
    (s,) = lr.start_events(r)
    assert s["dur"] == pytest.approx(2.8) and s["max_accel"] == pytest.approx(2.0)
    # a hard last half second shows in last_decel only; a stop from 2 m/s is no event
    v = np.concatenate([np.full(10, 6.0), 6.0 - 0.1 * np.arange(1, 41), [1.6, 1.2, 0.8, 0.4, 0.0], np.zeros(5)])
    (e,) = lr.stop_events(_run(v))
    assert e["last_decel"] == pytest.approx(4.0) and e["mean_decel"] < 1.5
    assert lr.stop_events(_run(np.concatenate([np.full(20, 2.0), [1.5, 1.0, 0.5, 0.0, 0.0]]))) == []
    A = lr.comfort([r])
    assert A["stops"]["all"]["n"] == 1 and A["stops"]["other"]["n"] == 1 and A["starts"]["n"] == 1
    assert A["decel"]["p50"] == pytest.approx(2.0) and A["accel"]["p99"] == pytest.approx(2.0)


def test_spikes_count_swings_that_come_back():
    import long_report as lr
    flat = np.full(60, 5.0)
    dip = flat.copy(); dip[20:23] = 3.0
    assert lr.spikes(flat) == 0 and lr.spikes(dip) == 1
    two = dip.copy(); two[45] = 7.0
    assert lr.spikes(two) == 2
    step = flat.copy(); step[30:] = 2.0                                          # it falls and stays: no swing
    slow = flat.copy(); slow[20:40] = 3.0                                        # back after 2 s: not within 1 s
    assert lr.spikes(step) == 0 and lr.spikes(slow) == 0 and lr.spikes(np.linspace(0, 10, 60)) == 0
    shallow = flat.copy(); shallow[20:23] = 4.0
    assert lr.spikes(shallow) == 0 and lr.spikes(np.full(5, np.nan)) == 0


def test_quantile_decode():
    import long_report as lr
    two_hot = np.zeros((1, 12)); two_hot[0, 3], two_hot[0, 4] = 0.6, 0.4          # the label 3.4 m/s
    assert abs(lr.quantile_decode(two_hot, 0.5)[0] - 3.4) < 0.07
    assert lr.quantile_decode(two_hot, 0.3)[0] < lr.quantile_decode(two_hot, 0.5)[0]
    p = np.zeros((1, 12)); p[0, 0], p[0, 1] = 0.35, 0.65
    assert lr.quantile_decode(p, 0.3)[0] <= 0.5 < lr.quantile_decode(p, 0.4)[0]   # q30 stops as soon as p[0] >= 0.3
    assert lr.quantile_decode(np.eye(12)[[0, 11]], 0.5).tolist() == [0.0, 11.0]


def test_red_stops_measure_from_the_front_bumper():
    import long_report as lr
    from keisim.vehicle import EgoVehicle
    # the car's middle comes to rest at s = 40 m, the line is 3 m ahead of its front bumper; then it creeps 0.4 m at red
    v = np.concatenate([np.full(50, 5.0), 5.0 - 0.5 * np.arange(1, 11), np.zeros(20), np.full(4, 1.0), np.zeros(20)])
    line = 40.0 + EgoVehicle.LENGTH / 2 + 3.0

    def run(**kw):
        r = _run(v, stops=[line, line + 200.0], **kw)
        r["s"] = r["s"] - r["s"][int(np.flatnonzero(v < 0.05)[0])] + 40.0
        return r

    ((d, creep),) = lr.red_stops(run(reason="red_light", tl=0))
    assert d == pytest.approx(3.0) and creep == pytest.approx(0.4)
    assert lr.red_stops(run(reason="red_light", tl=2)) == [] and lr.red_stops(run(reason="vehicle", tl=0)) == []


def test_green_starts_and_standing_where_the_expert_would_cruise():
    import long_report as lr
    # the car waits at a red light, the light turns green at step 40 and the car moves off 1.2 s later
    v = np.concatenate([np.zeros(52), 0.6 * np.arange(1, 31), np.full(40, 18.0)])
    tl = np.where(np.arange(len(v)) < 40, 0, 2)
    reason = ["red_light"] * 40 + ["cruise"] * (len(v) - 40)
    r = _run(v, reason=reason, tl=tl)
    assert lr.green_starts(r) == [pytest.approx(1.2)]                            # v > 0.5 m/s at step 52
    queue = _run(v, reason=reason, tl=tl)
    queue["gap"][:] = 5.0                                                        # a car right ahead: not this measure
    assert lr.green_starts(queue) == []
    held = _run(np.zeros(400), reason=["red_light"] * 40 + ["cruise"] * 360, tl=np.where(np.arange(400) < 40, 0, 2))
    assert lr.green_starts(held) == [None]                                       # it never moved
    C = lr.versus_expert([r])
    assert C["green_starts"] == {"n": 1, "not_started": 0, "median": pytest.approx(1.2), "p90": pytest.approx(1.2)}
    assert C["cruise"]["standing_share"] == pytest.approx(12 / 82)              # steps 40..51 of the 82 cruise steps


def test_tables_go_into_a_document_between_its_markers(tmp_path):
    import long_report as lr
    doc = tmp_path / "doc.md"
    doc.write_text("# title\n\ntext\n", encoding="utf-8")
    lr.into_doc(str(doc), "s1", "table 1\n")
    lr.into_doc(str(doc), "s2", "table 2\n")
    text = doc.read_text(encoding="utf-8")
    assert text == ("# title\n\ntext\n\n<!-- long_report s1 -->\ntable 1\n<!-- /long_report s1 -->\n\n"
                    "<!-- long_report s2 -->\ntable 2\n<!-- /long_report s2 -->\n")
    doc.write_text(text.replace("text\n", "text\n\nmore\n") + "\nthe end\n", encoding="utf-8")
    lr.into_doc(str(doc), "s1", "table 1b\n")                                    # again: in place, the rest kept
    text = doc.read_text(encoding="utf-8")
    assert "table 1b" in text and "table 1\n" not in text and text.count("long_report s1 -->") == 2
    assert "more\n" in text and "table 2" in text and text.endswith("\nthe end\n")


def test_report_from_log_files(tmp_path):
    import evaluate
    import long_report as lr
    K = evaluate.LONG_KEYS

    def write(folder, model):
        os.makedirs(folder)
        v = np.concatenate([np.minimum(0.2 * np.arange(60), 8.0), np.full(60, 8.0), np.maximum(8.0 - 0.25 * np.arange(1, 40), 0.0),
                            np.zeros(30)])
        s = np.concatenate([[0.0], np.cumsum(v[:-1] * 0.1)])
        rows = []
        for i in range(len(v)):
            near = i >= 120
            te = 8.0 if not near else max(8.0 - 0.3 * (i - 120), 0.0)
            probs = [0.0] * 12
            probs[min(int(round(te)), 11)] = 1.0
            rows.append([round(i * 0.1, 2), round(float(s[i]), 2), round(float(v[i]), 4), [0.0, 0.3 * (not near), 0.5 * near],
                         "vehicle" if near else "cruise", 3, te, 20.0 if near else None, 4 if near else -1,
                         0.0 if near else None] + ([round(te), round(te), [0, 0, 0], probs, [0, 0, 0, 1], 9.0] if model
                                                   else [None] * 6))
        with open(os.path.join(folder, "1_2.json"), "w") as f:
            json.dump({"keys": K, "rows": rows, "stops": [], "s_start": 0.0, "dt": 0.1, "args": {},
                       "result": {"town": 1, "episode": 2, "status": "success"}}, f)

    write(tmp_path / "e", False)
    write(tmp_path / "m", True)
    res, data, follow = lr.report([str(tmp_path / "e"), str(tmp_path / "m")], ["expert", "model"])
    assert res["expert"]["A"]["stops"]["vehicle"]["n"] == 1 and "D" not in res["expert"] and not res["expert"]["C"]["model"]
    assert res["model"]["C"]["by_reason"]["cruise"]["mae"] == pytest.approx(0.0)
    assert res["model"]["D"]["free_steps"] == 120 and res["model"]["D"]["decodes"]["in_use"]["free_slow_share"] == 0.0
    assert res["model"]["B"]["routes"] == 1 and res["model"]["C"]["speed_up"]["n"] == 1
    md = lr.markdown("t", ["expert", "model"], res)
    assert "A. 快適さ" in md and "D. 分布の診断（model）" in md
    r = subprocess.run([sys.executable, "tools/long_report.py", str(tmp_path / "e"), str(tmp_path / "m"), "--labels", "expert",
                        "model", "--name", "t", "--out", str(tmp_path / "out"), "--no_figures"], cwd=ROOT,
                       capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    out = json.loads((tmp_path / "out" / "t.json").read_text(encoding="utf-8"))
    assert out["labels"] == ["expert", "model"] and "_stop_events" not in out["runs"]["expert"]["A"]
    assert (tmp_path / "out" / "t.md").read_text(encoding="utf-8") == md


# ------------------------------------------------------- L2: the speed controller's options (keisim/control.py)
def _drive(sc, targets, v=0.0, dt=0.1):
    """The controller on the car's own longitudinal model: (speeds, wanted accelerations, outputs), one per step."""
    from keisim.vehicle import EgoVehicle
    V, A, U = [], [], []
    for t in targets:
        u = sc(t, v, dt)
        V.append(v); A.append(sc.a_prev); U.append(u)
        v = max(0.0, v + (u[0] * EgoVehicle.max_accel(v) - u[1] * EgoVehicle.B_MAX - EgoVehicle.resistance(v)) * dt)
    return np.array(V), np.array(A), U


def test_speed_controller_without_options_is_the_one_before():
    from keisim.control import SpeedController
    from keisim.vehicle import EgoVehicle
    rng = np.random.default_rng(0)
    targets = np.repeat(rng.choice([0.0, 0.0, 0.3, 2.0, 5.0, 8.33, 10.0], 150), 20)
    V, _, U = _drive(SpeedController(), targets)
    i = 0.0
    for t, v, u in zip(targets, V, U):                 # SpeedController.__call__ of main 2d4b817, written out
        if t < 0.05:
            i = 0.0
            if v < 0.3:
                assert u == (0.0, 1.0)
                continue
            a = -min(6.5, max(4.0, 2.0 * v))
        else:
            e = t - v
            i = float(np.clip(i + e * 0.1, -2.0, 2.0))
            a = float(np.clip((1.5 if e > 0 else 3.0) * e + 0.3 * i, -6.5, 2.5))
        need = a + EgoVehicle.resistance(v)
        ref = (float(np.clip(need / EgoVehicle.max_accel(v), 0.0, 1.0)), 0.0) if need >= 0 else \
            (0.0, float(np.clip(-need / EgoVehicle.B_MAX, 0.0, 1.0)))
        assert u == ref
    assert V.max() > 8.0 and (V < 0.05).sum() > 100     # it drove and stood


def test_jerk_limit_holds_the_steps_and_lets_hard_braking_pass():
    from keisim.control import SpeedController
    j_up, j_dn, a_pass, dt = 3.0, 6.0, 3.5, 0.1
    targets = [8.0] * 60 + [7.0] * 30 + [8.0] * 20 + [2.0] * 15 + [0.0] * 40 + [8.0] * 20
    V, A, U = _drive(SpeedController(jerk=(j_up, j_dn, a_pass)), targets)
    prev = np.concatenate([[0.0], A[:-1]])
    hold = np.array([u == (0.0, 1.0) for u in U])                     # the full brake at a stand passes
    limited = (A > -a_pass) & ~hold
    d = (A - prev)[limited]
    assert d.max() <= j_up * dt + 1e-9 and d.min() >= -j_dn * dt - 1e-9
    assert A[0] == pytest.approx(j_up * dt) and np.allclose(np.diff(A[:8]), j_up * dt)     # a start ramps up
    assert A[60] == pytest.approx(A[59] - j_dn * dt)                  # a little too fast: down by j_dn a step
    assert A[110] == pytest.approx(-6.5) and A[109] > 0               # told 2 m/s at 8 m/s: at once, as before
    assert hold.any() and (A[hold] == 0.0).all()
    first = int(np.flatnonzero(hold)[-1]) + 1                         # the start after the stand: from 0 again
    assert A[first] == pytest.approx(j_up * dt)
    free = _drive(SpeedController(), targets)[2]                      # without it the same start jumps
    assert free[0][0] > 3 * U[0][0]


def test_jerk_limit_lets_the_brake_go_at_its_own_rate():
    from keisim.control import SpeedController
    j_up, j_dn, a_pass, dt = 3.0, 6.0, 3.5, 0.1
    targets = [8.0] * 60 + [7.0] * 30 + [8.0] * 20 + [2.0] * 15 + [0.0] * 40 + [8.0] * 20
    assert _drive(SpeedController(jerk=(j_up, j_dn, a_pass, j_up)), targets)[2] == \
        _drive(SpeedController(jerk=(j_up, j_dn, a_pass)), targets)[2]            # j_rel = j_up: the limit of three values
    # 4 m/s, a target of zero for half a second (4 m/s^2 of braking at its end), then 4 m/s again
    targets = [4.0] * 20 + [0.0] * 5 + [4.0] * 40
    V, A, _ = _drive(SpeedController(jerk=(j_up, j_dn, a_pass)), targets, v=4.0)
    assert A[24] == pytest.approx(-4.0) and A[25] == pytest.approx(-3.7) and V.min() < 0.05     # the brake stays: a stand
    for j_rel, first in ((10.0, -3.0), (100.0, j_up * dt)):
        V, A, _ = _drive(SpeedController(jerk=(j_up, j_dn, a_pass, j_rel)), targets, v=4.0)
        prev = np.concatenate([[0.0], A[:-1]])
        assert A[24] == pytest.approx(-4.0) and A[25] == pytest.approx(first)
        after = slice(25, len(targets))
        letting_go = prev[after] < 0
        assert (A[after][letting_go] <= np.minimum(prev[after][letting_go] + j_rel * dt, j_up * dt) + 1e-9).all()
        assert ((A - prev)[after][~letting_go] <= j_up * dt + 1e-9).all()          # from zero up: j_up as before
        assert V.min() > 0.5                                                      # the car keeps rolling
    V, A, _ = _drive(SpeedController(jerk=(j_up, j_dn, a_pass, 100.0)), [8.0] * 60 + [7.0] * 30, v=0.0)
    assert A[60] == pytest.approx(A[59] - j_dn * dt)                              # the braking side is not touched


def test_soft_stop_only_changes_the_slow_end_of_a_stop():
    from keisim.control import SpeedController
    from keisim.vehicle import EgoVehicle
    wanted = lambda sc, v: -sc(0.0, v, 0.1)[1] * EgoVehicle.B_MAX - EgoVehicle.resistance(v)
    old, soft, lower = SpeedController(), SpeedController(soft_stop=(1.0, 1.0, 0.3)), SpeedController(soft_stop=(1.0, 1.0, 0.1))
    for v in (1.0, 1.5, 2.5, 6.0):                                    # told to stop while driving: as before
        assert soft(0.0, v, 0.1) == old(0.0, v, 0.1) and wanted(old, v) == pytest.approx(-min(6.5, max(4.0, 2 * v)))
    assert wanted(old, 0.8) == pytest.approx(-4.0) and wanted(soft, 0.8) == pytest.approx(-1.6)
    assert wanted(old, 0.4) == pytest.approx(-4.0) and wanted(soft, 0.4) == pytest.approx(-1.0)
    assert old(0.0, 0.2, 0.1) == soft(0.0, 0.2, 0.1) == (0.0, 1.0)    # the hold below 0.3 m/s stays
    assert wanted(lower, 0.2) == pytest.approx(-1.0) and lower(0.0, 0.05, 0.1) == (0.0, 1.0)
    assert soft(5.0, 3.0, 0.1) == old(5.0, 3.0, 0.1)                  # a target above zero: as before


def test_env_gives_the_options_to_the_expert_and_its_controller():
    from keisim.config import EnvConfig
    from keisim.env import KeiEnv
    from keisim.expert import Expert
    cfg = EnvConfig()
    cfg.render_rgb = cfg.render_seg = False
    assert cfg.expert_b_comf == 2.5 and cfg.ctrl_jerk is None and cfg.ctrl_soft_stop is None
    env = KeiEnv(cfg)
    env.reset(town_seed=1000, episode_seed=9000, route_length=300.0)
    assert env.follower.sc.jerk is None and env.follower.sc.soft_stop is None and env.expert.B_COMF == 2.5
    far = env.plan["target_speed"]
    cfg.expert_b_comf, cfg.ctrl_jerk, cfg.ctrl_soft_stop = 1.5, (3.0, 6.0, 3.5), (1.0, 1.0, 0.3)
    env.reset(town_seed=1000, episode_seed=9000, route_length=300.0)
    assert env.follower.sc.jerk == (3.0, 6.0, 3.5) and env.follower.sc.soft_stop == (1.0, 1.0, 0.3)
    assert env.expert.B_COMF == 1.5 and Expert.B_COMF == 2.5          # the class's value is the labels'
    assert env.plan["target_speed"] <= far


def test_evaluate_passes_the_controller_options(tmp_path):
    long_dir = tmp_path / "long"
    out = _evaluate(tmp_path, "opts", "--agent", "expert", "--max_steps", "60", "--ctrl_jerk", "3", "6", "3.5", "--soft_stop",
                    "--expert_b_comf", "2.0", "--long_log", str(long_dir))
    assert out["args"]["ctrl_jerk"] == [3.0, 6.0, 3.5] and out["args"]["soft_stop"] == [1.0, 1.0, 0.3]
    d = json.loads((long_dir / "1000_9000.json").read_text())
    assert d["args"]["ctrl_jerk"] == [3.0, 6.0, 3.5] and d["args"]["expert_b_comf"] == 2.0
    v = np.array([r[d["keys"].index("v")] for r in d["rows"]])
    a = np.diff(v) / 0.1
    k = int(np.flatnonzero(v > 1e-6)[0]) - 1                                     # the step the car sets off at
    assert 0.0 < a[k] < 0.45 and np.abs(np.diff(a[k:k + 6])).max() < 0.45         # +3 m/s^3: 0.3 m/s^2 a step


def test_outcome_and_the_comparison_table():
    import long_report as lr
    brake = np.maximum(8.0 - 2.0 * 0.1 * np.arange(41), 0.0)
    go = np.minimum(2.0 * 0.1 * np.arange(1, 40), 7.0)

    def run(status, infractions, scale):
        r = _run(np.concatenate([np.full(30, 8.0), brake * scale, np.zeros(20), go]))
        r["result"] = {"status": status, "infractions": infractions, "DS": 1.0 if status == "success" else 0.5,
                       "distance": 500.0, "time": 100.0}
        return r

    a = [run("success", [], 1.0), run("blocked", [], 1.0)]
    b = [run("success", [{"type": "red_light"}], 1.0), run("collision_vehicle", [{"type": "vehicle"}], 1.0)]
    Ra, Rb = lr.outcome(a), lr.outcome(b)
    assert Ra["stuck"] == 1 and Ra["stuck_routes"] == ["1:2"] and Ra["collisions"] == 0 and Ra["DS"] == pytest.approx(0.75)
    assert Rb["collisions"] == 1 and Rb["red_lights"] == 1 and Rb["stuck"] == 0
    assert Ra["mean_speed_kmh"] == pytest.approx(18.0) and Ra["time_s"] == pytest.approx(200.0)
    res = {l: {"R": lr.outcome(x), "A": lr.comfort(x)} for l, x in (("base", a), ("cand", b))}
    lines = lr.compare_table(["base", "cand"], res).splitlines()
    assert len(lines) == 4 and lines[2].startswith("| base |") and "(" not in lines[2]
    assert "(+0 %)" in lines[3]                                                  # the same driving: no change


def test_ctrl_replay_gives_the_pedals_back_and_measures_what_the_jerk_limit_holds_back(tmp_path):
    import evaluate
    import ctrl_replay
    import long_report as lr
    from keisim.control import SpeedController
    from keisim.vehicle import EgoVehicle

    # a car that follows its controller: 8 m/s, then a target 0.9 m/s lower (2.7 m/s^2 asked: under the limit's pass
    # level), then a target of zero (the stop branch: passes the limit)
    targets = [8.0] * 30 + [7.1] * 30 + [0.0] * 40
    sc, v, rows = SpeedController(), 8.0, []
    for i, t in enumerate(targets):
        thr, brk = sc(t, v, 0.1)
        rows.append([round(i * 0.1, 2), 0.0, v, [0.0, thr, brk], "pedestrian" if i >= 60 else "vehicle", 3, t, None, -1,
                     None] + [None] * 6)
        v = max(v + 0.1 * ctrl_replay.asked((thr, brk), v), 0.0)
    os.makedirs(tmp_path / "e")
    with open(tmp_path / "e" / "1_2.json", "w") as f:
        json.dump({"keys": evaluate.LONG_KEYS, "rows": rows, "stops": [], "s_start": 0.0, "dt": 0.1, "args": {},
                   "result": {"town": 1, "episode": 2, "status": "success"}}, f)
    r = lr.load_run(str(tmp_path / "e" / "1_2.json"))
    diff, eps = ctrl_replay.episodes(r, 0.1, None, None)
    assert diff < 1e-9 and [e["group"] for e in eps] == ["vehicle", "ped"]
    assert all(e["short"] == 0.0 for e in eps)                       # the same controller holds nothing back
    diff, eps = ctrl_replay.episodes(r, 0.1, (3.0, 6.0, 3.5), None)
    slow, stop = eps
    assert diff < 1e-9                                               # the check is of the run's own controller
    # 2.7 m/s^2 asked at once, given at 6 m/s^3: at most a^2 / 2j = 0.6 m/s is not shed (less: what the run asked
    # for fell as its car slowed), a fraction of a second
    assert 0.15 < slow["short"] < 0.61 and 0.05 < slow["delay"] < 0.35
    assert stop["short"] == 0.0 and stop["peak"] >= 4.0              # a stop from speed passes the limit
    res = ctrl_replay.summary(eps)
    assert res["all"]["n"] == 2 and res["ped"]["n"] == 1 and res["give"]["short"] is None
    assert "歩行者・横断歩道" in ctrl_replay.markdown(["x"], {"x": {"groups": res}})


def test_ctrl_replay_finds_the_brake_that_comes_off_late(tmp_path):
    import evaluate
    import ctrl_replay
    import long_report as lr
    from keisim.control import SpeedController

    def drive(folder, **kw):
        # 4 m/s, a target of 0 for half a second (4 m/s^2 of braking), then the target is back at 4 m/s
        targets = [4.0] * 20 + [0.0] * 5 + [4.0] * 40
        sc, v, rows = SpeedController(**kw), 4.0, []
        for i, t in enumerate(targets):
            thr, brk = sc(t, v, 0.1)
            rows.append([round(i * 0.1, 2), 0.0, v, [0.0, thr, brk], "cruise", 3, t, None, -1, None] + [None] * 6)
            v = max(v + 0.1 * ctrl_replay.asked((thr, brk), v), 0.0)
        os.makedirs(folder)
        with open(os.path.join(folder, "1_2.json"), "w") as f:
            json.dump({"keys": evaluate.LONG_KEYS, "rows": rows, "stops": [], "s_start": 0.0, "dt": 0.1, "args": {},
                       "result": {"town": 1, "episode": 2, "status": "success"}}, f)
        return lr.load_run(os.path.join(folder, "1_2.json"))

    assert ctrl_replay.overruns(drive(tmp_path / "plain")) == []     # the PI controller lets go at once
    r = drive(tmp_path / "limited", jerk=(3.0, 6.0, 3.5))
    (e,) = ctrl_replay.overruns(r)
    # from 4 m/s^2 the brake would come off at 3 m/s^3 in more than a second: the car (1.3 m/s by then) stands before
    assert e["t"] == pytest.approx(2.5) and 0.3 < e["dur"] < 1.2 and e["lost"] > 1.0 and e["stood"]
    s = ctrl_replay.overrun_summary([e], int((r["v"] > 0.05).sum()))
    assert s["n"] == 1 and s["stood"] == 1 and 0.0 < s["steps_share"] < 1.0
    assert "止まってしまった回数" in ctrl_replay.overrun_markdown(["x"], {"x": {"overrun": s}})
    assert ctrl_replay.overruns(drive(tmp_path / "let_go", jerk=(3.0, 6.0, 3.5, 100.0))) == []    # with J_REL: none


# ------------------------------------------------------------------------ L4: the speed head read at a quantile
def test_quantile_speed_is_the_reports_quantile_decode():
    import long_report as lr
    from keipilot.safety import quantile_speed, speed_decode_q
    rng = np.random.default_rng(0)
    p = rng.dirichlet(np.full(12, 0.3), 200)
    p[:12] = np.eye(12)                                                          # all of it in one bin
    p[12] = 0.0; p[12, 0], p[12, 5] = 0.5, 0.5                                   # of two minds: 0 or 5 m/s
    for q in (0.2, 0.3, 0.4, 0.5):
        assert np.allclose([quantile_speed(x, q) for x in p], lr.quantile_decode(p, q), atol=1e-6)
    assert quantile_speed(p[12], 0.3) == pytest.approx(0.1) and float((p[12] * np.arange(12)).sum()) == 2.5
    assert quantile_speed(np.eye(12)[7], 0.3) == pytest.approx(6.8) and quantile_speed(np.eye(12)[0], 0.3) == 0.0
    assert quantile_speed(p[12] * 3.0, 0.3) == pytest.approx(0.1)                # the log's rounded sums: normalised
    assert speed_decode_q(None) is None and speed_decode_q("mean") is None
    assert speed_decode_q("q30") == pytest.approx(0.3) and speed_decode_q("q50") == pytest.approx(0.5)
    for bad in ("q60", "q5", "median", "q", "q3x", 0.3):
        with pytest.raises(ValueError):
            speed_decode_q(bad)


def test_speed_decode_reads_the_target_before_the_safety_layers():
    from keipilot.safety import BrakeHold, RedHold, apply_safety, quantile_speed
    tl = np.array([0.0, 0.0, 0.0, 1.0])                                          # no light
    plan = lambda probs, v: {"target_speed": v, "speed_probs": np.asarray(probs, float), "tl_probs": tl,
                             "yield_tta": 9.0}
    two = np.zeros(12); two[0], two[4], two[5] = 0.35, 0.35, 0.30               # stop or about 4.5 m/s
    mean = float((two * np.arange(12)).sum())
    for how in (None, "mean"):                                                   # the default: nothing changes
        p = apply_safety(plan(two, mean), 3.0, 0.1, 1, 10.0, speed_decode=how)
        assert p["target_speed"] == mean and "target_speed_raw" not in p
    p = apply_safety(plan(two, mean), 3.0, 0.1, 1, 10.0, speed_decode="q30")
    assert p["target_speed"] == pytest.approx(quantile_speed(two, 0.3)) and p["target_speed"] < 0.5 < mean
    p = apply_safety(plan(two, mean), 3.0, 0.1, 1, 10.0, speed_decode="q40")
    assert mean < p["target_speed"] < 4.0                # 40 %: past the stop's share, so the other speed (not the mean)
    # with layers on, the raw target is the quantile's and the layers work from it
    p = apply_safety(plan(two, mean), 3.0, 0.1, 1, 10.0, BrakeHold(), RedHold(), speed_decode="q30")
    assert p["target_speed_raw"] == pytest.approx(quantile_speed(two, 0.3)) and p["target_speed"] <= p["target_speed_raw"]
    stop = np.zeros(12); stop[0], stop[6] = 0.51, 0.49                           # over 0.5 on a stop: 0 either way
    assert apply_safety(plan(stop, 0.0), 3.0, 0.1, 1, 10.0, speed_decode="q50")["target_speed"] == 0.0
    sure = np.zeros(12); sure[5], sure[6] = 0.5, 0.5                             # a clean two-hot label of 5.5 m/s
    assert apply_safety(plan(sure, 5.5), 5.0, 0.1, 1, 10.0, speed_decode="q30")["target_speed"] == pytest.approx(5.1)
    with pytest.raises(ValueError):
        apply_safety(plan(sure, 5.5), 5.0, 0.1, 1, 10.0, speed_decode="q99")


def test_evaluate_reads_the_speed_at_a_quantile(tmp_path):
    pytest.importorskip("onnxruntime")
    if not os.path.exists(MC):
        pytest.skip(f"{MC} is not here (the released weights)")
    from keipilot.safety import quantile_speed
    mc = ["--agent", "onnx", "--onnx", MC, "--rig", "wide_narrow", "--onnx_threads", "2", *SAFE, "--max_steps", "40"]
    rows = {}
    for name, extra in (("plain", []), ("mean", ["--speed_decode", "mean"]), ("q30", ["--speed_decode", "q30"])):
        out = _evaluate(tmp_path, name, *mc, *extra, "--long_log", str(tmp_path / name))
        d = json.loads((tmp_path / name / "1000_9000.json").read_text())
        rows[name] = d["rows"]
        assert out["args"].get("speed_decode") == (None if name != "q30" else "q30")       # off: the file as before
        assert d["args"].get("speed_decode") == out["args"].get("speed_decode")
    assert rows["plain"] == rows["mean"]                                         # the default is the run without it
    K = {k: i for i, k in enumerate(json.loads((tmp_path / "q30" / "1000_9000.json").read_text())["keys"])}
    for row in rows["q30"]:
        p = np.array(row[K["speed_probs"]])
        want = 0.0 if p[0] > 0.5 else quantile_speed(p, 0.3)
        assert abs(want - row[K["target_raw"]]) < 0.06                           # (the log's probabilities: 3 digits)
        assert row[K["target_model"]] <= row[K["target_raw"]] + 1e-6
    r = subprocess.run([sys.executable, "scripts/evaluate.py", "--agent", "expert", "--speed_decode", "q30"], cwd=ROOT,
                       capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120)
    assert r.returncode == 2 and "--speed_decode" in r.stderr


def test_report_names_the_decode_a_run_used():
    import long_report as lr
    r = _run(np.full(40, 6.0))
    r.update(probs=np.tile(np.eye(12)[6], (40, 1)), tr=np.full(40, 5.6), args={"speed_decode": "q30"}, model=True)
    D = lr.distribution([r])
    assert D["decode"] == "q30" and D["free_steps"] == 40
    assert "分位点 30 %" in lr._decode_ja("in_use", D) and lr._decode_ja("q40", D) == lr.DECODE_JA["q40"]
    r["args"] = {}
    D = lr.distribution([r])
    assert D["decode"] == "mean" and lr._decode_ja("in_use", D) == lr.DECODE_JA["in_use"]
    assert lr._decode_ja("in_use", {}) == lr.DECODE_JA["in_use"]                 # the reports written before L4


def test_decode_replay_reads_the_same_give_way_stops_with_other_decodes(tmp_path):
    import decode_replay as dr
    import evaluate
    import hold_delay_report
    import long_report as lr
    from keipilot.safety import quantile_speed

    two = [0.35] + [0.0] * 4 + [0.65] + [0.0] * 6                  # of two minds: stop, or 5 m/s
    go, stop = [0.0] * 5 + [1.0] + [0.0] * 6, [0.9] + [0.0] * 4 + [0.1] + [0.0] * 6
    decode = lambda p, how: 0.0 if p[0] > 0.5 else (float(np.dot(p, np.arange(12))) if how == "mean"
                                                    else quantile_speed(p, int(how[1:]) / 100))

    def write(folder, how):
        """3 m/s all along. The expert gives way for 4 s from 2.0 s (the head: of two minds for 3.5 s, then a stop)
        and for 0.3 s from 8.0 s (the head: go); row 30 has the brake hold on."""
        os.makedirs(folder)
        rows = []
        for i in range(120):
            give, flick = 20 <= i < 60, 80 <= i < 83
            p = two if 20 <= i < 55 else stop if 55 <= i < 60 else go
            raw = round(decode(p, how), 3)
            tm = min(raw, 1.0) if i == 30 else raw
            rows.append([round(i * 0.1, 2), round(0.3 * i, 2), 3.0, [0.0, 0.2, 0.0], "yield" if give else "crossing" if flick else
                         "cruise", 3, 0.0 if give or flick else 5.0, None, -1, None, tm, raw, [int(i == 30), 0, 0], p,
                         [0, 0, 0, 1], 9.0])
        with open(os.path.join(folder, "1_2.json"), "w") as f:
            json.dump({"keys": evaluate.LONG_KEYS, "rows": rows, "stops": [], "s_start": 0.0, "dt": 0.1,
                       "args": {"speed_decode": how} if how != "mean" else {},
                       "result": {"town": 1, "episode": 2, "status": "success", "distance": 36.0}}, f)

    write(tmp_path / "mean", "mean")
    write(tmp_path / "q30", "q30")
    (r,) = lr.load_dir(str(tmp_path / "mean"))
    assert dr.stop_events(r, r["tm"]) == [(20, 3.5, 4.0), (80, None, 0.3)]          # late, and never (a flicker)
    rows = [[r["t"][i], r["v"][i], r["reason"][i], r["tm"][i], r["te"][i]] for i in range(r["n"])]
    assert hold_delay_report.events(rows, (0, 1, 2, 3, 4), hold_delay_report.GROUPS["give"])[0] == [3.5, None]
    assert dr.target(r, "mean") is r["tm"]
    q30, q40 = dr.target(r, "q30"), dr.target(r, "q40")
    assert q30[25] == pytest.approx(0.357, abs=0.01) and q40[25] == pytest.approx(4.58, abs=0.01)
    assert q30[30] == pytest.approx(0.357, abs=0.01) and q40[30] == 1.0             # held: the lower of the two
    assert dr.stop_events(r, q30)[0] == (20, 0.0, 4.0) and dr.stop_events(r, q40)[0] == (20, 3.5, 4.0)
    S = dr.summary([r])
    assert (S["decode"], S["events"], S["real"], S["in_time"], S["never"]) == ("mean", 2, 1, 0, 1)
    assert S["late_p0"] == 1 and S["late_p0_real"] == 1                             # the flicker: p[0] stays at 0
    assert [S["open"][k]["in_time"] for k in dr.DECODES] == [0, 0, 1, 1]
    assert S["falls"] == 1 and S["hard_steps"] == 0 and S["free_raw_ratio"] == pytest.approx(1.0)
    assert S["free_v_ratio"] == pytest.approx(0.6)

    (r,) = lr.load_dir(str(tmp_path / "q30"))                                       # driven with q30: the same events
    S = dr.summary([r])
    assert (S["decode"], S["events"], S["in_time"], S["in_time_real"]) == ("q30", 2, 1, 1) and S["late_p0"] == 0
    assert [S["open"][k]["in_time"] for k in dr.DECODES] == [0, 0, 1, 1]
    out = tmp_path / "out.json"
    res = subprocess.run([sys.executable, "tools/decode_replay.py", f"{tmp_path / 'mean'},{tmp_path / 'q30'}",
                          str(tmp_path / "q30"), "--labels", "both", "q30", "--json", str(out)], cwd=ROOT,
                         capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300)
    assert res.returncode == 0, res.stderr[-2000:]
    d = json.loads(out.read_text(encoding="utf-8"))
    assert d["runs"]["both"]["decode"] == "mixed" and d["runs"]["both"]["events"] == 4 and d["runs"]["q30"]["routes"] == 1
    assert "譲る場面の停止" in res.stdout and "q30 で読むと" in res.stdout
    md = dr.events_markdown({"m": lr.load_dir(str(tmp_path / "mean")), "q": lr.load_dir(str(tmp_path / "q30"))})
    body = [[c.strip() for c in line.strip("|").split("|")] for line in md.splitlines()[2:]]
    #        run  route  t      reason      v      hold   delay             p0 first / max   mean   q30    late
    assert body[0] == ["m", "2", "2.0", "yield", "3.0", "4.0", "3.5", "0.35", "0.35", "3.5", "0.0", "遅れ"]
    assert body[1] == ["m", "2", "8.0", "crossing", "3.0", "0.3", "止まらないまま", "0.00", "0.00"] + ["止まらないまま"] * 2 + ["遅れ"]
    assert body[2][:2] + body[2][6:] == ["q", "2", "0.0", "0.35", "0.35", "3.5", "0.0", ""] and len(body) == 4
    res = subprocess.run([sys.executable, "tools/decode_replay.py", str(tmp_path / "mean"), "--labels", "m", "--events"],
                         cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300)
    assert res.returncode == 0 and res.stdout.strip() == "\n".join(md.splitlines()[:4])
