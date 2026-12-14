"""evaluate.py --view (keisim/liveview.py): the window's picture, and the checks on the flag. No window is opened."""
import os
import subprocess
import sys

import numpy as np

from keisim.liveview import view_frame

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _snap(**kw):
    s = {"rgb": np.full((160, 320, 3), 90, np.uint8), "pose": (0.0, 0.0, 0.0), "paths": [],
         "bev": np.zeros((480, 320, 3), np.uint8), "lines": ["speed 10 km/h", ("light", (0, 0, 255))],
         "title": "KeiPilot", "badge": "t 12.3 s  action 2 ticks late (held)"}
    s.update(kw)
    return s


def test_the_picture_has_the_dashboards_layout():
    f = view_frame(None, _snap(tl_probs=np.array([0.7, 0.1, 0.1, 0.05, 0.05])))
    assert f.shape == (480, 960, 3) and f.dtype == np.uint8
    side = f[320:, :320]
    assert (side != 28).any()                                    # the light bars, with no second camera
    cam2 = np.full((160, 320, 3), 200, np.uint8)
    g = view_frame(None, _snap(side=cam2))
    assert (g[320:, :320] == 200).all()                          # a rig's second camera beside the text


def test_evaluate_refuses_view_with_more_workers():
    r = subprocess.run([sys.executable, "scripts/evaluate.py", "--agent", "expert", "--view", "--workers", "2",
                        "--only", "1000:9000", "--out", os.devnull], cwd=ROOT, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=120)
    assert r.returncode == 2 and "--view" in r.stderr


def test_real_time_view_draws_at_least_every_gap():
    """--view --realtime: a snapshot when it fits before the next tick, and one at least every VIEW_MAX_GAP_S even
    when it never fits (the parked suite's KeiView kept the window grey: the PC had no 15 ms left in any tick)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("evaluate_view", os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "evaluate.py"))
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)

    class View:
        forced = 0

        def __init__(self, due, since):
            self._due, self._since = due, since

        def due(self):
            return self._due

        def since(self):
            return self._since

    class Clock:
        def __init__(self, slack):
            self._slack = slack

        def slack(self):
            return self._slack

    assert ev.view_wanted(View(True, 0.3), None)                         # lockstep: whenever due
    assert ev.view_wanted(View(True, 0.3), Clock(0.040))                 # time left: yes
    assert not ev.view_wanted(View(False, 9.0), Clock(0.040))            # not due: no
    late = View(True, 0.3)
    assert not ev.view_wanted(late, Clock(0.005)) and late.forced == 0   # no time, shown lately: wait
    starved = View(True, ev.VIEW_MAX_GAP_S + 0.1)
    assert ev.view_wanted(starved, Clock(-0.010)) and starved.forced == 1


def test_the_lights_text_knows_the_right_arrow_and_never_fails():
    """Mc's light head has a fifth class, keipilot.data.TL_ARROW (4): a lit right arrow. The text beside the window's
    camera (and the videos') once indexed TL_NAMES with it and ended a whole run (bigjunction_bk8)."""
    from keipilot.data import N_TL_VISIBLE, TL_ARROW
    from keisim.viz import TL_LABELS, info_lines
    assert len(TL_LABELS) == N_TL_VISIBLE and TL_LABELS[TL_ARROW] == "right arrow"
    lines = info_lines(5.0, 6.0, 0, tl_pred=TL_ARROW, tl_gt=2)
    assert ("light (model): right arrow", (80, 230, 160)) in lines
    assert info_lines(5.0, 6.0, 0, tl_pred=7, tl_gt=-1)[3][0] == "light (model): class 7"
    f = view_frame(None, _snap(lines=lines, tl_probs=np.array([0.1, 0.1, 0.1, 0.1, 0.6])))
    assert f.shape == (480, 960, 3)


def test_a_failing_snapshot_closes_the_window_not_the_run(capsys):
    import importlib.util
    spec = importlib.util.spec_from_file_location("evaluate_take", os.path.join(ROOT, "scripts", "evaluate.py"))
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)

    class View:
        closed = False

        def __init__(self):
            self.offered, self.snap_ms = [], []

        def offer(self, snap):
            self.offered.append(snap)

    v = View()
    ev.view_take(v, lambda: {"ok": 1})
    assert v.offered == [{"ok": 1}] and len(v.snap_ms) == 1 and not v.closed

    def broken():
        return ["red"][4]

    ev.view_take(v, broken)                                       # no exception: the route goes on
    assert v.closed and len(v.offered) == 1 and len(v.snap_ms) == 1
    out = capsys.readouterr()
    assert "IndexError" in out.err and "the run goes on" in out.out
