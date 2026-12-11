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
