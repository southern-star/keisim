"""evaluate.py --view: a window on the PC to watch a run while it goes, light enough to leave the control loop alone.

The loop hands over a snapshot a few times a second at most (`hz`): the camera image(s), the paths, the bird's-eye
view and the text, all taken between two ticks (the BEV is the one part that reads the simulator, so the loop draws it).
A thread of its own scales, projects, writes and shows it; a snapshot that comes while it is still busy replaces the
one waiting (nothing queues up), so the loop never waits for the window. Esc or closing the window stops the showing,
not the run. Nothing more is asked of the driving agent (no seg from the Pi): the panel beside the text shows the
second camera of a rig, else the model's light probabilities.
"""
from __future__ import annotations

import threading
import time

import cv2
import numpy as np

from .config import TL_NAMES
from .viz import TL_COL, compose_dashboard, text_block


class LiveView:
    def __init__(self, cam, hz=5.0, title="KeiSim live"):
        self.cam, self.period, self.title = cam, 1.0 / max(float(hz), 0.1), title
        self._cv = threading.Condition()
        self._snap = None
        self._busy = False
        self._stop = False
        self.closed = False             # Esc / the window closed: no more snapshots
        self._t_last = -1e9
        self.offered = self.shown = self.skipped = 0
        self.forced = 0                 # snapshots the loop took without the time for them (evaluate.view_wanted)
        self.draw_ms = []               # the thread's time per frame
        self.snap_ms = []               # the loop's time per snapshot (the caller adds it: the load on the loop)
        self.thread = threading.Thread(target=self._run, name="liveview", daemon=True)
        self.thread.start()

    def due(self):
        """Time for a snapshot (the loop builds one only then): the period is up and the window is not closed."""
        return not self.closed and time.perf_counter() - self._t_last >= self.period

    def since(self):
        """Seconds since the last snapshot (a large number before the first)."""
        return time.perf_counter() - self._t_last

    def offer(self, snap):
        """snap: rgb, pose, paths [(pts_local, bgr)], bev, lines, title, and optionally side (an image for the
        panel beside the text) or tl_probs."""
        self._t_last = time.perf_counter()
        with self._cv:
            if self._snap is not None or self._busy:
                self.skipped += 1
            self._snap = snap
            self.offered += 1
            self._cv.notify()

    def close(self):
        with self._cv:
            self._stop = True
            self._cv.notify()
        self.thread.join(5)

    def summary(self):
        def st(v):
            a = np.asarray(v, float)
            return None if not len(a) else {"median": round(float(np.median(a)), 2),
                                             "p95": round(float(np.percentile(a, 95)), 2),
                                             "max": round(float(a.max()), 2)}
        return {"offered": self.offered, "shown": self.shown, "skipped": self.skipped, "forced": self.forced,
                "closed": self.closed,
                "snap_ms": st(self.snap_ms), "draw_ms": st(self.draw_ms)}

    def frame(self, snap):
        return view_frame(self.cam, snap)

    def _run(self):
        try:
            cv2.namedWindow(self.title, cv2.WINDOW_AUTOSIZE)
            while True:
                with self._cv:
                    if self._snap is None and not self._stop:
                        self._cv.wait(0.05)     # wake now and then to keep the window answering
                    if self._stop:
                        break
                    snap, self._snap = self._snap, None
                    self._busy = snap is not None
                if snap is not None:
                    t0 = time.perf_counter()
                    img = self.frame(snap)
                    cv2.imshow(self.title, img)
                    self.draw_ms.append((time.perf_counter() - t0) * 1e3)
                    self.shown += 1
                    with self._cv:
                        self._busy = False
                key = cv2.waitKey(1)
                if key == 27 or cv2.getWindowProperty(self.title, cv2.WND_PROP_VISIBLE) < 1:
                    self.closed = True
                    break
        finally:
            try:
                cv2.destroyWindow(self.title)
            except cv2.error:
                pass


def view_frame(cam, snap):
    """The window's picture for one snapshot (960 x 480, keisim.viz.compose_dashboard's layout)."""
    side = snap.get("side")
    if side is None:
        side = np.full((160, 320, 3), 28, np.uint8)
        p = snap.get("tl_probs")
        if p is not None:                   # the model's light head, as bars
            names = list(TL_NAMES) + ["red, right ok"]          # five classes: a red with a right arrow
            for i, v in enumerate(np.asarray(p, float)[:len(names)]):
                y = 10 + i * 30
                cv2.putText(side, names[i], (8, y + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1,
                            cv2.LINE_AA)
                cv2.rectangle(side, (120, y), (120 + int(190 * v), y + 16), TL_COL[i if i < len(TL_COL) else 0], -1)
    f = compose_dashboard(snap["rgb"], snap["bev"], side, snap["lines"], cam=cam, pose=snap["pose"],
                          paths=snap["paths"], title=snap.get("title"))
    if snap.get("badge"):                   # the time and the realtime state, at the foot of the camera view
        text_block(f, [snap["badge"]], org=(8, 290), scale=0.5)
    return f
