"""KeiSim Next as KeiSim's camera: the training town (keisim/training_town.py) drawn by web/next in headless Chrome on
the GPU, driven through web/next/tools/teach_server.mjs. The world is KeiSim's own as ever (the expert, the other cars,
the people, the lights); KeiSim Next only puts each moment up and takes the pictures, with the very code that takes
them when KeiPilot drives there (web/next/src/pilot.js, teach.js), and every pixel's class with them.

Same contract as KeiViewRenderer: render_rig() returns [(bgr uint8 HxWx3, semantic class ids HxW or None)]. Only the
rig KeiPilot Mc drives with (wide_narrow), and only the towns of numbered_town(): KeiSim Next makes up houses, trees,
signs and shops anew from the town's number, on the same streets.

What the simulator learns from the page: where the houses stand (Town.buildings), so that the expert's rules about who
can be seen (Traffic.visible_from) go by the walls that are in the picture.
"""
from __future__ import annotations

import atexit
import base64
import json
import math
import os
import subprocess
import sys

import numpy as np

from ..config import CAMERA_RIGS, SEM

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
NEXT_DIR = os.path.join(ROOT, "web", "next")

# hour and road of a drive (web/next/src/world/training/training.js: mood), each as likely as the others. The hour is
# moved a little from drive to drive (h: from, to), so that the shadows never fall twice the same way
MOODS = (("night", "wet"), ("noon", "dry"), ("dusk", "dry"), ("morning", "rain"), ("night", "dry"), ("dusk", "wet"),
         ("morning", "dry"), ("night", "rain"), ("noon", "wet"), ("dawn", "dry"))
HOURS = {"dawn": (7.8, 8.4), "morning": (8.8, 11.0), "noon": (11.0, 14.6), "dusk": (15.4, 16.2), "night": (21.5, 21.5)}
MAX_DIST = 260.0            # m: the other cars and people within this far of the car are sent


def mood_name(k):
    return "_".join(MOODS[k])


def house_boxes(rows):
    """rows of the page's layout (centre x, y and the four corners in order) -> Town.buildings entries."""
    out = []
    for r in np.asarray(rows, float).reshape(-1, 10):
        c = r[2:].reshape(4, 2)
        e, f = c[1] - c[0], c[2] - c[1]
        l, w = math.hypot(*e), math.hypot(*f)
        if min(l, w) < 0.05:
            continue
        x, y = c.mean(axis=0)
        out.append({"x": float(x), "y": float(y), "yaw": math.atan2(e[1], e[0]), "l": l, "w": w, "h": 6.0,
                    "color": np.array([190.0, 190.0, 190.0])})
    return out


def keep_lamps(seg):
    """The shards keep the labels at half size, every other pixel (ShardWriter._seg), and there a lit lamp of one or two
    pixels, as the real heads have them from 40 m on, would be lost by chance: it fills its block of 2 x 2."""
    lamp = (seg >= SEM["tl_red"]) & (seg <= SEM["tl_green"])
    if lamp.any():
        for y, x in {(y // 2 * 2, x // 2 * 2) for y, x in zip(*(v.tolist() for v in np.nonzero(lamp)))}:
            b = seg[y:y + 2, x:x + 2]
            b[:] = b[lamp[y:y + 2, x:x + 2]][0]
    return seg


class NextRenderer:
    def __init__(self, cameras, node="node", log_path=None):
        if tuple(cameras) != CAMERA_RIGS["wide_narrow"]:
            raise ValueError("KeiSim Next has KeiPilot Mc's cameras only (--rig wide_narrow)")
        self.cameras = tuple(cameras)
        self.town = None
        self._id, self._light, self._new_episode = 0, None, True
        self.last_ms = self.town_ms = 0.0
        log_path = log_path or os.environ.get("NEXT_LOG")          # the server's stderr
        self._log = open(log_path, "ab") if log_path else subprocess.DEVNULL
        self.proc = subprocess.Popen([node, "tools/teach_server.mjs"], cwd=NEXT_DIR, stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=self._log)
        hello = self._read()
        if not hello.get("ok"):
            raise RuntimeError(f"KeiSim Next's server failed: {hello}")
        atexit.register(self.close)

    # ------------------------------------------------------------------ protocol
    def _read(self):
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("KeiSim Next's server exited (NEXT_LOG=file shows why; is `npm install` done in web/?)")
        return json.loads(line)

    def _call(self, req):
        self._id += 1
        req["id"] = self._id
        self.proc.stdin.write((json.dumps(req, separators=(",", ":")) + "\n").encode())
        self.proc.stdin.flush()
        r = self._read()
        if not r.get("ok"):
            raise RuntimeError(f"KeiSim Next {req.get('op')}: {r.get('error')}")
        return r

    # ------------------------------------------------------------------ API
    def load_town(self, town, town_cfg=None):
        """town: keisim.training_town.numbered_town(). Opens the page with its number, tells it the timing of the
        lights, and gives the town the houses the page has built."""
        number = getattr(town, "number", None)
        if number is None:
            raise ValueError("KeiSim Next draws the training town only (keisim.training_town.numbered_town, "
                             "collect.py --training_towns)")
        if self.town != number:
            lights = [{"id": J.id, "green": J.green, "yellow": J.yellow, "allred": J.allred, "offset": J.offset,
                       "phases": J.phases} for J in town.junctions if J.signalized]
            r = self._call({"op": "town", "seed": int(number), "junctions": lights})
            heads = [[int(h["junction"]), int(h["phase"])] for h in town.signal_heads]
            if r["heads"] != heads:
                raise RuntimeError("the training town of the page is not this one: python scripts/export_training.py")
            self.town, self.town_ms, self._houses = number, float(r["ms"]), house_boxes(r["houses"])
            self.people = int(r["people"])
            if "swiftshader" in r["gl"].lower() or "llvmpipe" in r["gl"].lower():
                print(f"KeiSim Next draws without the graphics card ({r['gl']}): a picture takes seconds", file=sys.stderr)
            self._new_episode = True
        if not town.buildings:
            town.buildings, town._building_edges = self._houses, None

    def new_episode(self, rng=None):
        """The next picture begins a new drive: hour and road from MOODS (without rng: the first, at night after the
        rain). Returns the name of the mood."""
        k = 0 if rng is None else int(rng.integers(len(MOODS)))
        sky, road = MOODS[k]
        self._light = {"sky": sky, "road": road, "hour": sum(HOURS[sky]) / 2 if rng is None else float(rng.uniform(*HOURS[sky])),
                       "folk": 0 if rng is None else int(rng.integers(10000))}
        self._new_episode = True
        return mood_name(k)

    def _actors(self, xy, scene):
        veh, ped = [], []
        if len(scene.veh_xy):
            brake = np.asarray(scene.veh_brake)
            for i in np.nonzero(((scene.veh_xy - xy) ** 2).sum(1) < MAX_DIST ** 2)[0]:
                b, g, r = scene.veh_color[i]
                L, W, H = scene.veh_dims[i]
                veh.append([int(i), round(float(scene.veh_xy[i, 0]), 3), round(float(scene.veh_xy[i, 1]), 3),
                            round(float(scene.veh_yaw[i]), 4), round(float(L), 2), round(float(W), 2), round(float(H), 2),
                            int(r), int(g), int(b), int(scene.veh_kind[i]), int(bool(brake[i]))])
        if len(scene.ped_xy):
            d2 = ((scene.ped_xy - xy) ** 2).sum(1)
            near = np.nonzero(d2 < MAX_DIST ** 2)[0]
            if len(near) > self.people:                             # the page has so many figures: the nearest get one
                near = near[np.argsort(d2[near])[:self.people]]
            vel = scene.ped_vel if scene.ped_vel is not None else np.ones(len(scene.ped_xy))
            for i in near:
                ped.append([int(i), round(float(scene.ped_xy[i, 0]), 3), round(float(scene.ped_xy[i, 1]), 3),
                            round(float(scene.ped_yaw[i]), 4), round(float(scene.ped_height[i]), 2),
                            round(float(scene.ped_phase[i]), 3), round(float(vel[i]), 2)])
        return veh, ped

    def render(self, pose, scene, t, want_rgb=True, want_seg=True, offset=None):
        """(bgr, class ids or None) of the first camera."""
        return self.render_rig(pose, scene, t, want_rgb, want_seg, offset, which=[0])[0]

    def render_rig(self, pose, scene, t, want_rgb=True, want_seg=True, offset=None, which=None):
        """[(bgr, class ids or None)] of every camera of the rig (or of the cameras `which`)."""
        x, y, yaw = (float(v) for v in pose)
        v, acc, lat = scene.ego_motion if scene.ego_motion is not None else (0.0, 0.0, 0.0)
        veh, ped = self._actors(np.array([x, y]), scene)
        req = {"op": "render", "ego": [x, y, yaw, float(v), float(acc), float(lat)], "t": float(t), "veh": veh, "ped": ped,
               "labels": bool(want_seg), "reset": self._new_episode}
        if offset is not None:
            req["offset"] = [float(v) for v in offset]
        if self._new_episode:
            if self._light is None:
                self.new_episode()
            req["light"] = self._light
        self._new_episode = False
        r = self._call(req)
        if list(r["lights"]) != [int(v) for v in scene.lamp_state]:
            raise RuntimeError(f"the lights of the picture are not those of the simulator at t = {t}")
        self.last_ms, self.exposure = r["ms"], (r["E"], r["mean"], r["tries"])
        out = []
        for k in range(len(self.cameras)) if which is None else which:
            q = r["views"][k]
            rgb = np.frombuffer(base64.b64decode(q["rgb"]), np.uint8).reshape(q["h"], q["w"], 3)
            seg = None
            if q.get("sem"):
                seg = keep_lamps(np.frombuffer(base64.b64decode(q["sem"]), np.uint8).reshape(q["h"], q["w"]).copy())
            out.append((np.ascontiguousarray(rgb[..., ::-1]), seg))
        return out

    def render_rig_depth(self, *a, **k):
        raise ValueError("KeiSim Next takes no depth pictures (--depth needs --renderer keiview)")

    def close(self):
        if getattr(self, "proc", None) is None or self.proc.poll() is not None:
            return
        try:
            self._call({"op": "quit"})
            self.proc.wait(timeout=20)
        except Exception:
            self.proc.kill()
