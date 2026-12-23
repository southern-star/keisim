"""KeiPilot through ONNX Runtime, without torch: the agent a Raspberry Pi runs (docs/raspi.md).

OnnxAgent has KeiPilotAgent's act() / plan() / reset() on a file of scripts/export_onnx.py, with numpy and onnxruntime
alone: the condition features (KeiPilot.encode_cond / encode_speed / encode_mem / encode_route) and decode_speed
written again in numpy, the safety layers of keipilot/safety.py and keisim's PlanFollower. What the model takes and
gives is read from the session's input and output names, so one class serves every exported model:
  img (1,3,H,W) or imgs (1,K,3,H,W)  one camera or a rig of K (in the rig's order)
  stand, route                       given only when the model takes them
  yield_tta                          YieldHold only when the model gives it (as KeiPilotAgent: else an error)
  tl_probs                           4 or 5 classes, passed on as they are (RedHold reads their number)
"""
from __future__ import annotations

import hashlib
import os
import time
from types import SimpleNamespace

import numpy as np

from keisim.control import PlanFollower

from .safety import STAND_CAP, BrakeHold, RedHold, YieldHold, apply_safety, stand_update

# keipilot/model.py's constants (tests/test_onnx_agent.py checks they agree)
N_CMD = 3
GOAL_FAR = 100.0
SPEED_BINS = np.arange(0.0, 12.0, 1.0, dtype=np.float32)       # 0..11 m/s


def _f32(x):
    return np.asarray(x, np.float32)


def encode_cond(cmd, tp):
    """KeiPilot.encode_cond: cmd (B,) int, tp (B,2) metres in the ego frame -> (B,7) float32."""
    cmd = np.asarray(cmd, np.int64).reshape(-1)
    tp = _f32(tp).reshape(-1, 2)
    onehot = np.eye(N_CMD, dtype=np.float32)[cmd]
    dist = np.linalg.norm(tp, axis=-1, keepdims=True)
    return np.concatenate([onehot, np.clip(tp / np.float32(40.0), -3, 3), np.log1p(dist) / np.float32(4.0),
                           np.arctan2(tp[:, 1:2], tp[:, 0:1]) / np.float32(3.1416)], -1).astype(np.float32)


def encode_speed(v):
    """KeiPilot.encode_speed: v (B,) m/s -> (B,3) float32."""
    v = np.clip(_f32(v).reshape(-1), 0.0, 20.0)[:, None]
    return np.concatenate([v / np.float32(10.0), (v / np.float32(10.0)) ** 2, np.log1p(v) / np.float32(2.5)],
                          -1).astype(np.float32)


def encode_mem(m):
    """KeiPilot.encode_mem: m (B,) metres since the ego last stood -> (B,3) float32."""
    m = np.clip(_f32(m).reshape(-1), 0.0, 10.0)[:, None]
    return np.concatenate([m / np.float32(10.0), np.exp(-m / np.float32(1.5)), np.exp(-m / np.float32(5.0))],
                          -1).astype(np.float32)


def encode_route(pts, goal_d):
    """KeiPilot.encode_route: pts (B, ROUTE_PTS, 2) metres in the ego frame, goal_d (B,) metres (inf: none)."""
    pts = _f32(pts)
    p = np.clip(pts / np.float32(40.0), -3, 3).reshape(pts.shape[0], -1)
    g = np.clip(np.nan_to_num(_f32(goal_d).reshape(-1), posinf=GOAL_FAR), 0.0, GOAL_FAR)[:, None].astype(np.float32)
    return np.concatenate([p, g / np.float32(GOAL_FAR), np.exp(-g / np.float32(8.0)), np.exp(-g / np.float32(30.0)),
                           (g < GOAL_FAR).astype(np.float32)], -1).astype(np.float32)


def decode_speed(probs):
    """KeiPilot.decode_speed on the speed head's probabilities (the ONNX graph's speed_probs, already a softmax):
    (target speed (B,), probs). A stop probability over 0.5 reads as 0."""
    p = _f32(probs)
    v = (p * SPEED_BINS).sum(-1)
    return np.where(p[:, 0] > 0.5, np.float32(0.0), v).astype(np.float32), p


def bgr_to_input(bgr):
    """An observation image (H,W,3 BGR uint8) or a rig's list of them -> the graph's (1,3,H,W) or (1,K,3,H,W) RGB
    float32 0..255 (the normalisation is inside the graph). The one place the channels are swapped, as
    KeiPilotAgent._tensor does."""
    if isinstance(bgr, (list, tuple)):
        return np.stack([bgr_to_input(b)[0] for b in bgr])[None]
    return np.ascontiguousarray(np.asarray(bgr)[:, :, ::-1].transpose(2, 0, 1), dtype=np.float32)[None]


def onnx_n_cams(path):
    """How many camera images an exported model takes (its img / imgs input)."""
    import onnxruntime as ort
    shapes = {i.name: i.shape for i in ort.InferenceSession(path, providers=["CPUExecutionProvider"]).get_inputs()}
    return int(shapes["imgs"][1]) if "imgs" in shapes else 1


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class OnnxAgent:
    speed_decode = None     # evaluate.py --speed_decode: "q30", ... (keipilot.safety.apply_safety); None: the mean

    def __init__(self, onnx_path, brake_hold=False, red_hold=False, yield_hold=None, start_hold=False, threads=None,
                 providers=None):
        """Arguments as KeiPilotAgent's (onnx_path: a file of scripts/export_onnx.py). threads: ONNX Runtime's
        intra_op_num_threads (None: its default; give it for steady timings). providers: default CPU."""
        import onnxruntime as ort
        so = ort.SessionOptions()
        if threads:
            so.intra_op_num_threads = int(threads)
            so.inter_op_num_threads = 1
        self.path = onnx_path
        self.threads = threads
        self.session = ort.InferenceSession(onnx_path, so, providers=providers or ["CPUExecutionProvider"])
        self.inputs = {i.name: list(i.shape) for i in self.session.get_inputs()}
        self.outputs = [o.name for o in self.session.get_outputs()]
        if "imgs" in self.inputs:
            n_cams = int(self.inputs["imgs"][1])
        elif "img" in self.inputs:
            n_cams = 1
        else:
            raise ValueError(f"{onnx_path}: no img / imgs input ({list(self.inputs)})")
        shape = self.inputs.get("imgs", self.inputs.get("img"))
        # what the scripts read off agent.model (KeiPilotAgent's is the torch model)
        self.model = SimpleNamespace(n_cams=n_cams, image_hw=(int(shape[-2]), int(shape[-1])),
                                     speed_input="speed" in self.inputs, mem_input="stand" in self.inputs,
                                     route_input="route" in self.inputs, aux_yield="yield_tta" in self.outputs,
                                     history=False, seg="seg" in self.outputs, n_tl=int(self.session.get_outputs()[
                                         self.outputs.index("tl_probs")].shape[-1]))
        self.follower = PlanFollower()
        self.set_safety(brake_hold, red_hold, yield_hold, start_hold)
        self.stand_m = STAND_CAP
        self._sha = None

    def set_safety(self, brake_hold=False, red_hold=False, yield_hold=None, start_hold=False):
        """New safety layers (the constructor's, and the LAN link's configure). yield_hold: None / False, True (its
        defaults) or the values of YieldHold's arguments. self.safety: what was set, as the configure reply gives it."""
        if yield_hold is not None and not isinstance(yield_hold, bool):
            yield_hold = tuple(float(x) for x in yield_hold) or True        # [] = its defaults
        yh = None if not yield_hold else YieldHold() if yield_hold is True else YieldHold(*yield_hold)
        if yh and not self.model.aux_yield:
            raise ValueError("yield_hold needs a model with the yield_tta head (this ONNX file has no yield_tta output)")
        self.hold = BrakeHold() if brake_hold else None
        self.red_hold = RedHold(start=start_hold) if red_hold or start_hold else None
        self.yield_hold = yh
        self.safety = {"brake_hold": bool(brake_hold), "red_hold": bool(red_hold), "start_hold": bool(start_hold),
                       "yield_hold": None if not yield_hold else True if yield_hold is True else list(yield_hold)}

    @property
    def sha256(self):
        if self._sha is None:
            self._sha = file_sha256(self.path)
        return self._sha

    def info(self):
        """What the model is (the LAN link's hello)."""
        import onnxruntime as ort
        return {"model": os.path.basename(self.path), "sha256": self.sha256, "n_cams": self.model.n_cams,
                "inputs": self.inputs, "outputs": self.outputs, "onnxruntime": ort.__version__,
                "providers": self.session.get_providers(), "threads": self.threads}

    def reset(self):
        self.follower.reset()
        if self.hold:
            self.hold.reset()
        if self.yield_hold:
            self.yield_hold.reset()
        self.stand_m = STAND_CAP

    def feeds(self, rgb_bgr, command, target_point, speed=None, stand_m=None, route=None, goal_d=None):
        """The session's inputs for one observation."""
        n = len(rgb_bgr) if isinstance(rgb_bgr, (list, tuple)) else 1
        if self.model.n_cams != n:
            raise ValueError(f"the model takes {self.model.n_cams} camera images (got {n})")
        f = {"imgs" if "imgs" in self.inputs else "img": self._images(rgb_bgr),
             "cond": encode_cond([int(command)], np.asarray(target_point, np.float32)[None])}
        if "speed" in self.inputs:
            if speed is None:
                raise ValueError("this ONNX model takes the speed (its 'unknown' embedding is not exported)")
            f["speed"] = encode_speed([float(speed)])
        if "stand" in self.inputs:
            if stand_m is None:
                raise ValueError("this ONNX model takes stand_m (its 'unknown' embedding is not exported)")
            f["stand"] = encode_mem([float(stand_m)])
        if "route" in self.inputs:
            if route is None:
                raise ValueError("this ONNX model takes the route ahead (its 'unknown' embedding is not exported)")
            f["route"] = encode_route(np.asarray(route, np.float32)[None],
                                      [float("inf") if goal_d is None else float(goal_d)])
        return f

    def _images(self, rgb_bgr):
        """The observation's images as the model takes them (here the graph's float32 input; HailoAgent's differ)."""
        return bgr_to_input(rgb_bgr)

    def infer(self, names, feeds, ms=None):
        """The model on feeds -> the outputs names, in order (here the session; HailoAgent runs its head and tail and
        puts their times in ms)."""
        return self.session.run(names, feeds)

    def output_names(self, with_seg=False):
        """The outputs run() asks the session for (never depth; seg only with_seg)."""
        if with_seg and not self.model.seg:
            raise ValueError(f"{os.path.basename(self.path)} has no seg output (a driving-only file: "
                             "scripts/onnx_drive_only.py); run without the seg (no --videos)")
        return [n for n in self.outputs if n != "depth" and (with_seg or n != "seg")]

    def run(self, feeds, with_seg=False):
        """The session on feeds -> KeiPilotAgent.plan's dict."""
        names = self.output_names(with_seg)
        return self.decode(dict(zip(names, self.infer(names, feeds))), with_seg)

    @staticmethod
    def decode(out, with_seg=False):
        """The session's outputs by name -> KeiPilotAgent.plan's dict (scripts/pi_bench.py times it apart)."""
        v, p = decode_speed(out["speed_probs"])
        tl_probs = out["tl_probs"][0]
        res = {"path": out["path"][0], "target_speed": float(v[0]), "speed_probs": p[0],
               "tl": int(tl_probs.argmax()), "tl_probs": tl_probs}
        if with_seg:        # (rigs: the first camera's)
            res["seg"] = out["seg"][0].astype(np.uint8)
        if "yield_tta" in out:
            res["yield_tta"] = float(out["yield_tta"][0])
        return res

    def plan(self, rgb_bgr, command, target_point, with_seg=False, speed=None, prev_bgr=None, stand_m=None,
             route=None, goal_d=None):
        """KeiPilotAgent.plan (prev_bgr: history models are not exported, so ignored)."""
        return self.run(self.feeds(rgb_bgr, command, target_point, speed, stand_m,
                                   route if self.model.route_input else None, goal_d), with_seg)

    def act(self, rgb_bgr, command, target_point, speed, dt, with_seg=False, route=None, goal_d=None, ms=None):
        """KeiPilotAgent.act (plan() in its steps). ms: a dict to get the parts' times in milliseconds (pre: stand_m
        and the inputs, infer: the session (HailoAgent: also its head and tail), post: decode_speed, the safety layers
        and the follower)."""
        t0 = time.perf_counter()
        self.stand_m = stand_update(self.stand_m, speed, dt)
        feeds = self.feeds(rgb_bgr, command, target_point, speed, self.stand_m,
                           route if self.model.route_input else None, goal_d)
        names = self.output_names(with_seg)
        t1 = time.perf_counter()
        raw = self.infer(names, feeds, ms)
        t2 = time.perf_counter()
        p = self.decode(dict(zip(names, raw)), with_seg)
        apply_safety(p, speed, dt, command, self.stand_m, self.hold, self.red_hold, self.yield_hold, self.speed_decode)
        action = self.follower(p["path"], p["target_speed"], speed, dt)
        if ms is not None:
            ms.update(pre=(t1 - t0) * 1e3, infer=(t2 - t1) * 1e3, post=(time.perf_counter() - t2) * 1e3)
        return action, p
