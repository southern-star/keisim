"""Closed-loop agent wrapper: camera frame -> KeiPilot -> plan -> controls."""
from __future__ import annotations

from collections import deque

import numpy as np
import torch
import torch.nn.functional as F

from keisim.control import PlanFollower

from .model import KeiPilot
# the safety layers and stand_update live in keipilot/safety.py (no torch, for the ONNX agent); importable from here
from .safety import STAND_CAP, BrakeHold, RedHold, YieldHold, apply_safety, stand_update  # noqa: F401


def load_model(ckpt, device="cuda"):
    sd = torch.load(ckpt, map_location="cpu")
    cfg = sd.get("model_cfg", {})
    model = KeiPilot(pretrained=False, **cfg)
    model.load_state_dict(sd["model"])
    model.eval().to(device)
    model.rig = sd.get("rig", "front")          # the camera rig it was trained on (keisim CAMERA_RIGS)
    return model


def checkpoint_rig(ckpt):
    """Camera rig of a checkpoint (scripts set the environment's cameras from it)."""
    return torch.load(ckpt, map_location="cpu").get("rig", "front")


class KeiPilotAgent:
    speed_decode = None     # evaluate.py --speed_decode: "q30", ... (keipilot.safety.apply_safety); None: the mean

    def __init__(self, ckpt, device=None, brake_hold=False, red_hold=False, yield_hold=None, start_hold=False):
        """yield_hold: None (off), True (YieldHold's defaults) or its (on, margin, v, stand[, brake[, none_p,
        after_m]]). start_hold: the red hold also holds starts from a stand (RedHold start=True; implies red_hold)."""
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = load_model(ckpt, self.device).to(memory_format=torch.channels_last)
        self.follower = PlanFollower()
        self.amp = self.device.startswith("cuda")
        self.hold = BrakeHold() if brake_hold else None
        self.red_hold = RedHold(start=start_hold) if red_hold or start_hold else None
        self.yield_hold = None if not yield_hold else YieldHold() if yield_hold is True else YieldHold(*yield_hold)
        if self.yield_hold and not self.model.aux_yield:
            raise ValueError("yield_hold needs a model with the yield_tta head (train.py --aux_weight)")
        self.frames = None                 # history models: the last frames seen, one per control step
        self.stand_m = STAND_CAP           # memory-input models: metres since the ego last stood

    def reset(self):
        self.follower.reset()
        if self.hold:
            self.hold.reset()
        if self.yield_hold:
            self.yield_hold.reset()
        self.frames = None
        self.stand_m = STAND_CAP

    def _tensor(self, bgr):
        if isinstance(bgr, (list, tuple)):          # a camera rig: (1, K, 3, H, W)
            return torch.stack([self._tensor(b)[0] for b in bgr])[None]
        img = torch.from_numpy(np.ascontiguousarray(bgr[:, :, ::-1].transpose(2, 0, 1)))[None].to(self.device)
        return img.contiguous(memory_format=torch.channels_last)

    @torch.no_grad()
    def ground(self, rgb_bgr):
        """The model's segmentation and depth of a rig's images (navigation P4c, keisim/localmap.py model_views):
        [(labels uint8 (H/2, W/2), distances m (H/2, W/2), 0: no surface)] per camera, at keipilot's half resolution
        (the labels upsampled from the head's H/4 as the training's loss does, then argmax)."""
        img = self._tensor(rgb_bgr if isinstance(rgb_bgr, (list, tuple)) else [rgb_bgr])
        if self.model.n_cams == 1:
            img = img[:, 0]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp):
            seg, dep = self.model.forward_ground(img)
        seg = F.interpolate(seg.float(), size=dep.shape[-2:], mode="bilinear", align_corners=False).argmax(1)
        r = self.model.depth_metres(dep)
        return [(s.cpu().numpy().astype(np.uint8), d.cpu().numpy().astype(np.float64)) for s, d in zip(seg, r)]

    @torch.no_grad()
    def plan(self, rgb_bgr, command, target_point, with_seg=False, speed=None, prev_bgr=None, stand_m=None,
             route=None, goal_d=None):
        """rgb_bgr: the camera image, or the list of a rig's images (obs["rgbs"]) for multi-camera models.
        prev_bgr: for history models, the frame `history_dt` s earlier (None: not available yet).
        stand_m: for memory-input models, metres since the ego last stood (None: unknown).
        route, goal_d: for route-input models, the route ahead (ROUTE_PTS, 2) and the distance to the destination
        (obs["route_pts"], obs["goal_d"]; KeiEnv.route_input); None: unknown. Other models ignore them."""
        if self.model.n_cams != (len(rgb_bgr) if isinstance(rgb_bgr, (list, tuple)) else 1):
            raise ValueError(f"the model takes {self.model.n_cams} camera images")
        img = self._tensor(rgb_bgr)
        cmd = torch.tensor([int(command)], device=self.device)
        tp = torch.tensor(np.asarray(target_point, np.float32)[None], device=self.device)
        spd = None if speed is None else torch.tensor([float(speed)], device=self.device)
        stand = None if stand_m is None else torch.tensor([float(stand_m)], device=self.device)
        rt = gd = None
        if self.model.route_input and route is not None:
            rt = torch.tensor(np.asarray(route, np.float32)[None], device=self.device)
            gd = torch.tensor([float("inf") if goal_d is None else float(goal_d)], device=self.device)
        prev = has_prev = None
        if self.model.history:
            prev = self._tensor(prev_bgr) if prev_bgr is not None else torch.zeros_like(img)
            has_prev = torch.tensor([prev_bgr is not None], device=self.device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp):
            out = self.model(img, cmd, tp, with_seg=with_seg, speed=spd, img_prev=prev, has_prev=has_prev,
                             stand_m=stand, route=rt, goal_d=gd)
        v, p = self.model.decode_speed(out["speed_logits"])
        res = {
            "path": out["path"][0].float().cpu().numpy(),
            "target_speed": float(v[0]),
            "speed_probs": p[0].cpu().numpy(),
            "tl": int(out["tl_logits"][0].argmax()),
            "tl_probs": out["tl_logits"][0].float().softmax(-1).cpu().numpy(),
        }
        if with_seg:        # (rigs: the first camera's)
            res["seg"] = out["seg"][0].float().argmax(0).cpu().numpy().astype(np.uint8)
        if "yield_tta" in out:
            res["yield_tta"] = float(out["yield_tta"][0])
        return res

    def act(self, rgb_bgr, command, target_point, speed, dt, with_seg=False, route=None, goal_d=None):
        prev = None
        if self.model.history:
            if self.frames is None:
                self.frames = deque(maxlen=int(round(self.model.history_dt / dt)) + 1)
            self.frames.append(np.array(rgb_bgr, copy=True))
            if len(self.frames) == self.frames.maxlen:
                prev = self.frames[0]
        self.stand_m = stand_update(self.stand_m, speed, dt)
        p = self.plan(rgb_bgr, command, target_point, with_seg=with_seg, speed=speed, prev_bgr=prev,
                      stand_m=self.stand_m, route=route, goal_d=goal_d)
        apply_safety(p, speed, dt, command, self.stand_m, self.hold, self.red_hold, self.yield_hold, self.speed_decode)
        action = self.follower(p["path"], p["target_speed"], speed, dt)
        return action, p
