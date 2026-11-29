"""Check a proposed vehicle-edge range against the other lens on the same calibrated ray."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from keisim.config import CAMERA_RIGS
from keisim.render import rays


class CrossCameraBoundaryDepth(nn.Module):
    def __init__(self, model, mode):
        super().__init__()
        if mode not in ("confirmed", "tele"):
            raise ValueError("Unknown cross-camera depth choice")
        self.model, self.mode = model, mode
        cameras = CAMERA_RIGS["wide_narrow"]
        if not np.array_equal(rays.level_frame(cameras[0], 0, 0, 0)[0], rays.level_frame(cameras[1], 0, 0, 0)[0]):
            raise ValueError("The cross-camera range check assumes coincident optical centres")
        grids = []
        for camera, peer in ((cameras[0], cameras[1]), (cameras[1], cameras[0])):
            directions = rays.camera_rays(camera, 2)
            points = rays.unproject(np.ones(directions.shape[:2]), directions, *rays.level_frame(camera, 0, 0, 0))
            uv, _, visible = rays.project(peer, points.reshape(-1, 3), *rays.level_frame(peer, 0, 0, 0))
            grid = (2 * uv + 2) / np.array((peer.width, peer.height)) - 1
            grid[~visible] = 2
            grids.append(grid.reshape(*directions.shape[:2], 2))
        self.register_buffer("grid", torch.from_numpy(np.stack(grids)).float(), persistent=False)

    def metres(self, features, confidence):
        original = features["estimated_depth"]
        proposed = self.model.metres(features, confidence)
        if original.shape != (1, 2, *self.grid.shape[1:3]):
            raise ValueError("Expected one observation from the calibrated two-camera rig")
        peer = F.grid_sample(original[0].flip(0)[:, None], self.grid, mode="nearest",
                             align_corners=False)[:, 0][None]
        # A nearest ray avoids mixing foreground and background at a discontinuity.
        ratio = (proposed.clamp_min(.25).log() - peer.clamp_min(.25).log()).abs()
        old = (torch.where(original > 0, original, 400.).log() - peer.clamp_min(.25).log()).abs()
        supported = (original != proposed) & (peer > 0) & (ratio < .20) & (ratio < .75 * old)
        if self.mode == "tele":
            # Only the wide lens borrows the finer angular sample. Keep the telephoto rays intact.
            wide = torch.where(supported[:, :1], peer[:, :1], original[:, :1])
            return torch.cat((wide, original[:, 1:]), 1)
        return torch.where(supported, proposed, original)
