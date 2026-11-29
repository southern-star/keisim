"""Estimate the two sides of a vehicle silhouette on the calibrated driving-camera rays."""
import torch
from torch import nn
from torch.nn import functional as F

from keisim.config import SEM
from .depth_refinement import aligned_features


def camera_inputs(features):
    stem = features["stem"].flatten(0, 1).float()
    logits = features["source_logits"].flatten(0, 1).float()
    car = aligned_features(logits.softmax(1)[:, SEM["vehicle"]:SEM["vehicle"] + 1], *stem.shape[-2:])
    depth = features["estimated_depth"].reshape(-1, 1, *stem.shape[-2:])
    return torch.cat((stem, car, depth), 1)


class VehicleBoundaryDepth(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(64, 12, 1)
        self.head = nn.Sequential(nn.Conv2d(17, 24, 3, padding=1), nn.SiLU(),
                                  nn.Conv2d(24, 16, 3, padding=1), nn.SiLU(),
                                  nn.Conv2d(16, 3, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, x):
        p, metres = x[:, 64:65], x[:, 65:66]
        valid = (metres > 0).float()
        log_z = torch.where(metres > 0, metres, 200.).clamp(.25, 400.).log()
        # Estimate each layer from neighbours assigned to that side. A ray in the sky
        # supplies neither a zero-distance foreground nor a measured background sample.
        weight = torch.cat((p.square(), (1-p).square()), 1) * valid
        sums = F.avg_pool2d(torch.cat((weight * log_z, weight), 1), 7, 1, 3, count_include_pad=False)
        total, mass = sums.chunk(2, dim=1)
        seeds = torch.where(mass > .025, total / mass.clamp_min(1e-6), log_z)
        cues = torch.cat((self.stem(x[:, :64]), p, valid, log_z / 4, seeds - log_z), 1)
        offset = self.head(cues)
        car_logit = torch.logit(p.clamp(.02, .98)) + offset[:, :1]
        layers = (seeds + 1.25 * offset[:, 1:].tanh()).clamp(-1.3862944, 5.991465)
        return car_logit, layers

    def metres(self, features, confidence):
        x = camera_inputs(features)
        logit, layers = self(x)
        p = logit.sigmoid()
        foreground = p >= .5
        inside = foreground.float()
        band = F.max_pool2d(inside, 3, 1, 1) > -F.max_pool2d(-inside, 3, 1, 1)
        # Retain the original rays away from a silhouette and at ambiguous assignments.
        supported = F.max_pool2d(x[:, 64:65], 5, 1, 2) > .12
        update = band & supported & (torch.maximum(p, 1-p) >= confidence)
        original = x[:, 65:66]
        chosen = torch.where(foreground, layers[:, :1], layers[:, 1:2]).exp()
        corrected = torch.where(update & ((original > 0) | foreground), chosen, original)
        return corrected.reshape_as(features["estimated_depth"])


class VehicleEdgeDrive:
    """Apply the selected depth estimate to the existing release at observation time."""
    def __init__(self, display, model, confidence):
        self.display, self.model, self.confidence = display, model, confidence

    def observe(self, features, episode, t, delta):
        depth = self.model.metres(features, self.confidence)
        self.display.observe(dict(features, estimated_depth=depth), episode, t, delta)

    def render(self, view, slot=0):
        return self.display.render(view, slot)
