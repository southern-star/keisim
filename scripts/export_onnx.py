#!/usr/bin/env python3
"""Export a KeiPilot checkpoint to ONNX for in-browser inference (web/, onnxruntime-web).

  uv run --with onnx --with onnxruntime scripts/export_onnx.py runs/keipilot_v5/last.pt web/models/keipilot.onnx [--fp32]

Weights are stored as float16 and cast back to float32 inside the graph (onnxruntime folds the casts when the
session loads), so the file is half the size (30 MB) while every backend still computes in float32. These are the
same values as the released float16 checkpoint. --fp32 keeps float32 weights.

The small condition features are computed by the caller (web/src/pilot.js does it in JavaScript), so the graph
only holds plain tensor ops:
  img   (1,3,160,320) float32  RGB 0..255
  imgs  (1,K,3,160,320) float32  instead of img for camera rigs (keisim CAMERA_RIGS, the checkpoint's "rig"): one image
                        per camera, in the rig's order (wide_narrow: the cylindrical 180 deg wide camera, then the narrow)
  cond  (1,7)  float32  KeiPilot.encode_cond(cmd, target_point)
  speed (1,3)  float32  KeiPilot.encode_speed(v)        (speed-input models)
  stand (1,3)  float32  KeiPilot.encode_mem(stand_m)    (memory-input models only: metres driven since the car last
                        stood, keipilot.data.stand_update, counted by the caller every control step)
  route (1,24) float32  KeiPilot.encode_route(pts, goal_d)  (route-input models only, navigation P3: the route ahead,
                        ROUTE_PTS points in the car's frame, and the distance along it to the destination the car stops
                        at, inf for none; keisim KeiEnv.route_input, web/src/nav.js routeInput)
outputs: path (1,10,2) ego-frame waypoints [m], speed_probs (1,12) over 0..11 m/s, tl_probs (1,4) red/yellow/green/none
(round 15's models: (1,5), + red with a right arrow), seg (K,40,80) int64 class ids (quarter resolution, one per
camera), and for models with the yield head
(train.py --aux_weight) yield_tta (1,) [s], the input of keipilot.agent.YieldHold.
Models with the depth head (train_depth.py; ReconView, docs/recon_view.md) add a last output, depth (K,80,160) float32:
metres from each camera's centre along the lines of sight of its half-resolution pixels, 0 where there is no surface.
The other outputs are computed as without it; a checkpoint without the head gives the file it gave before.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from keipilot.agent import load_model  # noqa: E402
from keipilot.model import N_PATH  # noqa: E402
from keisim.config import ROUTE_PTS  # noqa: E402


class Exported(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, img, cond, speed, *extra):
        m = self.m
        extra = list(extra)                         # the optional inputs, in this order: stand, route
        stand = extra.pop(0) if m.mem_input else None
        route = extra.pop(0) if getattr(m, "route_input", False) else None
        K = m.n_cams
        if K > 1:                                   # (1,K,3,H,W): every camera through the same trunk
            img = img.flatten(0, 1)
        x = (img / 255.0 - m.mean) / m.std
        depth = getattr(m, "aux_depth", False)
        if depth:                                   # the stem's layers one by one, to keep its 1/2 features
            half = m.stem[2](m.stem[1](m.stem[0](x)))
            x = m.stem[3](half)
        else:
            x = m.stem(x)
        c1 = m.layer1(x)
        c2 = m.layer2(c1)
        c3 = m.layer3(c2)
        c4 = m.layer4(c3)
        p = m.lat[3](c4)
        p = m.lat[2](c3) + F.interpolate(p, size=c3.shape[-2:], mode="bilinear", align_corners=False)
        p = m.lat[1](c2) + F.interpolate(p, size=c2.shape[-2:], mode="bilinear", align_corners=False)
        p = m.lat[0](c1) + F.interpolate(p, size=c1.shape[-2:], mode="bilinear", align_corners=False)
        seg = m.seg_head(p).argmax(1)
        if K > 1:                                   # each camera's tokens with its own positions (KeiPilot.forward)
            t3 = (m.proj3(c3).unflatten(0, (1, K)) + m.pos3).flatten(3).transpose(2, 3).flatten(1, 2)
            t4 = (m.proj4(c4).unflatten(0, (1, K)) + m.pos4).flatten(3).transpose(2, 3).flatten(1, 2)
        else:
            t3 = (m.proj3(c3) + m.pos3).flatten(2).transpose(1, 2)
            t4 = (m.proj4(c4) + m.pos4).flatten(2).transpose(1, 2)
        mem = torch.cat([t3, t4], 1)
        c = m.cond(cond)
        if m.speed_input:
            c = c + m.speed_enc(speed)
        if m.mem_input:
            c = c + m.mem_enc(stand)
        if route is not None:
            c = c + m.route_enc(route)
        q = m.queries[None] + c[:, None]
        h = m.decoder(q, mem)
        path = m.path_prior[None] + m.path_head(h[:, :N_PATH]) * 2.0
        out = (path, m.speed_head(h[:, N_PATH]).softmax(-1), m.tl_head(h[:, N_PATH + 1]).softmax(-1), seg)
        if m.aux_yield:
            out += (m.aux_tta_head(h[:, N_PATH]).squeeze(-1),)
        if depth:
            out += (m.depth_metres(m._depth(p, half)),)
        return out


def fp16_weights(path, min_size=256):
    """Store the float32 initializers with at least min_size elements as float16, each followed by a Cast."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    m = onnx.load(path)
    g = m.graph
    casts = []
    for init in list(g.initializer):
        if init.data_type != TensorProto.FLOAT or int(np.prod(init.dims)) < min_size:
            continue
        half = numpy_helper.from_array(numpy_helper.to_array(init).astype(np.float16), init.name + "_fp16")
        g.initializer.remove(init)
        g.initializer.append(half)
        casts.append(helper.make_node("Cast", [half.name], [init.name], to=TensorProto.FLOAT, name=init.name + "_cast"))
    for node in reversed(casts):
        g.node.insert(0, node)
    onnx.checker.check_model(m)
    onnx.save(m, path)
    return len(casts)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    src, dst = args[0], args[1]
    torch.backends.mha.set_fastpath_enabled(False)          # export the plain attention ops
    model = load_model(src, "cpu").float().eval()
    assert not model.history, "history models are not exported (the browser demo feeds single frames)"
    route_input = getattr(model, "route_input", False)
    net = Exported(model).eval()
    rng = np.random.default_rng(0)
    K = model.n_cams
    shape = (1, 3, 160, 320) if K == 1 else (1, K, 3, 160, 320)
    img = torch.from_numpy(rng.integers(0, 256, shape).astype(np.float32))
    cmd, tp, v = torch.tensor([1]), torch.tensor([[18.0, -3.0]]), torch.tensor([5.0])
    inputs = {"img" if K == 1 else "imgs": img, "cond": model.encode_cond(cmd, tp), "speed": model.encode_speed(v)}
    if model.mem_input:
        inputs["stand"] = model.encode_mem(torch.tensor([3.0]))
    route = {}
    if route_input:                                 # a gentle left bend, the destination 37 m along it
        ds = torch.arange(1, ROUTE_PTS + 1, dtype=torch.float32) * 5.0
        route = {"route": torch.stack([ds, 0.004 * ds ** 2], -1)[None], "goal_d": torch.tensor([37.0])}
        inputs["route"] = model.encode_route(route["route"], route["goal_d"])
    names =["path", "speed_probs", "tl_probs", "seg"] + (["yield_tta"] if model.aux_yield else [])
    names += ["depth"] if getattr(model, "aux_depth", False) else []
    if K > 1:
        print(f"camera rig {getattr(model, 'rig', '?')}: {K} images")
    os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    torch.onnx.export(net, tuple(inputs.values()), dst, opset_version=17, dynamo=False,
                      input_names=list(inputs), output_names=names)
    if "--fp32" not in sys.argv:
        print(f"float16 storage for {fp16_weights(dst)} weight tensors")
    # parity check against PyTorch (float32 weights)
    import onnxruntime as ort
    with torch.no_grad():
        ref = [t.numpy() for t in net(*inputs.values())]
        # ... and the wrapper against the model's own forward (an input left out of Exported would show here)
        own = model(img, cmd, tp, with_seg=False, speed=v, stand_m=torch.tensor([3.0]) if model.mem_input else None,
                    **route)
    print(f"Exported vs KeiPilot.forward: path {np.abs(own['path'].numpy() - ref[0]).max():.2e}, speed_probs "
          f"{np.abs(own['speed_logits'].softmax(-1).numpy() - ref[1]).max():.2e}"
          + (f", yield_tta {np.abs(own['yield_tta'].numpy() - ref[4]).max():.2e}" if model.aux_yield else ""))
    out = ort.InferenceSession(dst).run(None, {k: t.numpy() for k, t in inputs.items()})
    for name, a, b in zip(names, ref, out):
        err = float(np.abs(a.astype(np.float64) - b.astype(np.float64)).max()) if name != "seg" else float((a != b).mean())
        print(f"{name:12s} shape {tuple(b.shape)}  max |torch - onnx| {err:.2e}" + ("  (fraction of differing pixels)" if name == "seg" else ""))
    print(f"{dst}: {os.path.getsize(dst) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
