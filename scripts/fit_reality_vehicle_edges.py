#!/usr/bin/env python3
"""Train separate car and background depth predictions and select them on two development towns."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from diagnose_reality_vehicle_edges import BASE, CFG, CONFIG, ORIGINAL, OUT, ROOT, live_features, replay, source_labels
from collect_reality_resolution import TRACKS, open_fields
from keireality.dataset import file_hash, write_json, writer_lock
from keireality.vehicle_edges import VehicleBoundaryDepth, camera_inputs
from keisim.config import SEM
from keisim.render import rays
from reality_closed_loop import Runtime
from train_reality import save_checkpoint


FIT = OUT / "fit"
MODEL = ROOT / "keireality/vehicle_edges.py"
CONFIDENCES = {"broad": .55, "confident": .80}
SEED, PATCH, STEPS = 46021, 32, 900


@torch.inference_mode()
def patches(runtime):
    rng = np.random.default_rng(SEED)
    images, teachers = [], []
    for town in CFG["fit_towns"]:
        raw = open_fields(ORIGINAL / "capture" / f"town{town}")
        labels = source_labels(town, raw)
        runtime.agent.reset()
        for t in range(0, len(labels), 2):
            inputs = camera_inputs(live_features(runtime, raw, t)).half().cpu()
            seg = labels[t, :, ::2, ::2] == SEM["vehicle"]
            depth = rays.decode_depth(raw["source_depth"][t, :, ::2, ::2]).astype(np.float32)
            for cam, mask in enumerate(seg):
                edge = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3,3), np.uint8))
                ys, xs = np.nonzero(edge)
                centres = [(rng.integers(mask.shape[0]), rng.integers(mask.shape[1]))]
                if len(ys):
                    centres.extend((ys[i], xs[i]) for i in rng.integers(len(ys), size=4))
                for y, x in centres:
                    y = int(np.clip(y - PATCH//2, 0, mask.shape[0]-PATCH))
                    x = int(np.clip(x - PATCH//2, 0, mask.shape[1]-PATCH))
                    region = np.s_[y:y+PATCH, x:x+PATCH]
                    images.append(inputs[(cam, slice(None), *region)].clone())
                    teachers.append(torch.from_numpy(np.stack((mask[region], depth[cam][region]))))
    return torch.stack(images), torch.stack(teachers)


def loss_on_rays(model, x, teacher):
    car, gt = teacher.split(1, dim=1)
    logit, layers = model(x)
    band = F.max_pool2d(car, 5, 1, 2) + F.max_pool2d(-car, 5, 1, 2)
    # Discard patch borders where the model has incomplete neighbourhoods.
    keep = torch.zeros_like(car)
    keep[:, :, 4:-4, 4:-4] = 1
    weights = keep * (.2 + 3 * band + .6 * car)
    mask_loss = F.binary_cross_entropy_with_logits(logit, car, reduction="none")
    semantic = (mask_loss * weights).sum() / weights.sum().clamp_min(1)
    class_weight = torch.cat((car, 1-car), 1) * weights * (gt > 0)
    target = gt.clamp_min(.25).log().expand_as(layers)
    errors = F.smooth_l1_loss(layers, target, beta=.06, reduction="none")
    depth_loss = ((errors * class_weight).sum((0,2,3)) / class_weight.sum((0,2,3)).clamp_min(1)).mean()
    return depth_loss + .32 * semantic


def training_contract():
    return dict(diagnosis=file_hash(OUT / "diagnosis/summary.json"), protocol=file_hash(CONFIG),
                model=file_hash(MODEL), program=file_hash(Path(__file__)), seed=SEED, steps=STEPS)


def fit():
    diagnosis = json.loads((OUT / "diagnosis/summary.json").read_text())
    if not diagnosis["beneficial"]:
        raise ValueError("The vehicle-edge oracle did not improve sweeping contours")
    with writer_lock(FIT):
        contract = training_contract()
        checkpoint = FIT / "depth.pt"
        if checkpoint.exists():
            if torch.load(checkpoint, map_location="cpu")["contract"] != contract:
                raise ValueError("Existing depth fit uses a different experiment")
            return
        torch.manual_seed(SEED)
        runtime = Runtime(background_repair=True)
        try:
            x, teacher = patches(runtime)
        finally:
            runtime.env.close()
        del runtime
        model = VehicleBoundaryDepth().cuda()
        opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0002)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=.00006)
        log = []
        for step in range(STEPS):
            ids = torch.randint(len(x), (24,))
            loss = loss_on_rays(model, x[ids].cuda().float(), teacher[ids].cuda())
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite depth loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.)
            opt.step()
            schedule.step()
            if (step + 1) % 100 == 0:
                log.append(float(loss.detach()))
                print("update", step + 1, log[-1], flush=True)
        save_checkpoint(checkpoint, dict(model=model.state_dict(), contract=contract))
        write_json(FIT / "training.json", dict(contract=contract, patches=len(x), fit_towns=CFG["fit_towns"],
                   parameters=sum(p.numel() for p in model.parameters()), loss_every_100_steps=log,
                   sha256=file_hash(checkpoint)))


def load_model():
    checkpoint = FIT / "depth.pt"
    info = json.loads((FIT / "training.json").read_text())
    if info["sha256"] != file_hash(checkpoint) or info["contract"]["model"] != file_hash(MODEL):
        raise ValueError("Boundary model or weights differ from the trained version")
    model = VehicleBoundaryDepth().cuda()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu")["model"])
    return model.eval().requires_grad_(False)


def rank(rows, name):
    improvements, sweep_contrast, guard_margins, endpoint_margins = [], [], [], []
    for row in rows:
        for track in TRACKS:
            base, new = (row["tracks"][track]["methods"][k] for k in (BASE, name))
            ratios = {k: new[k]/base[k] - 1 for k in
                      ("vehicle_contrast", "white_line_contrast", "static_flicker", "vehicle_gradient_mae")}
            guard_margins.extend([ratios["vehicle_contrast"], ratios["white_line_contrast"], -ratios["static_flicker"]])
            if track == "sweep":
                sweep_contrast.append(ratios["vehicle_contrast"])
                improvements.append(-ratios["vehicle_gradient_mae"])
        for angle in (-36, 36):
            result = row["angles"][angle]["methods"]
            for key in ("vehicle_contrast", "white_line_contrast"):
                baseline, candidate = result[BASE][key], result[name][key]
                if baseline is not None:
                    endpoint_margins.append((candidate - baseline) / max(abs(baseline), 1e-5))
    endpoints = min(endpoint_margins, default=0.)
    return [min(guard_margins) >= -.01, endpoints >= -.01,
            float(np.mean(improvements)) > 0 and float(np.mean(sweep_contrast)) > 0,
            min(improvements), float(np.mean(sweep_contrast)), endpoints]


def select():
    model = load_model()
    candidates = {name: (lambda f, c=c: model.metres(f, c)) for name, c in CONFIDENCES.items()}
    runtime = Runtime(background_repair=True)
    dest = OUT / "development"
    rows = []
    try:
        with writer_lock(dest):
            for town in CFG["selection_towns"]:
                row = replay(runtime, town, dest, candidates)
                write_json(dest / f"town{town}.json", row)
                rows.append(row)
                print("development", town, row["tracks"]["sweep"]["methods"], flush=True)
            ranks = {name: rank(rows, name) for name in candidates}
            best = max(ranks, key=ranks.get)
            write_json(FIT / "selection.json", dict(name=best, confidence=CONFIDENCES[best], ranks=ranks,
                       development={r["town"]: file_hash(dest/f"town{r['town']}.json") for r in rows},
                       model=file_hash(MODEL), checkpoint=file_hash(FIT/"depth.pt"), protocol=file_hash(CONFIG)))
            print("selected", best, ranks, flush=True)
    finally:
        runtime.env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=("fit", "select"), required=True)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    if p.parse_args().stage == "fit":
        fit()
    else:
        select()
