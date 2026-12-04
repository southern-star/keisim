#!/usr/bin/env python3
"""Fit the 384 head again on another 256x128 base, with the release's own recipe (fit_reality_resolution.py: towns
0-5, 720 steps, the same loss, sampling and seed), and score the heads on the selection towns 6-7.

  --base M        the camera-pixel memory under the head (inputs of prepare_reality_pixel_memory_384.py)
  --base E        control: the release's base, the vehicle-edge depth on, fitted the same way
  --base release  control: the release's own cached inputs (no edge depth) - should come out as the released head
  --cover         one more input: where the base holds a remembered camera pixel

Nothing is written into the release's folders.

  .venv/bin/python scripts/fit_reality_pixel_memory_384.py --name Mr --base M
  .venv/bin/python scripts/fit_reality_pixel_memory_384.py --score Mr Er Mc
"""
import argparse
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from keireality.dataset import file_hash, write_json
from keireality.resolution import ResolutionHead
from collect_reality_resolution import CFG, TRACKS, open_fields
from eval_reality_pixel_memory import sharpness
from eval_reality_pixel_memory_384 import CAPTURE, VISIBLE, CoverHead, load_head, load_own_head
from fit_reality_resolution import objective                      # the release's loss
from score_reality_resolution import Scores, bytes_rgb, changes, quality_check

FEATURES = ROOT / "runs/reality/pixel_memory/features384"
FIT = ROOT / "runs/reality/pixel_memory/fit384"


def source(base, town):
    if base == "release":
        return np.load(VISIBLE / f"town{town}/inputs.npy", mmap_mode="r")
    return np.load(FEATURES / f"town{town}/inputs_{base}.npy", mmap_mode="r")


def drawn(town):
    return np.load(FEATURES / f"town{town}/cover.npy", mmap_mode="r")


class Pairs:
    """The release's sampling: two towns a step, one pair of consecutive ticks of one track each."""
    def __init__(self, base, cover, seed):
        self.maps = {t: (source(base, t), drawn(t) if cover else None, open_fields(CAPTURE / f"town{t}"),
                         np.load(VISIBLE / f"town{t}/warp.npy", mmap_mode="r")) for t in CFG["fit_towns"]}
        self.rng = np.random.default_rng(seed)

    def batch(self):
        inputs, colors, labels, warps = [], [], [], []
        for town in self.rng.choice(CFG["fit_towns"], 2, replace=False):
            x, cover, raw, warp = self.maps[town]
            t = int(self.rng.integers(1, len(x)))
            slot = int(self.rng.integers(0, len(TRACKS)))
            for k in (t - 1, t):
                frame = x[k, slot].astype(np.float32)
                if cover is not None:
                    frame = np.concatenate((frame, cover[k, slot][..., None].astype(np.float32) / 255), -1)
                inputs.append(frame)
            colors.extend(raw["rgb"][t - 1:t + 1, slot])
            labels.extend(raw["labels"][t - 1:t + 1, slot])
            warps.append(warp[t, slot])

        def upload(items):
            return torch.from_numpy(np.stack(items)).to("cuda")
        return (upload(inputs).permute(0, 3, 1, 2).float(), upload(colors).permute(0, 3, 1, 2).float() / 255,
                upload(labels), upload(warps).long())


def fit(name, base, cover, seed, steps):
    path = FIT / name / "head.pt"
    if path.exists():
        print(name, "is there", flush=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    model = (CoverHead if cover else ResolutionHead)().to("cuda", memory_format=torch.channels_last)
    data = Pairs(base, cover, seed)
    opt = torch.optim.AdamW(model.parameters(), lr=.0015, weight_decay=.0002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.00015)
    scaler = torch.amp.GradScaler("cuda")
    history = []
    for i in range(steps):
        x, gt, seg, warp = data.batch()
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            pred = model(x)
        loss = objective(pred, gt, seg, warp)
        if not torch.isfinite(loss):
            raise ValueError("nonfinite training loss")
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        scaler.step(opt)
        scaler.update()
        schedule.step()
        history.append(float(loss.detach()))
        if (i + 1) % 120 == 0:
            print(name, i + 1, "/", steps, "loss", round(float(np.mean(history[-120:])), 5), flush=True)
    torch.save(dict(model=model.cpu().state_dict(), base="E" if base == "release" else base, inputs=base, cover=cover,
                    strength=1., seed=seed, steps=steps), path)
    write_json(path.with_name("training.json"), dict(
        towns=CFG["fit_towns"], steps=steps, seed=seed, base=base, cover=cover,
        parameters=sum(p.numel() for p in model.parameters()), checkpoint=file_hash(path),
        loss_first60=float(np.mean(history[:60])), loss_last60=float(np.mean(history[-60:])),
        program=file_hash(Path(__file__)), loss=file_hash(ROOT / "scripts/fit_reality_resolution.py")))


KEYS = ("rgb_mae", "vehicle_contrast", "white_line_contrast", "vehicle_gradient_mae", "white_line_gradient_mae",
        "static_flicker", "building_flicker", "vegetation_flicker")


@torch.inference_mode()
def score(names, towns, strengths, out):
    """Every head on the cached inputs of its base, at 384x192, without the background repair after it."""
    heads = {name: load_own_head(FIT / name / "head.pt", "cuda") for name in names}
    released, _ = load_head("cuda")
    inputs_of = {name: torch.load(FIT / name / "head.pt", map_location="cpu")["inputs"] for name in names}
    bases = ["E", "M", *sorted({b for b in inputs_of.values() if b not in ("E", "M")})]
    columns = []                                        # label, inputs, head, strength, reads the coverage
    for b in bases:
        columns += [(b + "^", b, None, 0., False), (b + "+released", b, released, 1., False)]
    for name, (head, _, _, cover) in heads.items():
        columns += [(f"{name}@{s}", inputs_of[name], head, s, cover) for s in strengths]
    labels = [c[0] for c in columns]
    rows = {}
    for town in towns:
        raw = open_fields(CAPTURE / f"town{town}")
        geometry = open_fields(VISIBLE / f"town{town}")
        fields = {b: source(b, town) for b in bases}
        cover = drawn(town)
        n = len(raw["pose"])
        for slot, track in enumerate(TRACKS):
            scores = Scores(labels)
            sharp = np.zeros((len(labels), 2))
            for t in range(n):
                x = {b: torch.from_numpy(f[t, slot].copy()).permute(2, 0, 1)[None].to("cuda").float() for b, f in fields.items()}
                c = torch.from_numpy(cover[t, slot].copy())[None, None].to("cuda").float() / 255
                values = []
                with torch.autocast("cuda", dtype=torch.float16):
                    for _, b, head, s, reads in columns:
                        if head is None:
                            values.append(x[b][:, :3])
                        else:
                            z = torch.cat((x[b], c), 1) if reads else x[b]
                            values.append(head(z.contiguous(memory_format=torch.channels_last), s))
                predicted = bytes_rgb(torch.cat([v.float() for v in values]))
                gt = raw["rgb"][t, slot]
                scores.frame(predicted, gt, raw["labels"][t, slot], geometry["visible"][t, slot], geometry["warp"][t, slot])
                target = gt.astype(np.float32) / 255
                for i, image in enumerate(predicted):
                    sharp[i] += sharpness(image.astype(np.float32) / 255, target)
            result = scores.results()
            for i, label in enumerate(labels):
                result["methods"][label]["sharpness"] = float(sharp[i, 0] / sharp[i, 1])
            rows[f"{town}/{track}"] = result
    mean = {label: {k: float(np.mean([r["methods"][label][k] for r in rows.values()])) for k in (*KEYS, "sharpness")}
            for label in labels}
    chosen = {}
    for name in names:                                  # the release's rule for the strength, against the head's own base
        ranks = {}
        for s in strengths:
            pairs = [dict(methods=dict(current=r["methods"][inputs_of[name] + "^"], new=r["methods"][f"{name}@{s}"]))
                     for r in rows.values()]
            checks = [quality_check(p, "new") for p in pairs]
            deltas = [changes(p, "new") for p in pairs]
            ranks[s] = [sum(all(c.values()) for c in checks), sum(sum(c.values()) for c in checks),
                        min(min(v["vehicle_contrast"], v["white_line_contrast"]) for v in deltas),
                        -float(np.mean([v["static_flicker"] for v in deltas]))]
        chosen[name] = dict(strength=max(strengths, key=lambda s: ranks[s]), ranks={str(s): r for s, r in ranks.items()})
        state = torch.load(FIT / name / "head.pt", map_location="cpu")
        if state["strength"] != chosen[name]["strength"]:
            state["strength"] = chosen[name]["strength"]
            torch.save(state, FIT / name / "head.pt")
        chosen[name]["checkpoint"] = file_hash(FIT / name / "head.pt")
    write_json(FIT / out, dict(towns=towns, strengths=strengths, rows=rows, mean=mean, chosen=chosen,
                               program=file_hash(Path(__file__))))
    print("mean of", ", ".join(rows), "(384x192, no background repair)")
    print(f"  {'':14s} L1      car-c  line-c  car-g   line-g  flicker bld-fl  veg-fl  sharp")
    for label in labels:
        v = mean[label]
        print(f"  {label:14s} {v['rgb_mae']:.4f}  {v['vehicle_contrast']:.3f}  {v['white_line_contrast']:.3f}   {v['vehicle_gradient_mae']:.4f}  "
              f"{v['white_line_gradient_mae']:.4f}  {v['static_flicker']:.4f}  {v['building_flicker']:.4f}  {v['vegetation_flicker']:.4f}  {v['sharpness']:.2f}")
    for name, c in chosen.items():
        print(f"  {name}: strength {c['strength']}  ranks {c['ranks']}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", help="fit: the folder of the new head under runs/reality/pixel_memory/fit384")
    p.add_argument("--base", choices=("E", "M", "release"), default="M")
    p.add_argument("--cover", action="store_true")
    p.add_argument("--seed", type=int, default=CFG["seed"])
    p.add_argument("--steps", type=int, default=CFG["training_steps"])
    p.add_argument("--score", nargs="+", metavar="NAME", help="score these heads on the selection towns instead")
    p.add_argument("--towns", type=int, nargs="+", default=CFG["selection_towns"])
    p.add_argument("--out", default="selection.json")
    a = p.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    if a.score:
        score(a.score, a.towns, CFG["strengths"], a.out)
    else:
        if not a.name:
            raise SystemExit("--name is needed")
        fit(a.name, a.base, a.cover, a.seed, a.steps)
