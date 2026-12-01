"""Signal-size / camera-resolution study, part 2: how well can KeiPilot's trunk read the light ahead?

A probe with KeiPilot's image path (ResNet-18 from the local ImageNet weights, stride-16 and stride-32 tokens with a
per-camera position embedding, a 3-layer transformer decoder) and one query for the light: 0 red, 1 yellow, 2 green,
3 red + right arrow. Trained on the frames of tools/signal_study_gen.py, tested on other towns; accuracy per
camera-to-head distance. Inputs (--inputs, one or more, each one camera of the probe):
  n320s  narrow 320x160, KeiSim's large heads (today)
  n320r  narrow 320x160, real-size heads
  tele   the upper-centre 320x160 of the narrow 640x320 (real-size heads): a 25 deg camera, 12.8 px/deg
  n640r  the whole narrow 640x320 (real-size heads)

  python tools/signal_study_probe.py --data DIR --inputs n320r tele --out result.json
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from keipilot.model import IMAGENET_MEAN, IMAGENET_STD, _resnet18_from_local_r34

CLASSES = ("red", "yellow", "green", "red+arrow")
WEATHERS = ("noon", "cloudy", "sunset", "fog")
BINS = (10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110)


def load(data, split, inputs):
    imgs = {k: [] for k in inputs}
    lab = {k: [] for k in ("cls", "dist", "weather", "arrow_head", "u320", "v320")}
    for p in sorted(glob.glob(f"{data}/{split}_*.npz")):
        if p.endswith(".tmp.npz"):
            continue
        d = np.load(p)
        for k in inputs:
            if k == "tele":
                x = d["n640r"][:, 0:160, 160:480]
            else:
                x = d[k]
            imgs[k].append(np.ascontiguousarray(x[..., ::-1]))      # BGR -> RGB
        for k in lab:
            lab[k].append(d[k])
    imgs = {k: torch.from_numpy(np.concatenate(v)) for k, v in imgs.items()}
    lab = {k: np.concatenate(v) for k, v in lab.items()}
    return imgs, lab


class Probe(nn.Module):
    def __init__(self, shapes, d=256, n_layers=3):
        super().__init__()
        r, self.init_info = _resnet18_from_local_r34()
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool)
        self.layers = nn.Sequential(r.layer1, r.layer2)
        self.layer3, self.layer4 = r.layer3, r.layer4
        self.proj3, self.proj4 = nn.Conv2d(256, d, 1), nn.Conv2d(512, d, 1)
        self.pos3 = nn.ParameterList([nn.Parameter(torch.randn(d, h // 16, w // 16) * 0.02) for h, w in shapes])
        self.pos4 = nn.ParameterList([nn.Parameter(torch.randn(d, h // 32, w // 32) * 0.02) for h, w in shapes])
        self.query = nn.Parameter(torch.randn(1, d) * 0.02)
        layer = nn.TransformerDecoderLayer(d, 8, 4 * d, dropout=0.1, batch_first=True, norm_first=True,
                                           activation="gelu")
        self.decoder = nn.TransformerDecoder(layer, n_layers)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, len(CLASSES)))
        self.register_buffer("mean", IMAGENET_MEAN)
        self.register_buffer("std", IMAGENET_STD)

    def forward(self, imgs):
        toks = []
        for k, img in enumerate(imgs):
            x = (img.float() / 255.0 - self.mean) / self.std
            c3 = self.layer3(self.layers(self.stem(x)))
            c4 = self.layer4(c3)
            t3 = self.proj3(c3) + self.pos3[k]
            t4 = self.proj4(c4) + self.pos4[k]
            toks += [t3.flatten(2).transpose(1, 2), t4.flatten(2).transpose(1, 2)]
        mem = torch.cat(toks, 1)
        q = self.query[None].expand(mem.shape[0], -1, -1)
        return self.head(self.decoder(q, mem)[:, 0])


def augment(x, g):
    """x: (B,H,W,3) uint8 on the GPU -> (B,3,H,W) float in 0..255: exposure, colour cast, sensor noise."""
    x = x.permute(0, 3, 1, 2).float()
    B = x.shape[0]
    gain = torch.empty(B, 1, 1, 1, device=x.device).uniform_(0.8, 1.2, generator=g)
    cast = torch.empty(B, 3, 1, 1, device=x.device).uniform_(0.95, 1.05, generator=g)
    noise = torch.randn(x.shape, device=x.device, generator=g) * 3.0
    return (x * gain * cast + noise).clamp(0, 255)


def report(pred, lab):
    ok = pred == lab["cls"]
    res = {"acc": float(ok.mean()), "n": int(len(ok))}
    clear = lab["weather"] != WEATHERS.index("fog")
    res["acc_clear"] = float(ok[clear].mean())
    res["acc_fog"] = float(ok[~clear].mean())
    per = []
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        m = clear & (lab["dist"] >= lo) & (lab["dist"] < hi)
        if m.sum() == 0:
            continue
        row = {"bin": f"{lo}-{hi}", "n": int(m.sum()), "acc": float(ok[m].mean())}
        for c, name in enumerate(CLASSES):
            mc = m & (lab["cls"] == c)
            if mc.sum():
                row[name] = float(ok[mc].mean())
        per.append(row)
    res["by_dist_clear"] = per
    conf = np.zeros((4, 4), int)
    np.add.at(conf, (lab["cls"][clear], pred[clear]), 1)
    res["confusion_clear"] = conf.tolist()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    dev = "cuda"
    t0 = time.time()
    tr, ltr = load(args.data, "train", args.inputs)
    te, lte = load(args.data, "test", args.inputs)
    shapes = [tuple(tr[k].shape[1:3]) for k in args.inputs]
    print(f"loaded {len(ltr['cls'])} train / {len(lte['cls'])} test, shapes {shapes}, {time.time() - t0:.0f} s",
          flush=True)
    model = Probe(shapes).to(dev).to(memory_format=torch.channels_last)
    print("init:", model.init_info, flush=True)
    trunk = [p for n, p in model.named_parameters() if n.startswith(("stem", "layers", "layer3", "layer4"))]
    rest = [p for n, p in model.named_parameters() if not n.startswith(("stem", "layers", "layer3", "layer4"))]
    opt = torch.optim.AdamW([{"params": trunk, "lr": args.lr / 3}, {"params": rest, "lr": args.lr}],
                            weight_decay=0.01)
    N = len(ltr["cls"])
    steps = args.epochs * (N // args.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[args.lr / 3, args.lr], total_steps=steps,
                                                pct_start=0.1)
    y_tr = torch.from_numpy(ltr["cls"]).long()
    g = torch.Generator(device=dev)
    g.manual_seed(args.seed)
    scaler = torch.amp.GradScaler()
    hist = []
    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(N)
        tot, n_ok, n_all = 0.0, 0, 0
        for i in range(N // args.bs):
            idx = perm[i * args.bs:(i + 1) * args.bs]
            xs = [augment(tr[k][idx].to(dev, non_blocking=True), g).contiguous(memory_format=torch.channels_last)
                  for k in args.inputs]
            y = y_tr[idx].to(dev)
            with torch.autocast("cuda", dtype=torch.float16):
                logit = model(xs)
                loss = F.cross_entropy(logit.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item() * len(idx)
            n_ok += int((logit.argmax(1) == y).sum())
            n_all += len(idx)
        pred = predict(model, te, args.inputs, dev)
        acc = float((pred == lte["cls"]).mean())
        hist.append({"epoch": ep, "train_loss": tot / n_all, "train_acc": n_ok / n_all, "test_acc": acc})
        print(f"ep {ep} loss {tot / n_all:.3f} train {n_ok / n_all:.3f} test {acc:.3f} ({time.time() - t0:.0f} s)",
              flush=True)
    res = {"inputs": args.inputs, "seed": args.seed, "epochs": args.epochs, "history": hist,
           "test": report(pred, lte)}
    np.save(args.out.replace(".json", "_pred.npy"), pred)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res["test"]["by_dist_clear"], indent=None))


@torch.no_grad()
def predict(model, te, inputs, dev, bs=128):
    model.eval()
    out = []
    n = len(te[inputs[0]])
    for i in range(0, n, bs):
        xs = [te[k][i:i + bs].to(dev).permute(0, 3, 1, 2).float().contiguous(memory_format=torch.channels_last)
              for k in inputs]
        with torch.autocast("cuda", dtype=torch.float16):
            out.append(model(xs).argmax(1).cpu())
    return torch.cat(out).numpy()


if __name__ == "__main__":
    main()
