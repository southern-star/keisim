"""What KeiPilot reads in the training town as KeiSim Next draws it (collect.py --renderer next), next to the expert's
answers. Round 29's first ruler (docs/roadmap.md 2w), on a set no model is trained on (data/ho_training_town).

    KEI_DEVICE=mps uv run python tools/next_read_report.py --data data/ho_training_town --dir runs/twopc/next_r29 \\
        --ckpt runs/keipilot_mc22p/last.pt runs/keipilot_mc30p/last.pt

One JSON per model (skipped when it is there for the same weights and set), then the table of all of them.
Lights count where a lamp of that colour is in the label picture (train.py --tl_visible), by the distance to the stop
line. go: the car stands (< 0.5 m/s), the expert wants > 2 m/s, the model < 1. stop: the car does > 1 m/s, the expert
wants < 0.5, the model > 1. IoU: the model's picture of the classes against the true one.
"""
import argparse
import hashlib
import json
import os
import platform
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (ROOT, os.path.join(ROOT, "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ruler_report import TL, describe, model_name, sha256  # noqa: E402

BINS = ((0, 15), (15, 30), (30, 50))        # m to the stop line
RED, GREEN, NONE = TL.index("red"), TL.index("green"), TL.index("none")


def lights(label, read):
    t = np.zeros((len(TL), len(TL)), int)
    np.add.at(t, (np.asarray(label, int), np.asarray(read, int)), 1)
    return t.tolist()


def summary(r):
    """r: per frame v, tl (the model's), lab_v, lab_tl (the expert's), ego (m/s), path (m), dist (m), mood."""
    def part(m):
        go, stop = m & (r["ego"] < .5) & (r["lab_v"] > 2), m & (r["ego"] > 1) & (r["lab_v"] < .5)
        return {"frames": int(m.sum()), "speed": float(np.abs(r["v"] - r["lab_v"])[m].mean()), "path": float(r["path"][m].mean()),
                "lights": lights(r["lab_tl"][m], r["tl"][m]), "go": [int((r["v"][go] < 1).sum()), int(go.sum())],
                "stop": [int((r["v"][stop] > 1).sum()), int(stop.sum())]}
    near = {f"{p}-{q}": lights(*(r[k][(r["dist"] >= p) & (r["dist"] < q)] for k in ("lab_tl", "tl"))) for p, q in BINS}
    return {"all": part(np.ones(len(r["v"]), bool)), "near": near, "moods": {str(k): part(r["mood"] == k) for k in np.unique(r["mood"])}}


def rate(table, label, read):
    """(frames of that label read so, frames of that label)"""
    return table[label][read], sum(table[label])


def pct(hit, of):
    return f"{hit}/{of}" + (f" ({100 * hit / of:.1f} %)" if of else "")


def read_model(ckpt, data, device, workers):
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader

    from keipilot.data import DrivingDataset, load_shards
    from keipilot.model import KeiPilot, channels_last
    from keisim.config import N_SEM, SEM_NAMES
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)
    model = KeiPilot(pretrained=False, **sd["model_cfg"])
    model.load_state_dict(sd["model"])
    model = model.to(device).eval()
    d, _ = load_shards([data], with_prev=False, mmap=True)
    out, conf = {k: [] for k in ("v", "tl", "path", "lab_v", "lab_tl", "ego")}, np.zeros((N_SEM, N_SEM), np.int64)
    loader = DataLoader(DrivingDataset(d, np.arange(len(d["cmd"])), train=False, tl_visible=True), batch_size=100, num_workers=workers)
    with torch.no_grad():
        for b in loader:
            c = {k: x.to(device) for k, x in b.items()}
            o = model(channels_last(c["img"]), c["cmd"], c["tp"], speed=c["v"], img_prev=c["img_prev"], has_prev=c["has_prev"],
                      stand_m=c["stand_m"], stand_known=c["stand_known"])
            for k, x in (("v", model.decode_speed(o["speed_logits"])[0]), ("tl", o["tl_logits"].argmax(-1)),
                         ("path", torch.linalg.norm(o["path"] - c["path"], dim=-1).mean(-1)), ("lab_v", b["speed"]),
                         ("lab_tl", b["tl"]), ("ego", b["v"])):
                out[k].append(x.cpu().numpy())
            seg = F.interpolate(o["seg"].float(), size=b["seg"].shape[-2:], mode="bilinear", align_corners=False).argmax(1).cpu()
            conf += torch.bincount((b["seg"].flatten(0, 1) * N_SEM + seg).flatten(), minlength=N_SEM ** 2).view(N_SEM, N_SEM).numpy()
    r = {k: np.concatenate(x) for k, x in out.items()}
    hit, true = np.diag(conf), conf.sum(1)
    iou = hit / np.maximum(conf.sum(0) + true - hit, 1)
    return {**summary({**r, "dist": np.asarray(d["lt_d"]), "mood": np.asarray(d["weather"])}),
            "iou": {n: float(x) for n, x, t in zip(SEM_NAMES, iou, true) if t}, "miou": float(iou[true > 0].mean())}


def show(name, r):
    def line(what, p):
        read = "  ".join(f"{TL[c]} {pct(*rate(p['lights'], c, c))}" for c in (RED, GREEN, NONE))
        print(f"  {what:14s} {p['frames']:6d} frames  speed {p['speed']:.2f} m/s  path {p['path']:.2f} m  read right: {read}  "
              f"missed: go {pct(*p['go'])}  stop {pct(*p['stop'])}")
    print(name)
    line("all", r["all"])
    from keisim.render.next import mood_name
    for k, p in r["moods"].items():
        line(mood_name(int(k) - 10) if int(k) >= 10 else f"weather {k}", p)
    for c in (RED, GREEN):
        print(f"  {TL[c]} read right by distance: " + "  ".join(f"{b} m {pct(*rate(t, c, c))}" for b, t in r["near"].items()))
    none = r["all"]["lights"][NONE]
    print(f"  red read green: {pct(*rate(r['all']['lights'], RED, GREEN))}; none read as a light: {pct(sum(none) - none[NONE], sum(none))}")
    print("  IoU " + " ".join(f"{n} {x:.2f}" for n, x in r["iou"].items()) + f" | mean {r['miou']:.3f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", nargs="+", required=True)
    ap.add_argument("--data", required=True, help="one finished set (its .done)")
    ap.add_argument("--dir", required=True, help="where the JSON files go")
    ap.add_argument("--device", default=os.environ.get("KEI_DEVICE", "cuda"))
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    os.makedirs(a.dir, exist_ok=True)
    set_id = hashlib.sha256(json.dumps(describe(a.data), sort_keys=True).encode()).hexdigest()
    for ck in a.ckpt:
        out, head = os.path.join(a.dir, model_name(ck) + ".json"), {
            "model": model_name(ck), "weights": sha256(ck), "sets": set_id, "machine": f"{platform.node()} {a.device}"}
        r = json.load(open(out)) if os.path.exists(out) else {}
        if any(r.get(k) != head[k] for k in ("weights", "sets")):
            r = {**head, **read_model(ck, a.data, a.device, a.workers)}
            with open(out + ".tmp", "w") as f:
                json.dump(r, f)
            os.replace(out + ".tmp", out)
        show(head["model"], r)


if __name__ == "__main__":
    main()
