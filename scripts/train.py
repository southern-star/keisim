#!/usr/bin/env python3
"""Train KeiPilot by imitation of the privileged expert.

  python scripts/train.py --data data/expert --out runs/keipilot_bc
  python scripts/train.py --data data/expert data/dagger1 --init runs/keipilot_bc/best.pt --out runs/keipilot_dagger1
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from keipilot.data import (CF_KEYS, FUTURE_HORIZONS, N_TL_VISIBLE, RED_RULES, SS_KEYS, STEP_S, DrivingDataset,  # noqa: E402
                           future_index, give_stops, load_shards)
from keipilot.model import GIVE_SOON, YIELD_TTA_MAX, KeiPilot, channels_last, compute_loss  # noqa: E402
from keisim.config import N_SEM, SEM, TL_RED  # noqa: E402
from keisim.expert import YELLOW_VERSION  # noqa: E402


def sample_weights(d, dagger_weight=1.0, kv_weight=1.0):
    w = np.ones(len(d["cmd"]), np.float64)
    w[d["on_policy"]] *= dagger_weight          # on-policy (DAgger) states
    w[d["keiview"]] *= kv_weight                # KeiView-rendered frames (domain balance)
    reason = d["reason"]
    w[reason == 3] *= 3.0                       # pedestrian
    w[reason == 4] *= 1.5                       # red light
    w[reason == 6] *= 3.0                       # yield (right turns, priority crossings): ~0.4 % of the frames
    w[reason == 7] *= 2.0                       # 徐行 towards a crossing the ego gives way at (real towns)
    w[reason == 8] *= 2.0                       # 止まれ: stopping at the minor road's stop line (real towns)
    w[reason == 9] *= 3.0                       # giving way to people on a zebra (crosswalks at signals), as reason 3
    w[reason == 10] *= 3.0                      # bicycles (following, passing slowly, 巻き込み確認), as reason 3
    w[reason == 11] *= 2.0                      # parked cars (waiting behind one, passing slowly: keisim/parked.py)
    w[reason == 12] *= 2.0                      # slowing for the destination (navigation P3, collect.py --nav_prob)
    w[d["tl"] == 1] *= 2.0                      # yellow
    start = (d["v"] < 1.0) & (d["speed"] > 1.0)
    w[start] *= 3.0                             # moving off (anti-inertia)
    w[d["cmd"] != 1] *= 1.3                     # turns
    return w


def dir_shares(w, train, src, files, specs):
    """{(directory, share): (factor, its frames)} for --dir_share: with these factors the directories' training frames are
    the given shares of the training frames' weight, the others keep their weights among themselves."""
    home = [os.path.dirname(os.path.abspath(f)) for f in files]
    want = {}
    for spec in specs:
        d, s = spec.rsplit("=", 1)
        want[d, float(s)] = np.array([h == os.path.abspath(d) for h in home])[src]
    total = sum(s for _, s in want)
    if any(s <= 0 for _, s in want) or total >= 1:
        sys.exit("--dir_share: shares above 0, together below 1")
    rest = w[train & ~np.any(list(want.values()), axis=0)].sum() / (1 - total)
    out = {}
    for (d, s), m in want.items():
        own = w[train & m].sum()
        if own <= 0:
            sys.exit(f"--dir_share: no training frame from {d}")
        out[d, s] = s * rest / own, m
    return out


GOAL_NEAR = 30.0        # m: validation's goal_speed_MAE: the speed error on the frames this close to a destination


def route_args(b):
    """The batch's route input for the model (route-input models use it; others ignore it). Data without the route
    recorded has none: the model's "unknown"."""
    return {"route": b.get("route"), "goal_d": b.get("goal_d"), "route_known": b.get("route_known")}


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    agg = {}
    n = 0
    ade = 0.0
    spd_err = 0.0
    spd_err_blind = 0.0
    stop_ok = 0
    tl_ok = 0
    tl_conf = 0                                         # rows: label, columns: prediction
    conf = torch.zeros(N_SEM, N_SEM, dtype=torch.long)
    soon = {}           # the two-part yield head: hit / false -> [frames read as a car within 5 s, frames]
    fut_n = 0
    fut_conf = {}       # future head: (who, frames) -> confusion matrix; who: head / persist, frames: all / moving / <dt>s
    for b in loader:
        b = {k: v.to(device, non_blocking=True) for k, v in b.items()}
        img = channels_last(b["img"])
        fut = model.aux_future and "fut_seg" in b
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(img, b["cmd"], b["tp"], speed=b["v"], img_prev=b["img_prev"], has_prev=b["has_prev"],
                        stand_m=b["stand_m"], stand_known=b["stand_known"], with_future=fut,
                        fut_dt=b.get("fut_dt"), fut_v=b.get("fut_v"), **route_args(b))
            if model.speed_input:
                blind = model(img, b["cmd"], b["tp"], with_seg=False, img_prev=b["img_prev"], has_prev=b["has_prev"],
                              **route_args(b))
        _, logs = compute_loss(model, out, b, w_aux=1.0, w_future=1.0)
        bs = b["img"].shape[0]
        if fut and b["fut_ok"].any():
            # the frames with a future frame: the head's prediction against that frame's segmentation, and the
            # persistence baseline (the segmentation of the frame itself taken as the prediction)
            fut_n += int(b["fut_ok"].sum())
            fs, cur = b["fut_seg"], b["seg"]
            K = fs.shape[1] if fs.dim() == 4 else 1
            fs, cur = (fs.flatten(0, 1), cur.flatten(0, 1)) if fs.dim() == 4 else (fs, cur)
            pred = torch.nn.functional.interpolate(out["future"].float(), size=fs.shape[-2:], mode="bilinear",
                                                   align_corners=False).argmax(1)
            sel = {"all": b["fut_ok"], "moving": b["fut_ok"] & (b["fut_v"] >= 0.2)}
            for dt in torch.unique(b["fut_dt"][b["fut_ok"]]).tolist():
                sel[f"{dt:.1f}s"] = b["fut_ok"] & (b["fut_dt"] == dt)
            for name, m in sel.items():
                m = m.repeat_interleave(K, 0)
                for who, p in (("head", pred), ("persist", cur)):
                    c = torch.bincount((fs[m] * N_SEM + p[m]).flatten().cpu(), minlength=N_SEM * N_SEM)
                    fut_conf[who, name] = fut_conf.get((who, name), 0) + c.view(N_SEM, N_SEM)
        if "yield_tta" in out:
            m = torch.isfinite(b["yield_tta"])
            if m.any():
                agg["tta_mae"] = agg.get("tta_mae", 0.0) + (out["yield_tta"][m] - b["yield_tta"][m].clamp(0, 8)).abs().sum().item()
                agg["tta_n"] = agg.get("tta_n", 0.0) + int(m.sum())
            if "yield_soon" in out:         # frames with a car within 5 s read as one, frames with nobody read as one
                on, lab = out["yield_soon"] > 0, b["yield_tta"]
                for k, q in (("hit", lab < GIVE_SOON), ("false", lab >= YIELD_TTA_MAX)):        # NaN (no label): neither
                    c = soon.setdefault(k, [0, 0])
                    c[0], c[1] = c[0] + int((on & q).sum()), c[1] + int(q.sum())
        for k, v in logs.items():
            agg[k] = agg.get(k, 0.0) + v * bs
        n += bs
        ade += torch.linalg.norm(out["path"] - b["path"], dim=-1).mean(-1).sum().item()
        v, _ = model.decode_speed(out["speed_logits"])
        spd_err += (v - b["speed"]).abs().sum().item()
        if "route_known" in b:      # frames within GOAL_NEAR m of a destination the car stops at (navigation P3)
            near = b["route_known"] & (b["goal_d"] < GOAL_NEAR)
            agg["goal_err"] = agg.get("goal_err", 0.0) + (v - b["speed"])[near].abs().sum().item()
            agg["goal_n"] = agg.get("goal_n", 0.0) + int(near.sum())
        if model.speed_input:
            spd_err_blind += (model.decode_speed(blind["speed_logits"])[0] - b["speed"]).abs().sum().item()
        stop_ok += ((v < 0.05) == (b["speed"] < 0.05)).sum().item()
        tl_ok += (out["tl_logits"].argmax(-1) == b["tl"]).sum().item()
        n_tl = out["tl_logits"].shape[-1]
        tl_conf += torch.bincount((b["tl"].long() * n_tl + out["tl_logits"].argmax(-1)).cpu(),
                                  minlength=n_tl * n_tl).view(n_tl, n_tl)
        seg = torch.nn.functional.interpolate(out["seg"].float(), size=b["seg"].shape[-2:], mode="bilinear",
                                              align_corners=False).argmax(1)
        idx = b["seg"].flatten() * N_SEM + seg.flatten()
        conf += torch.bincount(idx.cpu(), minlength=N_SEM * N_SEM).view(N_SEM, N_SEM)
    tta = (agg.pop("tta_mae") / agg.pop("tta_n")) if agg.get("tta_n") else None
    goal = (agg.pop("goal_err", 0.0), agg.pop("goal_n", 0.0))
    res = {k: v / n for k, v in agg.items()}
    if tta is not None:
        res["yield_tta_MAE"] = tta                      # seconds, frames before right turns that give way
    res.update({f"give_soon_{k}": c[0] / c[1] for k, c in soon.items() if c[1]})
    if goal[1]:
        res["goal_speed_MAE"], res["goal_frames"] = goal[0] / goal[1], int(goal[1])
    inter = conf.diag().float()
    union = conf.sum(0).float() + conf.sum(1).float() - inter
    present = conf.sum(1) > 0
    iou = (inter / union.clamp(min=1))
    res.update({"ADE_m": ade / n, "speed_MAE": spd_err / n, "stop_acc": stop_ok / n, "tl_acc": tl_ok / n,
                "tl_conf": tl_conf.tolist(),
                "seg_mIoU": iou[present].mean().item(), "iou": iou.tolist()})
    if model.speed_input:
        res["speed_MAE_no_speed"] = spd_err_blind / n
    if fut_conf:
        # res["future"] is the head's validation loss; fut_*: IoU of the head, fut_persist_*: of the baseline
        res["fut_frames"] = fut_n
        detail = {}
        for (who, name), c in fut_conf.items():
            inter = c.diag().float()
            iou = inter / (c.sum(0).float() + c.sum(1).float() - inter).clamp(min=1)
            detail.setdefault(name, {})[who] = {
                "mIoU": iou[c.sum(1) > 0].mean().item(), "IoU_vehicle": iou[SEM["vehicle"]].item(),
                "IoU_pedestrian": iou[SEM["pedestrian"]].item(), "pixels": int(c.sum().item())}
        for who, pre in (("head", "fut_"), ("persist", "fut_persist_")):
            for k in ("mIoU", "IoU_vehicle", "IoU_pedestrian"):
                res[pre + k] = detail["all"][who][k]
        res["fut_detail"] = detail
    model.train()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", default=["data/expert"])
    ap.add_argument("--out", default="runs/keipilot_bc")
    ap.add_argument("--init", default=None)
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--bs", type=int, default=96)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--val_frac", type=float, default=0.04)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split_seed", type=int, default=None,
                    help="seed of the training / validation split of the episodes (default: --seed); with it, "
                         "another --seed changes the random stream only, not the frames trained on")
    ap.add_argument("--max_iters", type=int, default=0, help="debug: stop after N iterations per epoch")
    ap.add_argument("--dagger_weight", type=float, default=2.0, help="sampling weight of on-policy frames")
    ap.add_argument("--kv_weight", type=float, default=1.0, help="sampling weight of KeiView-rendered frames")
    ap.add_argument("--samples_per_epoch", type=int, default=0, help="0 = one pass over the training frames")
    ap.add_argument("--speed_input", action="store_true", help="also feed the ego speed to the model")
    ap.add_argument("--speed_drop", type=float, default=0.5,
                    help="probability of hiding the ego speed from a training sample (against the inertia problem)")
    ap.add_argument("--cf_prob", type=float, default=0.0,
                    help="probability of relabelling a frame for a random ego speed (needs recorded light inputs)")
    ap.add_argument("--cf_weight", type=float, default=1.0, help="sampling weight of frames with light inputs")
    ap.add_argument("--route_input", action="store_true",
                    help="also feed the route ahead and the distance to the destination (navigation P3; data from "
                         "collect.py --route_input; frames without it get the 'unknown' embedding)")
    ap.add_argument("--mem_input", action="store_true",
                    help="speed models: also feed the distance since the ego last stood (stand_m; 止まれ lines)")
    ap.add_argument("--history", type=float, default=0.0, help="multi-frame model: also feed the frame this many s earlier")
    ap.add_argument("--history_drop", type=float, default=0.3, help="probability of hiding the previous frame in training")
    ap.add_argument("--history_mode", default="frame", choices=["frame", "diff"], help="feed the earlier frame or the change")
    ap.add_argument("--history_weight", type=float, default=1.0, help="sampling weight of frames with a previous frame")
    ap.add_argument("--aux_weight", type=float, default=0.0,
                    help="weight of the auxiliary yield head (earliest oncoming arrival at right turns); 0: off")
    ap.add_argument("--give_soon", type=float, default=0.0, metavar="W",
                    help="with --aux_weight: split the yield head in two, whether a car arrives within 5 s (the frames "
                         "where one does count W times) and when (keipilot.model.give_soon_loss); 0: one number, L1")
    ap.add_argument("--dir_weight", nargs="*", default=[], metavar="DIR=W",
                    help="extra sampling weight for every frame from a data directory, e.g. data/dir_expert=3")
    ap.add_argument("--dir_share", nargs="*", default=[], metavar="DIR=S",
                    help="weigh the frames of a data directory, after all the other weights, so that they are this share "
                         "of the samples (0-1), e.g. data/training_town=0.2 (round 29)")
    ap.add_argument("--future_weight", type=float, default=0.0,
                    help="weight of the auxiliary future head (the segmentation 0.4-2 s ahead, used in training "
                         "only: docs/future_aux.md); 0: off")
    ap.add_argument("--future_horizons", type=int, nargs="+", default=list(FUTURE_HORIZONS),
                    help="the future head's look-aheads in control steps (10 Hz); even ones, as collect.py records "
                         "every second step")
    ap.add_argument("--device", default="cuda", help="cpu: for a few iterations on tiny data (tests)")
    ap.add_argument("--tl_visible", action="store_true",
                    help="round 15's light labels: only lamps the cameras show, red + right arrow as a 5th class "
                         "(keipilot.data.visible_tl); the model gets 5 light classes")
    ap.add_argument("--give_stop_share", type=float, default=0.0,
                    help="raise the sampling weight of the frames near a give-way stop (keipilot.data.give_stops: the "
                         "expert's target at most 0.5 m/s with a give-way reason while the car moves, and the frames "
                         "of the same episode within --give_stop_window s) until they are this share of the samples; "
                         "never lowered. 0: off")
    ap.add_argument("--give_stop_window", type=float, default=1.5, help="--give_stop_share: s on either side")
    ap.add_argument("--red_rule", default="line", choices=sorted(RED_RULES),
                    help="target speed at red once a hard stop (6 m/s^2) no longer ends at the stop line. line: go on, "
                         "as the expert drives; entry: stop while the car still can before the junction's entry "
                         "(keipilot.data.red_entry_target, round 31)")
    ap.add_argument("--mmap", action="store_true",
                    help="leave the shards' image bytes on disk (np.memmap) instead of reading them all into memory; "
                         "same frames and batches, the page cache holds what fits")
    args = ap.parse_args()
    if args.give_soon > 0 and args.aux_weight <= 0:
        sys.exit("--give_soon needs --aux_weight")
    held = [d for d in args.data if os.path.basename(os.path.normpath(d)).startswith("ho")]
    if held:        # the rulers' sets (tools/ruler_report.py): frames no model has seen
        sys.exit(f"never trained on (held out, ho*): {' '.join(held)}")
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    device = args.device

    data, files = load_shards(args.data, with_prev=bool(args.history), mmap=args.mmap)   # earlier frames: history models
    # the camera rig of the data (collect.py --rig, meta.json); a rig model takes all of its cameras
    rigs = set()
    for d_ in args.data:
        meta = os.path.join(d_, "meta.json")
        rigs.add(json.load(open(meta)).get("rig", "front") if os.path.exists(meta) else "front")
    if len(rigs) != 1:
        sys.exit(f"data of different camera rigs: {sorted(rigs)}")
    rig = rigs.pop()
    print(f"camera rig {rig}: {data['n_cams']} camera(s)", flush=True)
    N = len(data["cmd"])
    rng = np.random.default_rng(args.seed if args.split_seed is None else args.split_seed)
    eps = np.unique(data["episode"])
    rng.shuffle(eps)
    val_eps = eps[: max(1, int(len(eps) * args.val_frac))]
    is_val = np.isin(data["episode"], val_eps)
    tr_idx, va_idx = np.nonzero(~is_val)[0], np.nonzero(is_val & ~data["stale_creep"])[0]
    print(f"{N} frames from {len(files)} shards, {len(eps)} episodes; train {len(tr_idx)} / val {len(va_idx)}", flush=True)

    future = args.future_weight > 0
    if future:      # the future head's labels: the same episode's frames a few steps later (keipilot.data.future_index)
        data["fut_idx"], _ = future_index(data, files, args.future_horizons)
        data["fut_dt"] = np.asarray(args.future_horizons, np.float32) * np.float32(STEP_S)
        fut_ok = (data["fut_idx"] >= 0).any(1)
        print(f"future labels ({args.future_horizons} steps ahead): {int(fut_ok[tr_idx].sum())} / {len(tr_idx)} "
              f"training frames ({fut_ok[tr_idx].mean():.1%}), {int(fut_ok[va_idx].sum())} / {len(va_idx)} validation "
              f"frames; per look-ahead " + " ".join(f"{h}: {(data['fut_idx'][tr_idx, j] >= 0).mean():.1%}"
                                                    for j, h in enumerate(args.future_horizons)), flush=True)
        if not fut_ok[tr_idx].any():
            sys.exit("--future_weight: no training frame has a future frame (odd --future_horizons?)")
    ds_tr = DrivingDataset(data, tr_idx, train=True, cf_prob=args.cf_prob if args.speed_input else 0.0,
                           speed_drop=args.speed_drop if args.speed_input else 0.0, history_drop=args.history_drop,
                           future=future, tl_visible=args.tl_visible, red_rule=args.red_rule)
    if args.speed_input:
        print(f"frames with light-decision inputs (counterfactual speeds): {int(data['cf_ok'][tr_idx].sum())}", flush=True)
    if args.mem_input:
        print(f"frames with stand_m: {int(np.isfinite(data['stand_m'][tr_idx]).sum())} / {len(tr_idx)}", flush=True)
    ds_va = DrivingDataset(data, va_idx, train=False, future=future, tl_visible=args.tl_visible, red_rule=args.red_rule)
    if args.red_rule != "line":
        near = tr_idx[data["cf_ok"][tr_idx] & (data["lt_st"][tr_idx] == TL_RED) & (data["lt_d"][tr_idx] < 12.0)]
        differ = [0, 0]
        for i in near:
            lab, u = {k: data[k][i] for k in CF_KEYS + SS_KEYS}, float(rng.uniform(0.0, ds_tr.cf_vmax))
            for j, v in enumerate((float(data["v"][i]), u)):
                differ[j] += RED_RULES[args.red_rule](v, lab) != RED_RULES["line"](v, lab)
        print(f"red rule {args.red_rule}: of {len(near)} training frames at red within 12 m of the line the target "
              f"speed differs in {differ[0]} at their own speed, in {differ[1]} at a random one", flush=True)
    w = sample_weights(data, args.dagger_weight, args.kv_weight)
    w[data["cf_ok"]] *= args.cf_weight
    for spec in args.dir_weight:
        d_, w_ = spec.rsplit("=", 1)
        in_dir = np.array([os.path.dirname(os.path.abspath(f)) == os.path.abspath(d_) for f in files])[data["src"]]
        w[in_dir] *= float(w_)
        print(f"weight x{w_} for {int(in_dir.sum())} frames from {d_}", flush=True)
    has_prev = np.diff(data["jpg_prev_off"]) > 0
    w[has_prev] *= args.history_weight
    print(f"frames with a previous frame: {int(has_prev.sum())}", flush=True)
    # yellow-light frames whose label follows an older yellow rule and cannot be relabelled
    stale = (data["tl"] == 1) & ~data["cf_ok"] & (data["label_version"] < YELLOW_VERSION)
    w[stale] = 0.0
    print(f"dropped {int(stale.sum())} yellow frames labelled with an older rule", flush=True)
    # frames recorded before label version 6 that may lie between a 止まれ stop and the wait point (load_shards)
    w[data["stale_creep"]] = 0.0
    print(f"dropped {int(data['stale_creep'].sum())} frames after a stop, recorded before the 徐行 rule", flush=True)
    # directories recorded with the wait point further up than the others' --expert_wait_back (load_shards)
    if data["wait_back_relabelled"].any():
        print(f"relabelled {int(data['wait_back_relabelled'].sum())} frames before a crossing that gives way to the "
              f"wait point further back (--expert_wait_back)", flush=True)
    if args.give_stop_share > 0:     # roadmap 2o: the moments a give-way stop is decided, counted before training
        key, near = give_stops(data, files, args.give_stop_window)
        tr = np.zeros(N, bool)
        tr[tr_idx] = True
        ws, wt = w[near & tr].sum(), w[tr].sum()
        share = ws / max(wt, 1e-12)
        print(f"give-way stops: {int((key & tr).sum())} training frames where the expert stops for a give-way reason "
              f"while the car moves, {int((near & tr).sum())} within {args.give_stop_window:g} s of one; their share "
              f"of the samples {share:.2%}", flush=True)
        if ws > 0 and share < args.give_stop_share:
            f = args.give_stop_share * (wt - ws) / (ws * (1.0 - args.give_stop_share))
            w[near] *= f
            print(f"give-way stops: weight x{f:.2f}, share {w[near & tr].sum() / w[tr].sum():.2%}", flush=True)
    if args.dir_share:
        tr = np.zeros(N, bool)
        tr[tr_idx] = True
        for (d_, s_), (f, m) in dir_shares(w, tr, data["src"], files, args.dir_share).items():
            w[m] *= f
            print(f"{d_}: weight x{f:.2f} for {int((m & tr).sum())} training frames, {s_:.0%} of the samples "
                  f"(each drawn {s_ * (args.samples_per_epoch or len(tr_idx)) * args.epochs / (m & tr).sum():.2f} times "
                  f"on average in the whole training)", flush=True)
    w = w[tr_idx]
    if future:
        print(f"expected share of the samples with a future label: {w[fut_ok[tr_idx]].sum() / w.sum():.1%}", flush=True)
    n_epoch = args.samples_per_epoch or len(tr_idx)
    sampler = WeightedRandomSampler(torch.from_numpy(w), num_samples=n_epoch, replacement=True)
    kv = data["keiview"][tr_idx]
    print(f"KeiView frames {int(kv.sum())} / {len(tr_idx)}; expected KeiView share per batch {w[kv].sum() / w.sum():.2f}", flush=True)
    dl_tr = DataLoader(ds_tr, batch_size=args.bs, sampler=sampler, num_workers=args.workers, pin_memory=True,
                       drop_last=True, persistent_workers=True, prefetch_factor=4)
    dl_va = DataLoader(ds_va, batch_size=128, shuffle=False, num_workers=4, pin_memory=True)

    sd = torch.load(args.init, map_location="cpu") if args.init else None
    model_cfg = dict(sd.get("model_cfg", {})) if sd else {}
    if args.speed_input:
        model_cfg["speed_input"] = True
    if args.mem_input:
        model_cfg["mem_input"] = True
    if args.route_input:
        model_cfg["route_input"] = True
    if args.history:
        model_cfg.update(history=True, history_dt=args.history, history_mode=args.history_mode)
    if args.aux_weight > 0:
        model_cfg["aux_yield"] = True
    if args.give_soon > 0:
        model_cfg["aux_soon"] = True
    if future:
        model_cfg["aux_future"] = True
    if data["n_cams"] > 1:
        model_cfg["n_cams"] = data["n_cams"]
    if args.tl_visible:
        model_cfg["n_tl"] = N_TL_VISIBLE
    model = KeiPilot(pretrained=args.init is None, **model_cfg)
    print("backbone init:", model.init_info, "| model_cfg:", model_cfg, flush=True)
    if sd:
        missing = model.load_compatible(sd["model"])
        print("initialised from", args.init, f"(new: {missing})" if missing else "")
    model = model.to(device).to(memory_format=torch.channels_last)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"params: {n_params / 1e6:.2f} M", flush=True)
    backbone = [p for n, p in model.named_parameters() if n.startswith(("stem", "layer"))]
    heads = [p for n, p in model.named_parameters() if not n.startswith(("stem", "layer"))]
    lr = args.lr if args.init is None else args.lr * 0.5
    opt = torch.optim.AdamW([{"params": backbone, "lr": lr * 0.5}, {"params": heads, "lr": lr}], weight_decay=args.wd)
    iters = len(dl_tr) if not args.max_iters else min(len(dl_tr), args.max_iters)
    total = iters * args.epochs
    warm = min(1000, total // 10)
    base = [g["lr"] for g in opt.param_groups]

    def set_lr(it):
        f = it / warm if it < warm else 0.5 * (1 + math.cos(math.pi * (it - warm) / max(1, total - warm)))
        for g, b in zip(opt.param_groups, base):
            g["lr"] = b * max(f, 0.02)

    hist = []
    best = float("inf")
    it = 0
    for ep in range(args.epochs):
        model.train()
        t0 = time.time()
        run = {}
        for i, b in enumerate(dl_tr):
            if args.max_iters and i >= args.max_iters:
                break
            set_lr(it)
            b = {k: v.to(device, non_blocking=True) for k, v in b.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(channels_last(b["img"]), b["cmd"], b["tp"],
                            speed=b["v"], speed_known=b["v_known"] if model.speed_input else None,
                            img_prev=b["img_prev"], has_prev=b["has_prev"], stand_m=b["stand_m"],
                            stand_known=b["stand_known"], with_future=future, fut_dt=b.get("fut_dt"),
                            fut_v=b.get("fut_v"), **route_args(b))
            loss, logs = compute_loss(model, out, b, w_aux=args.aux_weight, w_future=args.future_weight,
                                      give_soon=args.give_soon or 1.0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            it += 1
            for k, v in logs.items():
                run[k] = 0.98 * run.get(k, v) + 0.02 * v
            if i % 200 == 0:
                el = time.time() - t0
                print(f"ep {ep} it {i}/{iters} " + " ".join(f"{k}={v:.3f}" for k, v in run.items()) +
                      f"  {(i + 1) * args.bs / max(el, 1e-6):.0f} img/s", flush=True)
        val = evaluate(model, dl_va, device)
        val["epoch"] = ep
        val["train"] = run
        val["time"] = time.time() - t0
        hist.append(val)
        print(f"== ep {ep} val loss={val['loss']:.3f} ADE={val['ADE_m']:.3f}m speedMAE={val['speed_MAE']:.3f} "
              f"stop_acc={val['stop_acc']:.3f} tl_acc={val['tl_acc']:.3f} mIoU={val['seg_mIoU']:.3f}"
              + (f" speedMAE(no speed)={val['speed_MAE_no_speed']:.3f}" if model.speed_input else "")
              + (f" speedMAE(destination)={val['goal_speed_MAE']:.3f} ({val['goal_frames']} frames)"
                 if "goal_speed_MAE" in val else "")
              + (f" future: mIoU={val['fut_mIoU']:.3f} vehicle={val['fut_IoU_vehicle']:.3f} pedestrian="
                 f"{val['fut_IoU_pedestrian']:.3f} (persistence {val['fut_persist_mIoU']:.3f} "
                 f"{val['fut_persist_IoU_vehicle']:.3f} {val['fut_persist_IoU_pedestrian']:.3f})"
                 if "fut_mIoU" in val else "")
              + (f" give-way car read {val['give_soon_hit']:.3f}, false {val.get('give_soon_false', float('nan')):.3f}"
                 if "give_soon_hit" in val else "")
              + f" ({val['time']:.0f}s)", flush=True)
        ck = {"model": model.state_dict(), "epoch": ep, "val": val, "model_cfg": model_cfg, "args": vars(args),
              "rig": rig}
        torch.save(ck, os.path.join(args.out, "last.pt"))
        if val["loss"] < best:
            best = val["loss"]
            torch.save(ck, os.path.join(args.out, "best.pt"))
        with open(os.path.join(args.out, "history.json"), "w") as f:
            json.dump(hist, f, indent=1)
    print("done. best val loss", best)


if __name__ == "__main__":
    main()
