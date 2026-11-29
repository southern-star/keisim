#!/usr/bin/env python3
"""Compare two cross-lens checks before freezing a single candidate for the validation towns."""
import json

import cv2
import torch

from diagnose_reality_vehicle_edges import CFG, OUT, ROOT, replay
from fit_reality_vehicle_edges import FIT, load_model, rank
from keireality.dataset import file_hash, write_json, writer_lock
from keireality.vehicle_edge_agreement import CrossCameraBoundaryDepth
from reality_closed_loop import Runtime


AGREEMENT = ROOT / "keireality/vehicle_edge_agreement.py"
SELECTED = FIT / "deployment.json"


def selected_model(selection):
    model = load_model()
    if selection["mode"] == "learned":
        return model
    if file_hash(AGREEMENT) != selection["agreement_model"]:
        raise ValueError("Cross-camera depth code differs from the frozen selection")
    return CrossCameraBoundaryDepth(model, selection["mode"]).cuda().eval()


def select():
    first = json.loads((FIT / "selection.json").read_text())
    model = load_model()
    modes = ("confirmed", "tele")
    candidates = {mode: CrossCameraBoundaryDepth(model, mode).cuda().eval() for mode in modes}
    methods = {mode: (lambda f, m=m: m.metres(f, .80)) for mode, m in candidates.items()}
    dest = OUT / "agreement-development"
    with writer_lock(dest):
        runtime = Runtime(background_repair=True)
        rows = []
        try:
            for town in CFG["selection_towns"]:
                row = replay(runtime, town, dest, methods)
                write_json(dest / f"town{town}.json", row)
                rows.append(row)
                print("cross-camera", town, row["tracks"]["sweep"]["methods"], flush=True)
        finally:
            runtime.env.close()
        ranks = dict(first["ranks"], **{mode: rank(rows, mode) for mode in modes})
        best = max(ranks, key=ranks.get)
        chosen = dict(first, name=best, mode=best if best in modes else "learned",
                      confidence=.80 if best in modes else (.55 if best == "broad" else .80),
                      ranks=ranks, agreement_model=file_hash(AGREEMENT),
                      original_selection=file_hash(FIT / "selection.json"),
                      agreement_development={r["town"]: file_hash(dest/f"town{r['town']}.json") for r in rows})
        write_json(SELECTED, chosen)
        print("frozen", best, ranks, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    select()
