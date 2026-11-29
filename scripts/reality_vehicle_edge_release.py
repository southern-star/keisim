"""Load the released vehicle-boundary experiment from its two hash-pinned runtime files."""
import json

import torch

from download_reality_release import MANIFEST, ROOT, VEHICLE_EDGE_TAG, verify
from keireality.dataset import file_hash
from keireality.vehicle_edge_agreement import CrossCameraBoundaryDepth
from keireality.vehicle_edges import VehicleBoundaryDepth


def load_vehicle_edge_experiment(device="cuda"):
    manifest = json.loads(MANIFEST.with_name(VEHICLE_EDGE_TAG + ".json").read_text())
    paths = {}
    for item in manifest["files"]:
        if item["asset"] in ("vehicle-edge-depth.pt", "vehicle-edge-deployment.json"):
            path = ROOT / item["path"]
            verify(path, item)
            paths[item["asset"]] = path
    selected = json.loads(paths["vehicle-edge-deployment.json"].read_text())
    weights = paths["vehicle-edge-depth.pt"]
    if (selected["checkpoint"] != file_hash(weights)
            or selected["model"] != file_hash(ROOT / "keireality/vehicle_edges.py")
            or selected["agreement_model"] != file_hash(ROOT / "keireality/vehicle_edge_agreement.py")
            or selected["protocol"] != file_hash(ROOT / "configs/reality/p2_vehicle_edges.json")
            or selected["mode"] != "confirmed" or not .5 <= selected["confidence"] <= 1.):
        raise ValueError("The vehicle-edge weights, selection and rendering code do not match")
    depth = VehicleBoundaryDepth()
    depth.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True)["model"])
    model = CrossCameraBoundaryDepth(depth, selected["mode"]).to(device).eval().requires_grad_(False)
    return model, selected["confidence"]
