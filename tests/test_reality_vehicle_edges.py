from pathlib import Path

import numpy as np
import torch

from keireality.vehicle_edges import VehicleBoundaryDepth
from keireality.vehicle_edge_agreement import CrossCameraBoundaryDepth
from keisim.config import SEM


def test_oracle_band_uses_the_same_stride_two_rays_as_the_depth_head(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from diagnose_reality_vehicle_edges import vehicle_band

    label = np.full((2, 8, 14), SEM["road"], np.uint8)
    label[0, :, :6] = SEM["vehicle"]
    expected = np.zeros((2, 4, 7), bool)
    expected[0, :, 2:4] = True
    np.testing.assert_array_equal(vehicle_band(label), expected)


def test_inference_selects_one_layer_per_edge_ray_and_preserves_unrelated_rays(monkeypatch):
    original = torch.full((1, 2, 8, 12), 20.)
    original[..., 0, 5:7] = 0.
    stem = torch.zeros(1, 2, 64, 8, 12)
    stem[:, :, 0, :, :6] = 1.
    logits = torch.full((1, 2, max(SEM.values()) + 1, 4, 6), -4.)
    logits[:, :, SEM["vehicle"]] = 4.
    features = dict(stem=stem, source_logits=logits, estimated_depth=original.clone())
    model = VehicleBoundaryDepth()

    def two_planes(x):
        near = torch.full_like(x[:, :1], 5.)
        far = torch.full_like(near, 50.)
        return (x[:, :1] * 2 - 1) * 8, torch.cat((near.log(), far.log()), 1)

    monkeypatch.setattr(model, "forward", two_planes)
    result = model.metres(features, .80)
    expected = original.clone()
    expected[..., 5] = 5.
    expected[..., 6] = 50.
    expected[..., 0, 6] = 0.
    torch.testing.assert_close(result, expected)
    assert torch.equal(original, features["estimated_depth"])


def test_finer_lens_only_confirms_rays_with_matching_range_and_overlap():
    class Proposal(torch.nn.Module):
        def metres(self, features, confidence):
            return torch.full_like(features["estimated_depth"], 28.)

    depth = torch.full((1, 2, 80, 160), 40.)
    depth[:, 1] = 30.
    candidate = CrossCameraBoundaryDepth(Proposal(), "tele")
    result = candidate.metres({"estimated_depth": depth}, .8)
    assert result[0, 0, 35, 80] == 30.
    assert result[0, 0, 35, 4] == 40.
    assert torch.equal(result[:, 1], depth[:, 1])
    depth[:, 1] = 80.
    assert torch.equal(candidate.metres({"estimated_depth": depth}, .8), depth)


def test_an_unobserved_vehicle_endpoint_cannot_pass_the_contour_check(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from eval_reality_vehicle_edges import BASE, METHOD, preserved

    values = {"vehicle_contrast": None, "white_line_contrast": .50}
    row = {"methods": {BASE: values, METHOD: {**values, "white_line_contrast": .49}}}
    assert preserved(row, temporal=False) == {"vehicle_contrast": False, "white_line_contrast": False}
