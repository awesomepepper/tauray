from __future__ import annotations

import pytest
import torch

from stereo_oidn import MODEL_IDS
from stereo_oidn.geometry import GeometryBundle
from stereo_oidn.train import build_model, forward_model


@pytest.mark.parametrize("model_id", MODEL_IDS)
def test_public_forward_handles_odd_resolution(model_id: str) -> None:
    torch.manual_seed(41)
    value = torch.rand(1, 2, 9, 17, 19)
    geometry = GeometryBundle.identity(1, 17, 19)
    model, _ = build_model(model_id)
    model.eval()
    with torch.no_grad():
        output, debug = forward_model(
            model,
            model_id,
            value,
            geometry,
            return_debug=True,
        )
    assert output.shape == (1, 2, 3, 17, 19)
    assert torch.isfinite(output).all()
    if isinstance(debug, dict) and "gate" in debug:
        assert debug["gate"].shape[-2:] == (17, 19)


def test_formal_resolution_mono_forward_is_not_alignment_rejected() -> None:
    model, _ = build_model("mono")
    value = torch.zeros(1, 2, 9, 360, 640)
    with torch.no_grad():
        output = forward_model(model, "mono", value, GeometryBundle())
    assert output.shape == (1, 2, 3, 360, 640)
