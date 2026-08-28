from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from stereo_oidn import MODEL_IDS, model_components
from stereo_oidn.export import (
    MODEL_GEOMETRY_INPUTS,
    _export_initialization_record,
    export_onnx,
    pack_export_output,
)
from stereo_oidn.io import PipelineError, read_json, save_checkpoint
from stereo_oidn.train import DEFAULT_INPUT_CONTRACT, build_model


pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")


@pytest.mark.parametrize("model_id", MODEL_IDS)
def test_all_models_export_active_odd_graph_with_ort_parity(
    model_id: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import stereo_oidn.export as export_module

    monkeypatch.setattr(
        export_module,
        "validate_official_initialization_record",
        lambda record, *, model_id: {
            "validated": True,
            "model_id": model_id,
            "source": dict(record),
        },
    )
    torch.manual_seed(53)
    model, model_config = build_model(model_id)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith("stereo_strength"):
                parameter.fill_(0.75)
        if "decision" in model_components(model_id):
            for head in (
                model.experts.full_head,
                model.experts.half_head,
                model.experts.quarter_head,
            ):
                head[-1].weight.normal_(std=0.01)

    checkpoint = tmp_path / f"{model_id}.safetensors"
    save_checkpoint(
        checkpoint,
        model.state_dict(),
        {
            "schema": "tauray.stereo-oidn.checkpoint.v1",
            "model_id": model_id,
            "model_config": model_config,
            "input_contract": dict(DEFAULT_INPUT_CONTRACT),
            "initialization": {"checkpoint": model_id},
        },
    )
    output = tmp_path / f"{model_id}.onnx"
    config = tmp_path / f"{model_id}.json"
    config.write_text(
        json.dumps(
            {
                "export": {
                    "model_id": model_id,
                    "checkpoint": str(checkpoint),
                    "output": str(output),
                    "height": 17,
                    "width": 19,
                    "opset": 18,
                    "parity_atol": 1.0e-4,
                    "parity_rtol": 0.0,
                    "warmup_iterations": 0,
                    "performance_iterations": 1,
                }
            }
        ),
        encoding="utf-8",
    )
    exported = export_onnx(config, repo=tmp_path)
    manifest = read_json(exported.with_suffix(".onnx.manifest.json"))
    assert manifest["ort_parity"]["status"] == "pass"
    assert manifest["ort_parity"]["max_abs"] <= 1.0e-4
    names = {item["name"] for item in manifest["tensor_inputs"]}
    assert set(MODEL_GEOMETRY_INPUTS[model_id]) <= names
    assert manifest["geometry_is_explicit"] is True
    assert manifest["checkpoint_contract"]["initialization"] == {
        "validated": True,
        "model_id": model_id,
        "source": {"checkpoint": model_id},
    }
    assert manifest["require_official_initializer"] is False
    if model_id == "c1":
        assert manifest["output_contract"]["tensor_layout"] == (
            "B,C=6,H,W (left RGB then right RGB)"
        )
    else:
        assert manifest["output_contract"]["tensor_layout"] == (
            "B,eye=2,C=3,H,W"
        )


def test_c1_export_channel_order_is_left_then_right() -> None:
    left = torch.full((1, 3, 2, 2), 3.0)
    right = torch.full((1, 3, 2, 2), 7.0)
    stereo = torch.stack((left, right), dim=1)
    packed = pack_export_output("c1", stereo)
    assert packed.shape == (1, 6, 2, 2)
    assert torch.equal(packed[:, :3], left)
    assert torch.equal(packed[:, 3:], right)


def test_export_initializer_gate_keeps_legacy_nonformal_compatibility() -> None:
    assert _export_initialization_record(
        {}, "mono", required=False
    ) is None
    with pytest.raises(PipelineError, match="requires official OIDN"):
        _export_initialization_record({}, "mono", required=True)


def test_export_rejects_missing_initializer_when_config_requires_it(
    tmp_path: Path,
) -> None:
    model, model_config = build_model("mono")
    checkpoint = tmp_path / "mono.safetensors"
    save_checkpoint(
        checkpoint,
        model.state_dict(),
        {
            "schema": "tauray.stereo-oidn.checkpoint.v1",
            "model_id": "mono",
            "model_config": model_config,
            "input_contract": dict(DEFAULT_INPUT_CONTRACT),
        },
    )
    config = tmp_path / "formal-export.json"
    config.write_text(
        json.dumps(
            {
                "export": {
                    "model_id": "mono",
                    "checkpoint": str(checkpoint),
                    "output": str(tmp_path / "mono.onnx"),
                    "require_official_initializer": True,
                }
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(PipelineError, match="requires official OIDN"):
        export_onnx(config)


def test_export_rejects_claimed_but_invalid_initializer() -> None:
    with pytest.raises(PipelineError, match="invalid official OIDN"):
        _export_initialization_record(
            {"initialization": {}}, "mono", required=False
        )
