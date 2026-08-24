from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from stereo_oidn import MODEL_IDS
from stereo_oidn.export import MODEL_GEOMETRY_INPUTS, export_onnx
from stereo_oidn.io import read_json, save_checkpoint
from stereo_oidn.train import DEFAULT_INPUT_CONTRACT, build_model


pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")


@pytest.mark.parametrize("model_id", MODEL_IDS)
def test_all_models_export_active_odd_graph_with_ort_parity(
    model_id: str, tmp_path: Path
) -> None:
    torch.manual_seed(53)
    model, model_config = build_model(model_id)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith("stereo_strength"):
                parameter.fill_(0.75)
        if model_id == "decision":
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
