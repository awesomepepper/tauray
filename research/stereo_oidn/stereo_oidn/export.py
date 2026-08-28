"""Safe checkpoint to ONNX export with explicit geometry and ORT parity."""

from __future__ import annotations

import math
import statistics
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from . import MODEL_IDS, centered_route_mode, model_components
from .io import (
    EXPORT_SCHEMA,
    PipelineError,
    file_record,
    load_checkpoint,
    provenance,
    read_json,
    require_module,
    write_manifest,
)
from .oidn_weights import validate_official_initialization_record
from .train import (
    DEFAULT_INPUT_CONTRACT,
    build_model,
    forward_model,
    normalize_model_features,
    resolve_checkpoint_model_id,
)


BASE_INPUTS = ("color", "albedo", "normal")
_TARGET_INPUTS = ("target_to_source_grid", "target_to_source_mask")
_CENTER_RETURN_INPUTS = ("center_to_eye_grid", "center_to_eye_mask")
_CENTER_SPLAT_INPUTS = (
    "eye_to_center_splat",
    "eye_to_center_splat_mask",
    "depth",
)
_CENTER_EXACT_INPUTS = ("eye_to_center_grid", "eye_to_center_mask")
_STEREO_VETO_INPUTS = ("stereo_safe_mask", "risk_mask")


def _geometry_inputs(model_id: str) -> tuple[str, ...]:
    components = model_components(model_id)
    result: list[str] = []
    if components.intersection({"decision", "adapter"}):
        result.extend(_TARGET_INPUTS)
    route_mode = centered_route_mode(model_id)
    if route_mode == "splat":
        result.extend(_CENTER_SPLAT_INPUTS)
        result.extend(_CENTER_RETURN_INPUTS)
    elif route_mode == "exact":
        result.extend(_CENTER_EXACT_INPUTS)
        result.extend(_CENTER_RETURN_INPUTS)
    if components:
        result.extend(_STEREO_VETO_INPUTS)
    return tuple(result)


MODEL_GEOMETRY_INPUTS = {
    model_id: _geometry_inputs(model_id) for model_id in MODEL_IDS
}


def export_input_names(model_id: str) -> tuple[str, ...]:
    if model_id not in MODEL_GEOMETRY_INPUTS:
        raise PipelineError(f"unknown export model id: {model_id}")
    return BASE_INPUTS + MODEL_GEOMETRY_INPUTS[model_id]


def _dummy_inputs(model_id: str, height: int, width: int, torch: Any) -> tuple[Any, ...]:
    color = torch.rand(1, 2, 3, height, width, dtype=torch.float32)
    albedo = torch.rand_like(color)
    normal = torch.rand_like(color) * 2.0 - 1.0
    y = (torch.arange(height, dtype=torch.float32) + 0.5) * (2.0 / height) - 1.0
    x = (torch.arange(width, dtype=torch.float32) + 0.5) * (2.0 / width) - 1.0
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    grid = torch.stack((xx, yy), dim=-1)[None, None].expand(1, 2, -1, -1, -1).clone()
    mask = torch.ones(1, 2, 1, height, width, dtype=torch.float32)
    depth = torch.ones_like(mask)
    values: dict[str, Any] = {
        "color": color,
        "albedo": albedo,
        "normal": normal,
        "target_to_source_grid": grid,
        "target_to_source_mask": mask,
        "eye_to_center_grid": grid.clone(),
        "eye_to_center_mask": mask.clone(),
        "center_to_eye_grid": grid.clone(),
        "center_to_eye_mask": mask.clone(),
        "eye_to_center_splat": grid.clone(),
        "eye_to_center_splat_mask": mask.clone(),
        "depth": depth,
        "stereo_safe_mask": mask.clone(),
        "risk_mask": torch.zeros_like(mask),
    }
    return tuple(values[name] for name in export_input_names(model_id))


def _dynamic_axes(names: Sequence[str]) -> dict[str, dict[int, str]]:
    axes: dict[str, dict[int, str]] = {"denoised": {0: "batch"}}
    for name in names:
        axes[name] = {0: "batch"}
    return axes


def pack_export_output(model_id: str, value: Any) -> Any:
    """Apply the checkpoint-bound ONNX output layout.

    C1 exposes both eyes as six image channels so a runtime dispatches one
    graph per stereo frame.  Other research models retain the historical
    explicit eye dimension for checkpoint/export compatibility.
    """

    if model_id != "c1":
        return value
    if value.ndim != 5 or value.shape[1:3] != (2, 3):
        raise PipelineError(
            "C1 export output must be [B,2,3,H,W] before channel packing"
        )
    return value.reshape(value.shape[0], 6, *value.shape[-2:])


def _export_initialization_record(
    metadata: Mapping[str, Any],
    model_id: str,
    *,
    required: bool,
) -> dict[str, Any] | None:
    """Validate checkpoint lineage using metadata only and copy it for export."""

    record = metadata.get("initialization")
    if record is None:
        if required:
            raise PipelineError(
                "ONNX export requires official OIDN initialization metadata "
                f"for {model_id}"
            )
        return None
    try:
        return validate_official_initialization_record(
            record, model_id=model_id
        )
    except PipelineError as error:
        raise PipelineError(
            f"cannot export {model_id} with invalid official OIDN "
            f"initialization metadata: {error}"
        ) from error


def export_onnx(
    config_path: str | Path,
    *,
    checkpoint: str | Path | None = None,
    output_path: str | Path | None = None,
    model_id: str | None = None,
    skip_parity: bool = False,
    repo: str | Path | None = None,
) -> Path:
    config_source = Path(config_path).resolve()
    config = read_json(config_source)
    export_config = dict(config.get("export", config))
    checkpoint_path = Path(checkpoint or export_config.get("checkpoint", "")).resolve()
    state, metadata = load_checkpoint(checkpoint_path)
    color_contract = dict(DEFAULT_INPUT_CONTRACT)
    color_contract.update(dict(metadata.get("input_contract", {})))
    requested_model = model_id or export_config.get("model_id")
    selected_model = resolve_checkpoint_model_id(
        str(requested_model) if requested_model is not None else None,
        metadata,
        operation="export",
    )
    require_official_initializer = export_config.get(
        "require_official_initializer", False
    )
    if not isinstance(require_official_initializer, bool):
        raise PipelineError(
            "export require_official_initializer must be a JSON boolean"
        )
    initialization = _export_initialization_record(
        metadata,
        selected_model,
        required=require_official_initializer,
    )
    model, model_config = build_model(selected_model)
    model.load_state_dict(state, strict=True)
    model.eval()
    destination = Path(
        output_path or export_config.get("output", f"{selected_model}.onnx")
    ).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    height = int(export_config.get("height", 64))
    width = int(export_config.get("width", 64))
    if height < 16 or width < 16:
        raise PipelineError("ONNX export height and width must both be at least 16")
    try:
        import torch
        from torch import nn
    except ImportError as error:
        raise PipelineError("PyTorch is required for ONNX export") from error
    onnx = require_module("onnx", "export")
    names = export_input_names(selected_model)

    class ExplicitGeometryWrapper(nn.Module):
        def __init__(self, wrapped: Any):
            super().__init__()
            self.wrapped = wrapped

        def forward(self, *arguments: Any) -> Any:
            from .geometry import GeometryBundle

            values = dict(zip(names, arguments))
            model_input = normalize_model_features(
                values.pop("color"),
                values.pop("albedo"),
                values.pop("normal"),
                color_contract,
            )
            auxiliary = {
                name: values.pop(name)
                for name in ("stereo_safe_mask", "risk_mask")
                if name in values
            }
            geometry = GeometryBundle(**values)
            for name, tensor in auxiliary.items():
                setattr(geometry, name, tensor)
            output = forward_model(
                self.wrapped,
                selected_model,
                model_input,
                geometry,
                return_debug=False,
                input_contract=color_contract,
            )
            return pack_export_output(selected_model, output)

    wrapper = ExplicitGeometryWrapper(model)
    inputs = _dummy_inputs(selected_model, height, width, torch)
    try:
        torch.onnx.export(
            wrapper,
            inputs,
            str(destination),
            input_names=list(names),
            output_names=["denoised"],
            dynamic_axes=_dynamic_axes(names),
            opset_version=int(export_config.get("opset", 18)),
            do_constant_folding=True,
        )
    except Exception as error:
        raise PipelineError(
            f"ONNX export failed for {selected_model}: {error}. "
            "For splat models, use a PyTorch/ONNX version supporting ScatterReduce."
        ) from error
    graph = onnx.load(str(destination))
    graph_inputs = [value.name for value in graph.graph.input]
    missing = [name for name in names if name not in graph_inputs]
    if missing:
        raise PipelineError(
            "ONNX exporter folded required explicit inputs out of the graph: "
            f"{missing}"
        )

    parity: dict[str, Any]
    performance: dict[str, Any]
    if skip_parity:
        parity = {"status": "skipped_by_explicit_request"}
        performance = {"status": "skipped_by_explicit_request"}
    else:
        ort = require_module("onnxruntime", "export")
        session = ort.InferenceSession(
            str(destination),
            providers=list(export_config.get("providers", ["CPUExecutionProvider"])),
        )
        feed = {
            name: value.detach().cpu().numpy()
            for name, value in zip(names, inputs)
        }
        with torch.no_grad():
            expected = wrapper(*inputs).detach().cpu().numpy()
        actual = session.run(["denoised"], feed)[0]
        absolute = np.abs(expected - actual)
        max_abs = float(np.max(absolute))
        mean_abs = float(np.mean(absolute))
        scale = max(float(np.max(np.abs(expected))), 1.0e-8)
        relative = max_abs / scale
        atol = float(export_config.get("parity_atol", 1.0e-4))
        rtol = float(export_config.get("parity_rtol", 1.0e-3))
        passed = bool(max_abs <= atol + rtol * scale)
        parity = {
            "status": "pass" if passed else "fail",
            "max_abs": max_abs,
            "mean_abs": mean_abs,
            "max_relative_to_output": relative,
            "atol": atol,
            "rtol": rtol,
        }
        if not passed:
            raise PipelineError(f"ONNX Runtime parity failed: {parity}")
        warmup = int(export_config.get("warmup_iterations", 3))
        iterations = int(export_config.get("performance_iterations", 20))
        for _ in range(warmup):
            session.run(["denoised"], feed)
        timings = []
        for _ in range(iterations):
            started = time.perf_counter()
            session.run(["denoised"], feed)
            timings.append((time.perf_counter() - started) * 1000.0)
        timings.sort()
        p95 = timings[min(len(timings) - 1, math.ceil(0.95 * len(timings)) - 1)] if timings else float("nan")
        performance = {
            "provider": session.get_providers(),
            "warmup_iterations": warmup,
            "iterations": iterations,
            "median_ms": statistics.median(timings) if timings else float("nan"),
            "p95_ms": p95,
            "input_resolution": [height, width],
            "batch": 1,
        }
        maximum = export_config.get("max_p95_ms")
        if maximum is not None and p95 > float(maximum):
            raise PipelineError(
                f"ORT p95 {p95:.3f} ms exceeds the configured {float(maximum):.3f} ms gate"
            )

    manifest_path = destination.with_suffix(destination.suffix + ".manifest.json")
    tensor_input_specs = []
    for name, value in zip(names, inputs):
        tensor_input_specs.append(
            {
                "name": name,
                "shape": list(value.shape),
                "dtype": str(value.dtype).replace("torch.", ""),
                "geometry_map": name not in BASE_INPUTS,
            }
        )
    write_manifest(
        manifest_path,
        {
            "schema": EXPORT_SCHEMA,
            "model_id": selected_model,
            "model_config": model_config,
            "input_contract": color_contract,
            "output_contract": {
                "public_domain": "linear_hdr",
                "network_domain": "normalized_oidn_pu2",
                "tensor_layout": (
                    "B,C=6,H,W (left RGB then right RGB)"
                    if selected_model == "c1"
                    else "B,eye=2,C=3,H,W"
                ),
                "color_transfer": color_contract["color_transfer"],
                "peak_luminance": color_contract["peak_luminance"],
                "exposure_convention": color_contract["exposure_convention"],
                "input_pu_clamp": "max_1",
                "network_output_pu_clamp": "min_0_only",
            },
            "checkpoint": file_record(checkpoint_path),
            "checkpoint_contract": {
                "model_id": metadata.get("model_id"),
                "model_config_sha256": metadata.get("model_config_sha256"),
                "oidn_upstream": metadata.get("oidn_upstream"),
                "fusion": metadata.get("fusion"),
                "tauray_provenance": metadata.get("tauray_provenance"),
                "initialization": initialization,
            },
            "require_official_initializer": require_official_initializer,
            "config": file_record(config_source),
            "onnx": file_record(destination),
            "opset": int(export_config.get("opset", 18)),
            "tensor_inputs": tensor_input_specs,
            "inputs": tensor_input_specs,
            "geometry_is_explicit": all(
                name in graph_inputs for name in MODEL_GEOMETRY_INPUTS[selected_model]
            ),
            "ort_parity": parity,
            "performance": performance,
            "provenance": provenance(repo),
        },
    )
    return destination


__all__ = [
    "BASE_INPUTS",
    "MODEL_GEOMETRY_INPUTS",
    "export_input_names",
    "export_onnx",
    "pack_export_output",
]
