"""Four-grid evaluation, report generation, and paired scene bootstrap."""

from __future__ import annotations

import csv
import math
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from . import (
    FORMAL_MODEL_IDS,
    MODEL_IDS,
    centered_route_mode,
    is_single_view_model,
    model_components,
)
from .dataset import (
    DatasetFields,
    StereoDataset,
    stereo_collate_torch,
    verify_dataset_archives,
)
from .io import (
    DATASET_SCHEMA,
    EVALUATION_SCHEMA,
    PipelineError,
    file_record,
    load_checkpoint,
    provenance,
    read_json,
    read_manifest,
    write_manifest,
)
from .oidn_weights import (
    official_initialization_identity,
    validate_official_initialization_record,
)
from .train import (
    DEFAULT_INPUT_CONTRACT,
    build_model,
    forward_model,
    normalize_model_features,
    resolve_checkpoint_model_id,
    validate_checkpoint_model_config,
    validate_dataset_for_model,
)


METRICS = (
    "mse",
    "mae",
    "psnr",
    "ms_ssim",
    "left_psnr",
    "right_psnr",
    "left_ms_ssim",
    "right_ms_ssim",
    "residual_bce",
    "depth_edge_rmse",
    "disocclusion_rmse",
    "glossy_rmse",
    "swap_error",
)


def parse_checkpoint_overrides(
    checkpoint: str | Path | Sequence[str | Path] | None,
    model_id: str | None = None,
) -> list[dict[str, Any]] | None:
    """Parse repeatable ``MODEL_ID=PATH`` overrides without guessing IDs.

    A single untagged path retains the legacy ``--checkpoint PATH
    --model-id ID`` form. Multiple paths are accepted only when every item is
    tagged, which prevents an ordering-dependent model/checkpoint association.
    """

    if checkpoint is None:
        return None
    raw_values = (
        [checkpoint]
        if isinstance(checkpoint, (str, Path))
        else list(checkpoint)
    )
    if not raw_values:
        raise PipelineError("--checkpoint was provided without a value")
    specifications: list[dict[str, Any]] = []
    for raw in raw_values:
        text = str(raw)
        tagged_model: str | None = None
        path = text
        if "=" in text:
            prefix, candidate_path = text.split("=", 1)
            if prefix in MODEL_IDS:
                tagged_model = prefix
                path = candidate_path
        if tagged_model is not None:
            if model_id is not None and model_id != tagged_model:
                raise PipelineError(
                    f"--model-id {model_id!r} conflicts with checkpoint tag "
                    f"{tagged_model!r}"
                )
        elif len(raw_values) > 1:
            raise PipelineError(
                "multiple --checkpoint values must use MODEL_ID=PATH"
            )
        if not path:
            raise PipelineError("checkpoint path cannot be empty")
        specifications.append(
            {"model_id": tagged_model or model_id, "path": path}
        )
    return specifications


LOWER_IS_BETTER = {
    name: name not in {
        "psnr", "ms_ssim", "left_psnr", "right_psnr",
        "left_ms_ssim", "right_ms_ssim",
    }
    for name in METRICS
}
DIAGNOSTICS = (
    "gate_mean",
    "gate_p95",
    "gate_open_fraction",
    "peak_vram_mb",
    "inference_ms",
    "decision_best_hard_route_mse",
    "decision_best_hard_route_delta_mse",
)
BOOTSTRAP_METRICS = ("mse", "psnr", "glossy_rmse", "disocclusion_rmse")


METRIC_GEOMETRY_FIELDS = frozenset(
    {"target_to_source_grid", "target_to_source_mask", "depth"}
)
MODEL_SAMPLE_FIELDS = frozenset({"color", "albedo", "normal"})
_TARGET_FORWARD_GEOMETRY = frozenset(
    {
        "target_to_source_grid",
        "target_to_source_mask",
    }
)
_TARGET_REQUIRED_GEOMETRY = frozenset({"target_to_source_grid"})
_CENTER_RETURN_GEOMETRY = frozenset(
    {"center_to_eye_grid", "center_to_eye_mask"}
)
_CENTER_SPLAT_GEOMETRY = frozenset(
    {"eye_to_center_splat", "eye_to_center_splat_mask", "depth"}
)
_CENTER_EXACT_GEOMETRY = frozenset(
    {"eye_to_center_grid", "eye_to_center_mask"}
)
_STEREO_VETO_GEOMETRY = frozenset({"stereo_safe_mask", "risk_mask"})

_model_geometry_fields: dict[str, frozenset[str]] = {}
_required_model_geometry_fields: dict[str, frozenset[str]] = {}
for _model_id in MODEL_IDS:
    _components = model_components(_model_id)
    _fields: frozenset[str] = frozenset()
    _required: frozenset[str] = frozenset()
    if _components.intersection({"decision", "adapter"}):
        _fields |= _TARGET_FORWARD_GEOMETRY
        _required |= _TARGET_REQUIRED_GEOMETRY
    _route_mode = centered_route_mode(_model_id)
    if _route_mode == "splat":
        _fields |= _CENTER_SPLAT_GEOMETRY | _CENTER_RETURN_GEOMETRY
        _required |= _CENTER_SPLAT_GEOMETRY | _CENTER_RETURN_GEOMETRY
    elif _route_mode == "exact":
        _fields |= _CENTER_EXACT_GEOMETRY | _CENTER_RETURN_GEOMETRY
        _required |= _CENTER_EXACT_GEOMETRY | _CENTER_RETURN_GEOMETRY
    if _components:
        _fields |= _STEREO_VETO_GEOMETRY
    _model_geometry_fields[_model_id] = frozenset(_fields)
    _required_model_geometry_fields[_model_id] = frozenset(_required)

MODEL_GEOMETRY_FIELDS: Mapping[str, frozenset[str]] = _model_geometry_fields
REQUIRED_MODEL_GEOMETRY_FIELDS: Mapping[
    str, frozenset[str]
] = _required_model_geometry_fields
_ARCHIVE_SCOPES = ("static", "geometry", "sample")
_ARCHIVE_RECORDS = {
    "static": "static_archive",
    "geometry": "geometry_archive",
    "sample": "sample_archive",
}


def evaluation_dataset_fields(model_id: str | None) -> DatasetFields:
    """Return the archive projection for one independent evaluation pass.

    ``None`` denotes the no-denoise pass. Every pass retains the CPU arrays
    needed by :func:`sample_metrics`, while checkpoint passes add only the
    fields consumed by that model's forward route.
    """

    if model_id is not None and model_id not in MODEL_GEOMETRY_FIELDS:
        raise PipelineError(f"unknown evaluation model id {model_id!r}")
    sample = {"color", "material"}
    geometry = set(METRIC_GEOMETRY_FIELDS)
    if model_id is not None:
        sample.update(MODEL_SAMPLE_FIELDS)
        geometry.update(MODEL_GEOMETRY_FIELDS[model_id])
    return DatasetFields(
        static=frozenset({"target"}),
        geometry=frozenset(geometry),
        sample=frozenset(sample),
    )


def _evaluation_archive_layout(
    dataset_path: str | Path,
    manifest: Mapping[str, Any],
    *,
    split: str,
) -> dict[str, frozenset[str]]:
    """Return fields present in every selected archive of each scope."""

    source = Path(dataset_path).resolve()
    samples = [
        sample
        for sample in manifest.get("samples", [])
        if str(sample.get("split")) == split
    ]
    layout: dict[str, frozenset[str]] = {}
    for scope in _ARCHIVE_SCOPES:
        record_name = _ARCHIVE_RECORDS[scope]
        records = [sample.get(record_name) for sample in samples]
        if not records or not all(isinstance(record, Mapping) for record in records):
            layout[scope] = frozenset()
            continue
        paths: dict[Path, Mapping[str, Any]] = {}
        for record in records:
            assert isinstance(record, Mapping)
            path = Path(str(record.get("path", "")))
            if not path.is_absolute():
                path = source.parent / path
            paths[path.resolve()] = record
        common: frozenset[str] | None = None
        for path in paths:
            try:
                with np.load(path, allow_pickle=False) as archive:
                    names = frozenset(archive.files)
            except (OSError, ValueError) as error:
                raise PipelineError(
                    f"cannot inspect evaluation {scope} archive {path}: {error}"
                ) from error
            common = names if common is None else common.intersection(names)
        layout[scope] = common or frozenset()
    return layout


def _field_scope_preferences(field: str) -> tuple[str, str, str]:
    if field == "target":
        return ("static", "sample", "geometry")
    if field in MODEL_SAMPLE_FIELDS | {"color", "material"}:
        return ("sample", "static", "geometry")
    return ("geometry", "static", "sample")


def resolve_evaluation_dataset_fields(
    dataset_path: str | Path,
    manifest: Mapping[str, Any],
    model_id: str | None,
    *,
    split: str,
    archive_layout: Mapping[str, frozenset[str]] | None = None,
) -> DatasetFields:
    """Route required and optional evaluation fields to their actual archives.

    Synchronous captures use the fixed static/geometry/sample split represented
    by :func:`evaluation_dataset_fields`. Legacy prepared-AOV datasets instead
    store albedo, normal, depth, and correspondence maps in the static archive
    and may not contain material at all. Optional metric fields are selected
    only when every archive in one scope contains them.
    """

    if model_id is not None and model_id not in MODEL_GEOMETRY_FIELDS:
        raise PipelineError(f"unknown evaluation model id {model_id!r}")
    layout = dict(
        archive_layout
        or _evaluation_archive_layout(dataset_path, manifest, split=split)
    )
    required = {"target", "color"}
    optional = set(METRIC_GEOMETRY_FIELDS) | {"material"}
    if model_id is not None:
        required.update(MODEL_SAMPLE_FIELDS - {"color"})
        required.update(REQUIRED_MODEL_GEOMETRY_FIELDS[model_id])
        optional.update(
            MODEL_GEOMETRY_FIELDS[model_id]
            - REQUIRED_MODEL_GEOMETRY_FIELDS[model_id]
        )
    optional.difference_update(required)

    routed = {scope: set() for scope in _ARCHIVE_SCOPES}
    missing: list[str] = []
    for field in sorted(required):
        scope = next(
            (
                candidate
                for candidate in _field_scope_preferences(field)
                if field in layout.get(candidate, frozenset())
            ),
            None,
        )
        if scope is None:
            missing.append(field)
        else:
            routed[scope].add(field)
    if missing:
        label = model_id or "no-denoise"
        raise PipelineError(
            f"evaluation archives for {label} are missing required fields: "
            + ", ".join(missing)
        )
    for field in sorted(optional):
        scope = next(
            (
                candidate
                for candidate in _field_scope_preferences(field)
                if field in layout.get(candidate, frozenset())
            ),
            None,
        )
        if scope is not None:
            routed[scope].add(field)
    return DatasetFields(
        static=frozenset(routed["static"]),
        geometry=frozenset(routed["geometry"]),
        sample=frozenset(routed["sample"]),
    )


def _dataset_projection_record(
    model_id: str | None, fields: DatasetFields
) -> dict[str, Any]:
    return {
        "model_id": model_id or "no-denoise",
        **{
            scope: sorted(getattr(fields, scope))
            for scope in _ARCHIVE_SCOPES
        },
    }


def _validate_formal_checkpoint_ids(model_ids: Sequence[str]) -> None:
    expected = set(FORMAL_MODEL_IDS)
    actual = list(model_ids)
    if len(actual) != len(FORMAL_MODEL_IDS) or set(actual) != expected:
        raise PipelineError(
            "formal evaluation requires exactly one resolved checkpoint for "
            f"each formal model ID {FORMAL_MODEL_IDS}; resolved: {actual}"
        )


def _checkpoint_initialization_record(
    metadata: Mapping[str, Any],
    model_id: str,
    *,
    required: bool,
) -> dict[str, Any] | None:
    """Validate claimed official lineage without reopening the source TZA."""

    record = metadata.get("initialization")
    if record is None:
        if required:
            raise PipelineError(
                "formal evaluation checkpoint for "
                f"{model_id} has no official OIDN initialization metadata"
            )
        return None
    try:
        return validate_official_initialization_record(
            record, model_id=model_id
        )
    except PipelineError as error:
        raise PipelineError(
            f"checkpoint for {model_id} has invalid official OIDN "
            f"initialization metadata: {error}"
        ) from error


def _formal_initialization_identity(
    checkpoints: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Require one registered cleanAux lineage across all formal checkpoints."""

    identities = [
        official_initialization_identity(item["initialization"])
        for item in checkpoints
    ]
    digests = {str(identity["identity_sha256"]) for identity in identities}
    if len(digests) != 1:
        raise PipelineError(
            "formal evaluation checkpoints do not share one official OIDN "
            f"cleanAux initialization lineage: {sorted(digests)}"
        )
    return identities[0]


def _evaluation_loader_options(
    evaluation: Mapping[str, Any], selected_device: Any
) -> dict[str, Any]:
    """Build deterministic per-pass loader options for the selected device."""

    return {
        "batch_size": int(evaluation.get("batch_size", 1)),
        "shuffle": False,
        "num_workers": int(evaluation.get("workers", 0)),
        "collate_fn": stereo_collate_torch,
        "pin_memory": selected_device.type == "cuda",
    }


def _metric_geometry_arrays(batch: Mapping[str, Any]) -> dict[str, np.ndarray]:
    """Keep quality-metric geometry on the CPU in its collated representation."""

    return {
        name: np.asarray(batch[name])
        for name in METRIC_GEOMETRY_FIELDS | {"material"}
        if name in batch
    }


def _evaluation_model_tensors(
    batch: Mapping[str, Any],
    model_id: str,
    device: Any,
    input_contract: Mapping[str, Any] | None,
) -> tuple[Any, Any, Any | None]:
    """Transfer only network-consumed fields for one checkpoint pass.

    The reference remains on the CPU for models without Decision routing.
    Decision-containing models are the exception because the best-hard-route
    diagnostic compares four GPU-resident expert candidates with the target.
    """

    if model_id not in MODEL_GEOMETRY_FIELDS:
        raise PipelineError(f"unknown evaluation model id {model_id!r}")
    import torch
    from .geometry import GeometryBundle

    def tensor(name: str) -> Any:
        value = batch[name]
        if isinstance(value, torch.Tensor):
            return value.to(
                device=device, dtype=torch.float32, non_blocking=True
            )
        return torch.from_numpy(np.asarray(value)).to(
            device=device, dtype=torch.float32, non_blocking=True
        )

    contract = dict(DEFAULT_INPUT_CONTRACT)
    contract.update(dict(input_contract or {}))
    value = normalize_model_features(
        tensor("color"), tensor("albedo"), tensor("normal"), contract
    )
    geometry = GeometryBundle(
        **{
            name: tensor(name)
            for name in MODEL_GEOMETRY_FIELDS[model_id]
            if name in batch
        }
    )
    hard_route_target = (
        tensor("target")
        if "decision" in model_components(model_id)
        else None
    )
    return value, geometry, hard_route_target


def warp_numpy(
    source: np.ndarray, grid: np.ndarray, mask: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """NumPy equivalent of bilinear grid_sample(align_corners=False)."""

    channels, height, width = source.shape
    if grid.shape != (height, width, 2):
        raise PipelineError("warp grid must be [H,W,2]")
    x = ((grid[..., 0] + 1.0) * width - 1.0) * 0.5
    y = ((grid[..., 1] + 1.0) * height - 1.0) * 0.5
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    fx = x - x0
    fy = y - y0
    valid = np.isfinite(grid).all(axis=-1) & (np.abs(grid) <= 1.0).all(axis=-1)
    if mask is not None:
        valid &= np.asarray(mask).reshape(height, width) > 0
    output = np.zeros_like(source, dtype=np.float32)
    for dx, dy, weight in (
        (0, 0, (1 - fx) * (1 - fy)),
        (1, 0, fx * (1 - fy)),
        (0, 1, (1 - fx) * fy),
        (1, 1, fx * fy),
    ):
        px = x0 + dx
        py = y0 + dy
        corner = valid & (px >= 0) & (px < width) & (py >= 0) & (py < height)
        safe_x = np.clip(px, 0, width - 1)
        safe_y = np.clip(py, 0, height - 1)
        output += source[:, safe_y, safe_x] * (weight * corner)[None]
    output[:, ~valid] = 0
    return output, valid[None].astype(np.float32)


def sample_metrics(
    prediction: np.ndarray,
    target: np.ndarray,
    geometry: Mapping[str, np.ndarray],
) -> dict[str, float]:
    if prediction.ndim == 3:
        if prediction.shape != target.shape or prediction.shape[0] != 3:
            raise PipelineError("single-view prediction/reference must both be [3,H,W]")
        error = prediction.astype(np.float64) - target.astype(np.float64)
        mse = float(np.mean(error * error))
        peak = max(1.0, float(np.max(np.abs(target))))
        return {
            **{name: float("nan") for name in METRICS},
            "mse": mse,
            "mae": float(np.mean(np.abs(error))),
            "psnr": float("inf") if mse == 0 else 10.0 * math.log10(peak * peak / mse),
            "ms_ssim": ms_ssim_numpy(prediction, target),
        }
    if prediction.shape != target.shape or prediction.shape[0:2] != (2, 3):
        raise PipelineError("prediction/reference must both be [2,3,H,W]")
    error = prediction.astype(np.float64) - target.astype(np.float64)
    mse = float(np.mean(error * error))
    mae = float(np.mean(np.abs(error)))
    peak = max(1.0, float(np.nanmax(np.abs(target))))
    psnr = float("inf") if mse == 0 else 10.0 * math.log10(peak * peak / mse)
    grid = geometry.get("target_to_source_grid")
    mask = geometry.get("target_to_source_mask")
    residual_terms: list[np.ndarray] = []
    if grid is not None:
        for target_eye in range(2):
            warped, valid = warp_numpy(
                error[1 - target_eye].astype(np.float32),
                grid[target_eye],
                None if mask is None else mask[target_eye],
            )
            difference = np.abs(error[target_eye] - warped)
            selected = difference[valid.repeat(3, axis=0) > 0]
            if selected.size:
                residual_terms.append(selected)
    residual_bce = (
        float(np.mean(np.concatenate(residual_terms)))
        if residual_terms
        else float("nan")
    )
    eye_mse = np.mean(error * error, axis=(1, 2, 3))
    eye_peak = np.maximum(
        1.0, np.max(np.abs(target), axis=(1, 2, 3))
    )
    eye_psnr = np.where(
        eye_mse == 0,
        np.inf,
        10.0 * np.log10(eye_peak * eye_peak / np.maximum(eye_mse, 1.0e-30)),
    )
    eye_ms_ssim = [
        ms_ssim_numpy(prediction[eye], target[eye]) for eye in range(2)
    ]

    def masked_rmse(mask_value: np.ndarray | None) -> float:
        if mask_value is None:
            return float("nan")
        selected = np.asarray(mask_value, dtype=bool)
        if selected.ndim == 4:
            selected = selected[:, 0]
        expanded = np.repeat(selected[:, None], 3, axis=1)
        values = error[expanded]
        return float(np.sqrt(np.mean(values * values))) if values.size else float("nan")

    depth = geometry.get("depth")
    depth_edge = None
    if depth is not None:
        depth_value = np.asarray(depth)[:, 0]
        dx = np.zeros_like(depth_value)
        dy = np.zeros_like(depth_value)
        dx[:, :, 1:] = np.abs(depth_value[:, :, 1:] - depth_value[:, :, :-1])
        dy[:, 1:, :] = np.abs(depth_value[:, 1:, :] - depth_value[:, :-1, :])
        gradient = np.maximum(dx, dy)
        finite_positive = gradient[np.isfinite(gradient) & (gradient > 0)]
        threshold = (
            max(1.0e-4, float(np.percentile(finite_positive, 75)))
            if finite_positive.size else float("inf")
        )
        depth_edge = gradient >= threshold
    disocclusion = None
    if mask is not None:
        disocclusion = np.asarray(mask)[:, 0] <= 0
    glossy = None
    material = geometry.get("material")
    if material is not None:
        material = np.asarray(material)
        glossy = (material[:, 1] <= 0.25) | (material[:, 0] >= 0.50)
    return {
        "mse": mse,
        "mae": mae,
        "psnr": psnr,
        "ms_ssim": float(np.mean(eye_ms_ssim)),
        "left_psnr": float(eye_psnr[0]),
        "right_psnr": float(eye_psnr[1]),
        "left_ms_ssim": float(eye_ms_ssim[0]),
        "right_ms_ssim": float(eye_ms_ssim[1]),
        "residual_bce": residual_bce,
        "depth_edge_rmse": masked_rmse(depth_edge),
        "disocclusion_rmse": masked_rmse(disocclusion),
        "glossy_rmse": masked_rmse(glossy),
    }


def _downsample2(value: np.ndarray) -> np.ndarray:
    channels, height, width = value.shape
    if height < 2 or width < 2:
        return value
    height -= height % 2
    width -= width % 2
    return value[:, :height, :width].reshape(
        channels, height // 2, 2, width // 2, 2
    ).mean(axis=(2, 4))


def _global_ssim(first: np.ndarray, second: np.ndarray) -> float:
    first = first.astype(np.float64)
    second = second.astype(np.float64)
    mu_x = np.mean(first, axis=(1, 2))
    mu_y = np.mean(second, axis=(1, 2))
    var_x = np.var(first, axis=(1, 2))
    var_y = np.var(second, axis=(1, 2))
    covariance = np.mean(
        (first - mu_x[:, None, None]) * (second - mu_y[:, None, None]),
        axis=(1, 2),
    )
    c1, c2 = 0.01**2, 0.03**2
    value = ((2 * mu_x * mu_y + c1) * (2 * covariance + c2)) / (
        (mu_x * mu_x + mu_y * mu_y + c1) * (var_x + var_y + c2)
    )
    return float(np.clip(np.mean(value), 0.0, 1.0))


def ms_ssim_numpy(first: np.ndarray, second: np.ndarray) -> float:
    """Dependency-free PU2-domain five-level structural score."""

    scores = []
    def pu2(value: np.ndarray) -> np.ndarray:
        value = np.maximum(value.astype(np.float64), 0.0)
        encoded = np.where(
            value <= 1.57945760e-6,
            1.41283765e3 * value,
            np.where(
                value <= 0.0322087631,
                1.64593172 * np.power(value, 0.431384981) - 0.00294139609,
                0.192653254 * np.log(value + 0.00626026094) + 0.998620152,
            ),
        )
        norm = 1.0 / (
            0.192653254 * math.log(65_504.0 + 0.00626026094) + 0.998620152
        )
        return np.minimum(encoded * norm, 1.0)

    current_first, current_second = pu2(first), pu2(second)
    for _ in range(5):
        scores.append(_global_ssim(current_first, current_second))
        if min(current_first.shape[-2:]) < 4:
            break
        current_first = _downsample2(current_first)
        current_second = _downsample2(current_second)
    weights = np.asarray([0.0448, 0.2856, 0.3001, 0.2363, 0.1333])[: len(scores)]
    weights /= weights.sum()
    return float(np.prod(np.maximum(scores, 1.0e-8) ** weights))


def gate_statistics(debug: Mapping[str, Any] | None) -> dict[str, float]:
    gates = []
    if isinstance(debug, Mapping):
        for name in ("gate", "gate_learned"):
            value = debug.get(name)
            if value is not None and hasattr(value, "detach"):
                gates.append(value.detach().float().cpu().numpy().reshape(-1))
        for level in ("h8", "h16"):
            nested = debug.get(level)
            if isinstance(nested, Mapping):
                value = nested.get("gate")
                if value is not None and hasattr(value, "detach"):
                    gates.append(value.detach().float().cpu().numpy().reshape(-1))
    if not gates:
        return {
            "gate_mean": float("nan"),
            "gate_p95": float("nan"),
            "gate_open_fraction": float("nan"),
        }
    values = np.concatenate(gates)
    return {
        "gate_mean": float(np.mean(values)),
        "gate_p95": float(np.percentile(values, 95)),
        "gate_open_fraction": float(np.mean(values > 0.5)),
    }


def decision_best_hard_route(
    debug: Mapping[str, Any] | None,
    reference: Any,
    input_contract: Mapping[str, Any] | None = None,
) -> Any | None:
    """Best target-only hard expert route; not a bound on a soft mixture."""

    if not isinstance(debug, Mapping):
        return None
    base = debug.get("base")
    experts = debug.get("target_experts")
    if base is None or experts is None:
        return None
    if experts.ndim != 6 or experts.shape[2] != 4:
        raise PipelineError("Decision hard-route diagnostic expects four target-only experts")
    from .train import DEFAULT_INPUT_CONTRACT, decode_model_output

    contract = dict(DEFAULT_INPUT_CONTRACT)
    contract.update(dict(input_contract or {}))
    candidates = decode_model_output(
        base.unsqueeze(2) + experts,
        contract,
    )
    squared = (candidates - reference.unsqueeze(2)).square().mean(dim=3)
    winner = squared.argmin(dim=2, keepdim=True)
    best_hard = candidates.gather(
        2,
        winner.unsqueeze(3).expand(-1, -1, -1, 3, -1, -1),
    ).squeeze(2)
    return (best_hard - reference).square().mean(dim=(1, 2, 3, 4))


def _finite_mean(values: Iterable[float]) -> float:
    finite = [float(value) for value in values if math.isfinite(float(value))]
    return float(np.mean(finite)) if finite else float("nan")


def aggregate_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["model_id"]), str(row["denoiser"]), str(row["reuse"]))].append(row)
    output: list[dict[str, Any]] = []
    for (model_id, denoiser, reuse), group in sorted(grouped.items()):
        output.append(
            {
                "model_id": model_id,
                "denoiser": denoiser,
                "reuse": reuse,
                "samples": len(group),
                **{
                    metric: _finite_mean(
                        float(row.get(metric, float("nan"))) for row in group
                    )
                    for metric in METRICS
                },
                **{
                    metric: _finite_mean(float(row.get(metric, float("nan"))) for row in group)
                    for metric in DIAGNOSTICS
                },
            }
        )
    return output


def paired_bootstrap(
    rows: Sequence[Mapping[str, Any]],
    *,
    baseline: str,
    candidate: str,
    reuse: str,
    metric: str,
    replicates: int = 10_000,
    seed: int = 20260824,
) -> dict[str, Any]:
    """Paired bootstrap over scenes, after exact sample pairing."""

    if metric not in LOWER_IS_BETTER:
        raise PipelineError(f"unsupported bootstrap metric: {metric}")
    selected = [row for row in rows if str(row["reuse"]) == reuse]
    by_model = {
        name: {str(row["sample_id"]): row for row in selected if row["model_id"] == name}
        for name in (baseline, candidate)
    }
    keys = sorted(set(by_model[baseline]) & set(by_model[candidate]))
    if not keys:
        raise PipelineError(
            f"no paired samples for {baseline} vs {candidate}, reuse={reuse}"
        )
    by_scene: dict[str, list[float]] = defaultdict(list)
    for key in keys:
        base_row = by_model[baseline][key]
        candidate_row = by_model[candidate][key]
        base_value = float(base_row.get(metric, float("nan")))
        candidate_value = float(candidate_row.get(metric, float("nan")))
        if math.isfinite(base_value) and math.isfinite(candidate_value):
            by_scene[str(base_row["scene"])].append(candidate_value - base_value)
    scene_deltas = [float(np.mean(values)) for _, values in sorted(by_scene.items())]
    if not scene_deltas:
        raise PipelineError("paired metric contains no finite values")
    rng = random.Random(seed)
    bootstrap = []
    for _ in range(replicates):
        sample = [scene_deltas[rng.randrange(len(scene_deltas))] for _ in scene_deltas]
        bootstrap.append(float(np.mean(sample)))
    bootstrap.sort()
    low_index = int(0.025 * (replicates - 1))
    high_index = int(0.975 * (replicates - 1))
    mean_delta = float(np.mean(scene_deltas))
    improvement_probability = _finite_mean(
        1.0
        if (value < 0 if LOWER_IS_BETTER[metric] else value > 0)
        else 0.0
        for value in bootstrap
    )
    return {
        "baseline": baseline,
        "candidate": candidate,
        "reuse": reuse,
        "metric": metric,
        "paired_samples": len(keys),
        "scene_units": len(scene_deltas),
        "mean_delta_candidate_minus_baseline": mean_delta,
        "ci95": [bootstrap[low_index], bootstrap[high_index]],
        "improvement_probability": improvement_probability,
        "replicates": replicates,
        "seed": seed,
    }


def promotion_decisions(
    aggregates: Sequence[Mapping[str, Any]],
    comparisons: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    aggregate_index = {
        (str(row["model_id"]), str(row["reuse"])): row for row in aggregates
    }
    comparison_index = {
        (str(item["candidate"]), str(item["reuse"]), str(item["metric"])): item
        for item in comparisons
    }
    candidates = sorted(
        model_id
        for model_id, _ in aggregate_index
        if model_id not in {"mono", "no-denoise"}
    )
    decisions = []
    for candidate in sorted(set(candidates)):
        cells = []
        for reuse in ("off", "on"):
            base = aggregate_index.get(("mono", reuse))
            current = aggregate_index.get((candidate, reuse))
            mse_test = comparison_index.get((candidate, reuse, "mse"))
            if not base or not current or not mse_test:
                cells.append({"reuse": reuse, "status": "missing"})
                continue

            def ratio(metric: str) -> float:
                baseline_value = float(base[metric])
                candidate_value = float(current[metric])
                if not math.isfinite(baseline_value) or not math.isfinite(candidate_value):
                    return float("inf")
                if baseline_value == 0:
                    return 1.0 if candidate_value == 0 else float("inf")
                return candidate_value / baseline_value

            glossy_ratio = ratio("glossy_rmse")
            disocclusion_ratio = ratio("disocclusion_rmse")
            quality_95 = float(mse_test["ci95"][1]) < 0.0
            passed = (
                quality_95
                and glossy_ratio <= 1.02
                and disocclusion_ratio <= 1.02
            )
            cells.append(
                {
                    "reuse": reuse,
                    "status": "pass" if passed else "fail",
                    "mse_delta_ci95": mse_test["ci95"],
                    "glossy_rmse_ratio_to_mono": glossy_ratio,
                    "disocclusion_rmse_ratio_to_mono": disocclusion_ratio,
                    "subset_regression_limit": 1.02,
                }
            )
        decisions.append(
            {
                "model_id": candidate,
                "decision": (
                    "promote" if cells and all(cell["status"] == "pass" for cell in cells)
                    else "hold"
                ),
                "cells": cells,
            }
        )
    return decisions


def _markdown(
    aggregates: Sequence[Mapping[str, Any]],
    comparisons: Sequence[Mapping[str, Any]],
    promotions: Sequence[Mapping[str, Any]],
) -> str:
    lines = [
        "# Stereo OIDN evaluation",
        "",
        "The four-grid keeps renderer sample reuse and denoiser coupling as separate factors.",
        "",
        "| Reuse | Denoiser | Model | Samples | PSNR L/R | MS-SSIM | Edge RMSE | Disocc. RMSE | Glossy RMSE | Swap | Gate p95 | Best hard-route MSE* | VRAM MiB | ms/pair |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in aggregates:
        lines.append(
            "| {reuse} | {denoiser} | {model_id} | {samples} | "
            "{left_psnr:.3f}/{right_psnr:.3f} | {ms_ssim:.5f} | "
            "{depth_edge_rmse:.6g} | {disocclusion_rmse:.6g} | "
            "{glossy_rmse:.6g} | {swap_error:.6g} | {gate_p95:.4f} | "
            "{decision_best_hard_route_mse:.6g} | "
            "{peak_vram_mb:.1f} | {inference_ms:.3f} |".format(**row)
        )
    lines.extend(
        (
            "",
            "*Best hard route is a reference-only, per-pixel choice among the four target-eye expert candidates. A learned soft mixture can outperform every hard vertex, so this is not an upper bound; it is excluded from bootstrap and promotion decisions.",
        )
    )
    lines.extend(("", "## Paired scene bootstrap", ""))
    if not comparisons:
        lines.append("No baseline/candidate pairs were available.")
    else:
        lines.extend(
            (
                "| Reuse | Candidate | Metric | Delta | 95% CI | P(improves) |",
                "|---|---|---|---:|---:|---:|",
            )
        )
        for item in comparisons:
            lines.append(
                f"| {item['reuse']} | {item['candidate']} | {item['metric']} | "
                f"{item['mean_delta_candidate_minus_baseline']:.6g} | "
                f"[{item['ci95'][0]:.6g}, {item['ci95'][1]:.6g}] | "
                f"{item['improvement_probability']:.3f} |"
            )
    lines.extend(("", "## Promotion gates", ""))
    if not promotions:
        lines.append("No stereo candidate had a complete mono-paired grid.")
    else:
        lines.extend(("| Candidate | Decision |", "|---|---|"))
        for item in promotions:
            lines.append(f"| {item['model_id']} | {item['decision']} |")
        lines.extend(
            (
                "",
                "Promotion requires a scene-paired 95% MSE improvement and no more than 2% glossy or disocclusion RMSE regression in both reuse cells.",
            )
        )
    return "\n".join(lines) + "\n"


def validate_min_paired_scenes(
    comparisons: Sequence[Mapping[str, Any]],
    model_ids: Sequence[str],
    *,
    minimum: int,
) -> None:
    """Require enough scene units for every mono-vs-stereo reuse comparison."""

    if minimum < 0:
        raise PipelineError("min_paired_scenes cannot be negative")
    if minimum == 0:
        return
    mse_index = {
        (str(item["candidate"]), str(item["reuse"])): item
        for item in comparisons
        if str(item.get("metric")) == "mse"
    }
    failures = []
    for candidate in sorted(
        name for name in set(model_ids) if name not in {"mono", "no-denoise"}
    ):
        for reuse in ("off", "on"):
            comparison = mse_index.get((candidate, reuse))
            scenes = int(comparison.get("scene_units", 0)) if comparison else 0
            if scenes < minimum:
                failures.append(f"{candidate}/{reuse}={scenes}")
    if failures:
        raise PipelineError(
            "formal evaluation has too few paired scene units; requires at "
            f"least {minimum} for every model/reuse comparison: "
            + ", ".join(failures)
        )


def write_reports(
    rows: Sequence[Mapping[str, Any]],
    output_root: str | Path,
    *,
    bootstrap_replicates: int = 10_000,
    bootstrap_seed: int = 20260824,
    inputs: Mapping[str, Any] | None = None,
    repo: str | Path | None = None,
    require_four_grid: bool = False,
    min_paired_scenes: int = 0,
) -> Path:
    destination = Path(output_root).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    csv_path = destination / "metrics.csv"
    fieldnames = [
        "sample_id", "scene", "seed", "frame", "reuse", "denoiser",
        "model_id", *METRICS, *DIAGNOSTICS,
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name) for name in fieldnames})
    aggregates = aggregate_rows(rows)
    model_ids = sorted(set(str(row["model_id"]) for row in rows))
    four_grid: dict[str, dict[str, list[Mapping[str, Any]]]] = {
        reuse: {
            denoiser: [
                row for row in aggregates
                if row["reuse"] == reuse and row["denoiser"] == denoiser
            ]
            for denoiser in ("mono", "stereo")
        }
        for reuse in ("off", "on")
    }
    four_grid_complete = all(
        four_grid[reuse][denoiser]
        for reuse in ("off", "on")
        for denoiser in ("mono", "stereo")
    )
    if require_four_grid and not four_grid_complete:
        raise PipelineError(
            "formal evaluation requires all reuse off/on × mono/stereo cells"
        )

    comparisons: list[dict[str, Any]] = []
    if "mono" in model_ids:
        for candidate in (
            name for name in model_ids if name not in {"mono", "no-denoise"}
        ):
            for reuse in sorted({str(row["reuse"]) for row in rows}):
                for metric in BOOTSTRAP_METRICS:
                    try:
                        comparisons.append(
                            paired_bootstrap(
                                rows,
                                baseline="mono",
                                candidate=candidate,
                                reuse=reuse,
                                metric=metric,
                                replicates=bootstrap_replicates,
                                seed=bootstrap_seed,
                            )
                        )
                    except PipelineError:
                        pass
    validate_min_paired_scenes(
        comparisons,
        model_ids,
        minimum=min_paired_scenes,
    )
    single_view = (inputs or {}).get("view_contract") == "single-view"
    promotions = [] if single_view else promotion_decisions(aggregates, comparisons)
    report_path = destination / "report.md"
    report_path.write_text(
        _single_view_markdown(aggregates, comparisons) if single_view else _markdown(aggregates, comparisons, promotions),
        encoding="utf-8",
    )
    summary_path = destination / "summary.json"
    write_manifest(
        summary_path,
        {
            "schema": EVALUATION_SCHEMA,
            "inputs": dict(inputs or {}),
            "rows": len(rows),
            "aggregates": aggregates,
            "four_grid": four_grid,
            "four_grid_complete": four_grid_complete,
            "min_paired_scenes": min_paired_scenes,
            "paired_bootstrap": comparisons,
            "promotion_decisions": promotions,
            "hard_route_diagnostic": {
                "decision_only": True,
                "target_reference_used": True,
                "candidate_count": 4,
                "upper_bound_on_soft_mixture": False,
                "excluded_from_bootstrap_and_promotion": True,
            },
            "artifacts": {
                "csv": file_record(csv_path, relative_to=destination),
                "markdown": file_record(report_path, relative_to=destination),
            },
            "provenance": provenance(repo),
        },
    )
    return summary_path


def _single_view_markdown(aggregates, comparisons) -> str:
    lines = [
        "# Residual Experts OIDN single-view evaluation", "",
        "PSNR uses linear HDR reference peak max(1, max(abs(reference))); MS-SSIM is the existing PU2-domain global multiscale diagnostic (not the windowed training loss).",
        "Timing is measured per image with debug output enabled. These diagnostics are not a deployment benchmark.", "",
        "| Model | Samples | MSE | PSNR | MS-SSIM | ms/image | VRAM MiB |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in aggregates:
        lines.append(
            "| {model_id} | {samples} | {mse:.6g} | {psnr:.3f} | {ms_ssim:.5f} | {inference_ms:.3f} | {peak_vram_mb:.1f} |".format(**row)
        )
    lines.extend(["", "## Paired scene bootstrap against mono", "",
                  "| Candidate | Metric | Delta | 95% CI | Scene units |",
                  "|---|---|---:|---|---:|"])
    for item in comparisons:
        lines.append(
            f"| {item['candidate']} | {item['metric']} | {item['mean_delta_candidate_minus_baseline']:.6g} | {item['ci95']} | {item['scene_units']} |"
        )
    lines.extend(["", "No stereo promotion decision applies. Smoke/overfit metrics do not establish held-out quality gains.", ""])
    return "\n".join(lines)


def evaluate_models(
    config_path: str | Path,
    *,
    dataset_manifest: str | Path | None = None,
    output_root: str | Path | None = None,
    checkpoint: str | Path | Sequence[str | Path] | None = None,
    model_id: str | None = None,
    device: str | None = None,
    repo: str | Path | None = None,
) -> Path:
    config_source = Path(config_path).resolve()
    config = read_json(config_source)
    evaluation = dict(config.get("evaluation", config))
    dataset_path = Path(
        dataset_manifest or evaluation.get("dataset_manifest", "")
    ).resolve()
    destination = Path(output_root or evaluation.get("output_root", "evaluation")).resolve()
    specifications = list(evaluation.get("checkpoints", []))
    overrides = parse_checkpoint_overrides(checkpoint, model_id)
    if overrides is not None:
        specifications = overrides
    if not specifications:
        raise PipelineError("evaluation needs at least one checkpoint")
    require_four_grid = bool(evaluation.get("require_four_grid", False))
    min_paired_scenes = int(
        evaluation.get("min_paired_scenes", 3 if require_four_grid else 0)
    )
    if require_four_grid and min_paired_scenes < 3:
        raise PipelineError(
            "formal evaluation requires min_paired_scenes >= 3"
        )
    verify_hashes = evaluation.get("verify_hashes", True)
    if not isinstance(verify_hashes, bool):
        raise PipelineError("evaluation verify_hashes must be a JSON boolean")
    if require_four_grid and not verify_hashes:
        raise PipelineError(
            "formal evaluation requires verify_hashes=true; dataset archive "
            "authentication cannot be disabled"
        )
    split = str(evaluation.get("split", "test"))
    if require_four_grid and split != "test":
        raise PipelineError("formal evaluation requires split='test'")
    dataset_verification = (
        verify_dataset_archives(dataset_path, splits=(split,))
        if verify_hashes
        else {
            "status": "skipped_by_explicit_nonformal_configuration",
            "splits": [split],
        }
    )
    dataset_record = file_record(dataset_path)
    dataset_manifest_value = read_manifest(dataset_path, DATASET_SCHEMA)
    single_view_data = dataset_manifest_value.get("view_contract") == "single-view"
    if single_view_data and (require_four_grid or min_paired_scenes > 0):
        raise PipelineError("single-view evaluation requires require_four_grid=false and min_paired_scenes=0")
    archive_layout = _evaluation_archive_layout(
        dataset_path, dataset_manifest_value, split=split
    )
    try:
        import torch
        from torch.utils.data import DataLoader
    except ImportError as error:
        raise PipelineError("PyTorch is required for evaluation") from error
    selected_device = torch.device(
        device or evaluation.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    loader_options = _evaluation_loader_options(evaluation, selected_device)

    def evaluation_loader(fields: DatasetFields) -> tuple[Any, Any]:
        dataset = StereoDataset(
            dataset_path,
            split=split,
            # The parent process authenticated each unique archive once above.
            verify_hashes=False,
            fields=fields,
        )
        return dataset, DataLoader(dataset, **loader_options)

    rows: list[dict[str, Any]] = []
    checkpoint_records: list[dict[str, Any]] = []
    resolved_checkpoints: list[dict[str, Any]] = []
    for specification in specifications:
        path = Path(str(specification["path"])).resolve()
        state, metadata = load_checkpoint(path)
        requested_model = specification.get("model_id")
        selected_model = resolve_checkpoint_model_id(
            str(requested_model) if requested_model is not None else None,
            metadata,
            operation="evaluation",
        )
        if (
            require_four_grid
            and metadata.get("dataset_manifest_sha256")
            != dataset_record["sha256"]
        ):
            raise PipelineError(
                "formal evaluation checkpoint dataset mismatch for "
                f"{selected_model}: metadata records "
                f"{metadata.get('dataset_manifest_sha256')!r}, current "
                f"dataset is {dataset_record['sha256']!r}"
            )
        checkpoint_record = {
            "model_id": selected_model,
            "checkpoint": file_record(path),
        }
        checkpoint_records.append(checkpoint_record)
        resolved_checkpoints.append(
            {
                "path": path,
                "state": state,
                "metadata": metadata,
                "model_id": selected_model,
                "input_contract": metadata.get("input_contract"),
                "checkpoint_record": checkpoint_record,
            }
        )
    if require_four_grid:
        _validate_formal_checkpoint_ids(
            [str(item["model_id"]) for item in resolved_checkpoints]
        )

    for item in resolved_checkpoints:
        selected_model = str(item["model_id"])
        initialization = _checkpoint_initialization_record(
            item["metadata"],
            selected_model,
            required=require_four_grid,
        )
        item["initialization"] = initialization
        checkpoint_record = item["checkpoint_record"]
        assert isinstance(checkpoint_record, dict)
        if initialization is not None:
            checkpoint_record["initialization"] = initialization
    official_initialization = (
        _formal_initialization_identity(resolved_checkpoints)
        if require_four_grid
        else None
    )

    no_denoise_fields = resolve_evaluation_dataset_fields(
        dataset_path,
        dataset_manifest_value,
        None,
        split=split,
        archive_layout=archive_layout,
    )
    for item in resolved_checkpoints:
        selected_model = str(item["model_id"])
        validate_dataset_for_model(
            dataset_path,
            selected_model,
            splits=(split,),
            archives_authenticated=verify_hashes,
        )
        item["fields"] = resolve_evaluation_dataset_fields(
            dataset_path,
            dataset_manifest_value,
            selected_model,
            split=split,
            archive_layout=archive_layout,
        )

    dataset_projection: list[dict[str, Any]] = []
    if bool(evaluation.get("include_no_denoise", True)):
        dataset_projection.append(
            _dataset_projection_record(None, no_denoise_fields)
        )
        dataset, loader = evaluation_loader(no_denoise_fields)
        for batch in loader:
            predictions = np.asarray(batch["color"], dtype=np.float32)
            targets = np.asarray(batch["target"], dtype=np.float32)
            geometry_arrays = _metric_geometry_arrays(batch)
            for index in range(predictions.shape[0]):
                metrics = sample_metrics(
                    predictions[index],
                    targets[index],
                    {name: value[index] for name, value in geometry_arrays.items()},
                )
                rows.append(
                    {
                        "sample_id": batch["sample_id"][index],
                        "scene": batch["scene"][index],
                        "seed": batch["seed"][index],
                        "frame": batch["frame"][index],
                        "reuse": batch["reuse"][index],
                        "denoiser": "none",
                        "model_id": "no-denoise",
                        **metrics,
                        "swap_error": 0.0,
                        "gate_mean": float("nan"),
                        "gate_p95": float("nan"),
                        "gate_open_fraction": float("nan"),
                        "peak_vram_mb": 0.0,
                        "inference_ms": 0.0,
                    }
                )
        del loader, dataset
    for resolved in resolved_checkpoints:
        # Keep all metadata-resolved identities available for formal preflight,
        # then release each CPU checkpoint payload as soon as it is installed.
        state = resolved.pop("state")
        input_contract = resolved["input_contract"]
        selected_model = str(resolved["model_id"])
        fields = resolved["fields"]
        assert isinstance(fields, DatasetFields)
        model, model_config = build_model(selected_model)
        validate_checkpoint_model_config(
            selected_model,
            resolved["metadata"],
            model_config,
            operation="evaluation",
        )
        model.load_state_dict(state, strict=True)
        model.to(selected_device).eval()
        dataset_projection.append(
            _dataset_projection_record(selected_model, fields)
        )
        dataset, loader = evaluation_loader(fields)
        with torch.no_grad():
            for batch in loader:
                value, geometry, hard_route_target = _evaluation_model_tensors(
                    batch, selected_model, selected_device, input_contract
                )
                if selected_device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(selected_device)
                    torch.cuda.synchronize(selected_device)
                started = time.perf_counter()
                prediction, debug = forward_model(
                    model,
                    selected_model,
                    value,
                    geometry,
                    return_debug=True,
                    input_contract=input_contract,
                )
                if selected_device.type == "cuda":
                    torch.cuda.synchronize(selected_device)
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                swapped_prediction = None
                if value.ndim == 5:
                    swapped_prediction = forward_model(
                        model,
                        selected_model,
                        value.flip(1),
                        geometry.swapped(),
                        return_debug=False,
                        input_contract=input_contract,
                    )
                if selected_device.type == "cuda":
                    torch.cuda.synchronize(selected_device)
                predictions = prediction.detach().cpu().numpy()
                hard_route = (
                    decision_best_hard_route(
                        debug, hard_route_target, input_contract
                    )
                    if "decision" in model_components(selected_model)
                    else None
                )
                hard_route_values = (
                    hard_route.detach().cpu().numpy()
                    if hard_route is not None else np.full(predictions.shape[0], np.nan)
                )
                swap_errors = (
                    (swapped_prediction - prediction.flip(1)).abs()
                    .mean(dim=(1, 2, 3, 4)).detach().cpu().numpy()
                    if swapped_prediction is not None
                    else np.full(predictions.shape[0], np.nan)
                )
                targets = np.asarray(batch["target"], dtype=np.float32)
                per_pair_ms = elapsed_ms / predictions.shape[0]
                gate = gate_statistics(debug)
                peak_vram_mb = (
                    float(torch.cuda.max_memory_allocated(selected_device)) / (1024.0**2)
                    if selected_device.type == "cuda" else 0.0
                )
                geometry_arrays = _metric_geometry_arrays(batch)
                for index in range(predictions.shape[0]):
                    metrics = sample_metrics(
                        predictions[index],
                        targets[index],
                        {name: value[index] for name, value in geometry_arrays.items()},
                    )
                    rows.append(
                        {
                            "sample_id": batch["sample_id"][index],
                            "scene": batch["scene"][index],
                            "seed": batch["seed"][index],
                            "frame": batch["frame"][index],
                            "reuse": batch["reuse"][index],
                            "denoiser": "mono" if selected_model == "mono" or is_single_view_model(selected_model) else "stereo",
                            "model_id": selected_model,
                            **metrics,
                            "swap_error": float(swap_errors[index]),
                            **gate,
                            "peak_vram_mb": peak_vram_mb,
                            "inference_ms": per_pair_ms,
                            "decision_best_hard_route_mse": float(
                                hard_route_values[index]
                            ),
                            "decision_best_hard_route_delta_mse": float(
                                metrics["mse"] - hard_route_values[index]
                            ),
                        }
                    )
        del loader, dataset, model
    return write_reports(
        rows,
        destination,
        bootstrap_replicates=int(evaluation.get("bootstrap_replicates", 10_000)),
        bootstrap_seed=int(evaluation.get("bootstrap_seed", 20260824)),
        inputs={
            "config": file_record(config_source),
            "dataset": dataset_record,
            "dataset_verification": dataset_verification,
            "dataset_projection": dataset_projection,
            "device": str(selected_device),
            "checkpoints": checkpoint_records,
            "official_initialization": official_initialization,
            "view_contract": "single-view" if single_view_data else "stereo-pair",
        },
        repo=repo,
        require_four_grid=require_four_grid,
        min_paired_scenes=min_paired_scenes,
    )


__all__ = [
    "aggregate_rows",
    "decision_best_hard_route",
    "evaluation_dataset_fields",
    "evaluate_models",
    "gate_statistics",
    "ms_ssim_numpy",
    "paired_bootstrap",
    "parse_checkpoint_overrides",
    "promotion_decisions",
    "resolve_evaluation_dataset_fields",
    "sample_metrics",
    "validate_min_paired_scenes",
    "warp_numpy",
    "write_reports",
]
