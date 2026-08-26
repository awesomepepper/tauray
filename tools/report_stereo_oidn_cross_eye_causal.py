"""Run and report the Kitchen seven-model cross-eye causal interventions."""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import shutil
import site
import subprocess
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

try:
    from PIL import Image, ImageDraw, ImageFont
except ModuleNotFoundError:
    site.addsitedir(str(Path(sys.base_prefix) / "Lib" / "site-packages"))
    from PIL import Image, ImageDraw, ImageFont

from stereo_oidn import model_components
from stereo_oidn.dataset import (
    DatasetFields,
    StereoDataset,
    stereo_collate_torch,
)
from stereo_oidn.evaluate import (
    METRIC_GEOMETRY_FIELDS,
    MODEL_GEOMETRY_FIELDS,
    _evaluation_model_tensors,
    ms_ssim_numpy,
    sample_metrics,
)
from stereo_oidn.geometry import GeometryBundle
from stereo_oidn.io import load_checkpoint
from stereo_oidn.losses import pu_encode
from stereo_oidn.train import build_model, forward_model


SEVEN_MODELS = (
    "decision",
    "adapter-h4",
    "centered-h8-h16-splat",
    "decision-adapter-h4",
    "decision-centered-h8-h16-splat",
    "adapter-h4-centered-h8-h16-splat",
    "decision-adapter-h4-centered-h8-h16-splat",
)
COMBINATION_MODELS = SEVEN_MODELS[3:]
SEEDS = (20260825, 20260826, 20260827)
MODES = ("full-stereo", "target-only-control")
SCENE_ORDER = ("kitchen-center", "kitchen-left", "kitchen-right")
EYES = ("left", "right")
REUSES = ("off", "on")
QUALITY_LEVELS = (0.0, 0.25, 0.5, 0.75, 1.0)
ROUTING_FIELDS = {
    "decision": ("target_to_source_grid", "target_to_source_mask"),
    "adapter": ("target_to_source_grid", "target_to_source_mask"),
    "centered": (
        "eye_to_center_splat",
        "eye_to_center_splat_mask",
        "center_to_eye_grid",
        "center_to_eye_mask",
    ),
}
COMPONENT_LABELS = {
    "decision": "A",
    "adapter": "B",
    "centered": "C",
}
DEFAULT_ROOT = Path(
    r"G:\stereo-oidn-kitchen-720p-seven-model-cross-eye-causal"
)
DEFAULT_SOURCE = Path(
    r"G:\stereo-oidn-kitchen-720p-official-finetune-overfit"
)
DEFAULT_LEGACY = Path(
    r"G:\stereo-oidn-kitchen-720p-seven-model-overfit"
)
DEFAULT_DATASET = Path(
    r"G:\stereo-oidn-kitchen-720p-overfit\dataset\dataset_manifest.json"
)
EXPOSURE = 1.0561335242076801
INTERVENTION_PART_SCHEMA = "tauray.stereo-oidn.causal-intervention-part.v2"
COMPATIBLE_INTERVENTION_ANALYSIS_SHA256 = frozenset(
    {
        # Numerically identical v2 implementation before debug compaction. It
        # retained unused GPU diagnostic tensors and could page ABC at 720p.
        "8417710c94e9674181753dcc591a38381aef35ac818f72e48bb0955067f43bd2",
        # Numerically identical compact-debug implementation before the
        # center-sample visual payload added full-resolution gate/mask maps.
        "5a89617bf14976cec9fd72e0741895506214286b03399ef7cb1d2f5ab3e068d4",
    }
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def file_record(path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": sha256(path),
    }


def _json_scalar(value: Any) -> Any:
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, default=_json_scalar)
        + "\n",
        encoding="utf-8",
    )


def write_json_atomic(path: Path, value: Mapping[str, Any]) -> None:
    temporary = path.with_name(f"{path.name}.tmp")
    write_json(temporary, value)
    temporary.replace(path)


def save_npz_atomic(path: Path, values: Mapping[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **values)
    temporary.replace(path)


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise RuntimeError(f"cannot write empty CSV: {path}")
    fields: list[str] = []
    for row in rows:
        for name in row:
            if name not in fields:
                fields.append(str(name))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def target_modes(model_id: str) -> dict[str, str]:
    return {component: "target-only" for component in model_components(model_id)}


def stereo_modes(model_id: str) -> dict[str, str]:
    return {component: "stereo" for component in model_components(model_id)}


def checkpoint_path(
    root: Path,
    legacy: Path,
    model_id: str,
    *,
    seed: int | None = None,
    mode: str | None = None,
) -> Path:
    if seed is None:
        return legacy / "training" / model_id / "best.safetensors"
    if mode is None:
        raise ValueError("paired checkpoint requires a mode")
    return (
        root
        / "training"
        / f"seed-{seed}"
        / mode
        / model_id
        / "best.safetensors"
    )


class SampleCache:
    """Small LRU around authenticated dataset reads.

    Three entries cover one current sample plus both cyclic donors without
    retaining all duplicated reuse geometry in RAM.
    """

    def __init__(self, dataset: StereoDataset, records: Sequence[Mapping[str, Any]]):
        self.dataset = dataset
        self.records = list(records)
        self.index = {
            (str(record["scene"]), str(record["reuse"])): position
            for position, record in enumerate(self.records)
        }
        self.cache: OrderedDict[int, Mapping[str, Any]] = OrderedDict()

    def get(self, index: int) -> Mapping[str, Any]:
        if index in self.cache:
            self.cache.move_to_end(index)
            return self.cache[index]
        value = self.dataset[index]
        self.cache[index] = value
        while len(self.cache) > 3:
            self.cache.popitem(last=False)
        return value

    def by_key(self, scene: str, reuse: str) -> Mapping[str, Any]:
        return self.get(self.index[(scene, reuse)])


def dataset_for_model(
    dataset_manifest: Path, model_id: str
) -> tuple[SampleCache, list[Mapping[str, Any]]]:
    manifest = json.loads(dataset_manifest.read_text(encoding="utf-8"))
    records = list(manifest["samples"])
    fields = DatasetFields(
        static=frozenset({"target"}),
        geometry=causal_geometry_fields(model_id),
        sample=frozenset({"color", "albedo", "normal", "material"}),
    )
    dataset = StereoDataset(
        dataset_manifest,
        split="train",
        verify_hashes=False,
        fields=fields,
    )
    return SampleCache(dataset, records), records


def causal_geometry_fields(model_id: str) -> frozenset[str]:
    return frozenset(MODEL_GEOMETRY_FIELDS[model_id] | METRIC_GEOMETRY_FIELDS)


def collate(sample: Mapping[str, Any]) -> Mapping[str, Any]:
    return stereo_collate_torch([sample])


def tensors_for_sample(
    sample: Mapping[str, Any],
    model_id: str,
    device: torch.device,
    input_contract: Mapping[str, Any] | None,
) -> tuple[torch.Tensor, GeometryBundle, np.ndarray, dict[str, np.ndarray]]:
    batch = collate(sample)
    value, geometry, _ = _evaluation_model_tensors(
        batch, model_id, device, input_contract
    )
    target = np.asarray(batch["target"], dtype=np.float32)[0]
    metric_geometry = {
        name: np.asarray(batch[name], dtype=np.float32)[0]
        for name in ("target_to_source_grid", "target_to_source_mask", "depth", "material")
        if name in batch
    }
    return value, geometry, target, metric_geometry


def load_model(
    path: Path, model_id: str, device: torch.device
) -> tuple[torch.nn.Module, Mapping[str, Any]]:
    state, metadata = load_checkpoint(path)
    if metadata.get("model_id") != model_id:
        raise RuntimeError(f"checkpoint model mismatch: {path}")
    model, _ = build_model(model_id)
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return model, metadata


def _masked_rmse(error: np.ndarray, mask: np.ndarray | None) -> float:
    if mask is None:
        return float("nan")
    selected = np.asarray(mask, dtype=bool)
    if selected.ndim == 3 and selected.shape[0] == 1:
        selected = selected[0]
    values = error[:, selected]
    return float(np.sqrt(np.mean(values * values))) if values.size else float("nan")


def eye_metrics(
    prediction: np.ndarray,
    target: np.ndarray,
    geometry: Mapping[str, np.ndarray],
    target_eye: int,
    *,
    structural: bool = True,
) -> dict[str, float]:
    error = prediction.astype(np.float64) - target.astype(np.float64)
    mse = float(np.mean(error * error))
    mae = float(np.mean(np.abs(error)))
    peak = max(1.0, float(np.max(np.abs(target))))
    depth_edge = None
    if "depth" in geometry:
        depth = geometry["depth"][target_eye, 0]
        dx = np.zeros_like(depth)
        dy = np.zeros_like(depth)
        dx[:, 1:] = np.abs(depth[:, 1:] - depth[:, :-1])
        dy[1:, :] = np.abs(depth[1:, :] - depth[:-1, :])
        gradient = np.maximum(dx, dy)
        finite = gradient[np.isfinite(gradient) & (gradient > 0)]
        threshold = (
            max(1.0e-4, float(np.percentile(finite, 75)))
            if finite.size
            else float("inf")
        )
        depth_edge = gradient >= threshold
    disocclusion = None
    if "target_to_source_mask" in geometry:
        disocclusion = geometry["target_to_source_mask"][target_eye, 0] <= 0
    glossy = None
    if "material" in geometry:
        material = geometry["material"][target_eye]
        glossy = (material[1] <= 0.25) | (material[0] >= 0.50)
    return {
        "mse": mse,
        "mae": mae,
        "psnr": math.inf if mse == 0 else 10.0 * math.log10(peak * peak / mse),
        "ms_ssim": (
            float(ms_ssim_numpy(prediction, target))
            if structural and mse != 0
            else (1.0 if mse == 0 else float("nan"))
        ),
        "depth_edge_rmse": _masked_rmse(error, depth_edge),
        "disocclusion_rmse": _masked_rmse(error, disocclusion),
        "glossy_rmse": _masked_rmse(error, glossy),
    }


def debug_metrics(
    debug: Mapping[str, Any] | None, target_eye: int
) -> dict[str, float]:
    if not isinstance(debug, Mapping):
        return {
            "gate_mean": float("nan"),
            "gate_p95": float("nan"),
            "valid_coverage": float("nan"),
        }
    gate = debug.get("gate")
    valid = debug.get("valid_mask")
    gate_value = (
        gate[0, target_eye].detach().float().cpu().numpy()
        if torch.is_tensor(gate)
        else None
    )
    valid_value = (
        valid[0, target_eye].detach().float().cpu().numpy()
        if torch.is_tensor(valid)
        else None
    )
    return {
        "gate_mean": float(np.mean(gate_value)) if gate_value is not None else float("nan"),
        "gate_p95": float(np.percentile(gate_value, 95)) if gate_value is not None else float("nan"),
        "valid_coverage": float(np.mean(valid_value > 0)) if valid_value is not None else float("nan"),
    }


def compact_debug(
    debug: Mapping[str, Any] | None,
) -> Mapping[str, Any] | None:
    if not isinstance(debug, Mapping):
        return None
    compact: dict[str, Any] = {}
    for name in ("gate", "valid_mask"):
        value = debug.get(name)
        if torch.is_tensor(value):
            compact[name] = value.detach().float().cpu()
        elif isinstance(value, np.ndarray):
            compact[name] = np.asarray(value, dtype=np.float32).copy()
    return compact


def forward(
    model: torch.nn.Module,
    model_id: str,
    value: torch.Tensor,
    geometry: GeometryBundle,
    metadata: Mapping[str, Any],
    *,
    cross_eye_modes: Mapping[str, str] | None = None,
    branch_enable_overrides: Mapping[str, float] | None = None,
    return_debug: bool = True,
) -> tuple[np.ndarray, Mapping[str, Any] | None]:
    result = forward_model(
        model,
        model_id,
        value,
        geometry,
        return_debug=return_debug,
        input_contract=metadata.get("input_contract"),
        cross_eye_modes=cross_eye_modes,
        branch_enable_overrides=branch_enable_overrides,
    )
    if return_debug:
        output, debug = result
    else:
        output, debug = result, None
    return output.detach().float().cpu().numpy()[0], compact_debug(debug)


def altered_geometry(
    current: GeometryBundle,
    donor: GeometryBundle,
    model_id: str,
) -> GeometryBundle:
    result = current.clone()
    fields: list[str] = []
    for component in model_components(model_id):
        fields.extend(ROUTING_FIELDS[component])
    for name in dict.fromkeys(fields):
        value = getattr(donor, name, None)
        if value is not None:
            setattr(result, name, value.clone())
    return result


def donor_scenes(scene: str) -> tuple[str, str]:
    index = SCENE_ORDER.index(scene)
    return (
        SCENE_ORDER[(index + 1) % len(SCENE_ORDER)],
        SCENE_ORDER[(index - 1) % len(SCENE_ORDER)],
    )


def output_delta_metrics(
    changed: np.ndarray, baseline: np.ndarray
) -> dict[str, float]:
    difference = changed.astype(np.float64) - baseline.astype(np.float64)
    rmse = float(np.sqrt(np.mean(difference * difference)))
    base_rms = float(np.sqrt(np.mean(baseline.astype(np.float64) ** 2)))
    return {
        "output_mean_abs": float(np.mean(np.abs(difference))),
        "output_rmse": rmse,
        "output_max_abs": float(np.max(np.abs(difference))),
        "output_relative_rmse": rmse / max(base_rms, 1.0e-12),
    }


def intervention_row(
    *,
    model_id: str,
    record: Mapping[str, Any],
    target_eye: int,
    condition: str,
    prediction: np.ndarray,
    baseline: np.ndarray,
    target: np.ndarray,
    geometry: Mapping[str, np.ndarray],
    debug: Mapping[str, Any] | None,
    structural: bool = True,
    **labels: Any,
) -> dict[str, Any]:
    return {
        "model_id": model_id,
        "sample_id": str(record["id"]),
        "scene": str(record["scene"]),
        "reuse": str(record["reuse"]),
        "target_eye": EYES[target_eye],
        "condition": condition,
        **labels,
        **eye_metrics(
            prediction,
            target[target_eye],
            geometry,
            target_eye,
            structural=structural,
        ),
        **debug_metrics(debug, target_eye),
        **output_delta_metrics(prediction, baseline),
    }


def intervention_part_paths(
    root: Path,
    model_id: str,
    sample_id: str,
) -> tuple[Path, Path]:
    directory = root / "evaluation" / "intervention-parts" / model_id
    return directory / f"{sample_id}.json", directory / f"{sample_id}.npz"


def intervention_visual_keys(
    model_id: str,
    record: Mapping[str, Any],
) -> frozenset[str]:
    if str(record["scene"]) != "kitchen-center":
        return frozenset()
    prefix = f"{model_id}|{record['reuse']}"
    return frozenset(
        f"{prefix}|{condition}"
        for condition in (
            "correct",
            "target-only",
            "content-shuffle",
            "geometry-shuffle",
            "gate",
            "valid-mask",
            "reference",
        )
    )


def load_intervention_part(
    json_path: Path,
    npz_path: Path,
    *,
    model_id: str,
    sample_id: str,
    checkpoint_sha256: str,
    dataset_sha256: str,
    analysis_sha256: str,
    expected_rows: int,
    expected_visual_keys: frozenset[str],
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray], str] | None:
    if not json_path.is_file():
        return None
    try:
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        rows = list(payload["rows"])
        visual_keys = list(payload.get("visual_keys", []))
        payload_analysis_sha256 = str(payload.get("analysis_sha256", ""))
        if (
            payload.get("schema") != INTERVENTION_PART_SCHEMA
            or payload.get("status") != "complete"
            or payload.get("model_id") != model_id
            or payload.get("sample_id") != sample_id
            or payload.get("checkpoint_sha256") != checkpoint_sha256
            or payload.get("dataset_sha256") != dataset_sha256
            or (
                payload_analysis_sha256 != analysis_sha256
                and payload_analysis_sha256
                not in COMPATIBLE_INTERVENTION_ANALYSIS_SHA256
            )
            or int(payload.get("row_count", -1)) != expected_rows
            or len(rows) != expected_rows
            or set(visual_keys) != set(expected_visual_keys)
        ):
            return None
        visuals: dict[str, np.ndarray] = {}
        if visual_keys:
            archive = dict(payload["visual_archive"])
            if (
                not npz_path.is_file()
                or Path(str(archive["path"])) != npz_path
                or str(archive["sha256"]) != sha256(npz_path)
            ):
                return None
            with np.load(npz_path, allow_pickle=False) as values:
                if set(values.files) != set(visual_keys):
                    return None
                visuals = {name: values[name].copy() for name in visual_keys}
        return rows, visuals, payload_analysis_sha256
    except (KeyError, OSError, TypeError, ValueError, json.JSONDecodeError):
        return None


def write_intervention_part(
    json_path: Path,
    npz_path: Path,
    *,
    model_id: str,
    sample_id: str,
    checkpoint_sha256: str,
    dataset_sha256: str,
    analysis_sha256: str,
    rows: Sequence[Mapping[str, Any]],
    visuals: Mapping[str, np.ndarray],
) -> None:
    visual_archive = None
    if visuals:
        save_npz_atomic(npz_path, visuals)
        visual_archive = file_record(npz_path)
    write_json_atomic(
        json_path,
        {
            "schema": INTERVENTION_PART_SCHEMA,
            "status": "complete",
            "model_id": model_id,
            "sample_id": sample_id,
            "checkpoint_sha256": checkpoint_sha256,
            "dataset_sha256": dataset_sha256,
            "analysis_sha256": analysis_sha256,
            "row_count": len(rows),
            "rows": list(rows),
            "visual_archive": visual_archive,
            "visual_keys": sorted(visuals),
        },
    )


def _dilate_support(value: torch.Tensor, radius: int) -> torch.Tensor:
    kernel = 2 * radius + 1
    horizontal = F.max_pool2d(
        value,
        kernel_size=(1, kernel),
        stride=1,
        padding=(0, radius),
    )
    return F.max_pool2d(
        horizontal,
        kernel_size=(kernel, 1),
        stride=1,
        padding=(radius, 0),
    )


def debug_visual_array(
    debug: Mapping[str, Any] | None,
    name: str,
) -> np.ndarray:
    if not isinstance(debug, Mapping) or name not in debug:
        raise RuntimeError(f"missing {name!r} debug map for causal visual")
    value = debug[name]
    if torch.is_tensor(value):
        array = value.detach().float().cpu().numpy()
    else:
        array = np.asarray(value, dtype=np.float32)
    if array.ndim != 5 or array.shape[0] != 1 or array.shape[1:3] != (2, 1):
        raise RuntimeError(
            f"unexpected {name!r} debug shape for causal visual: {array.shape}"
        )
    return array[0].astype(np.float16)


def _patch_support(
    geometry: Mapping[str, np.ndarray],
    target_eye: int,
    tile_y: int,
    tile_x: int,
    height: int,
    width: int,
) -> np.ndarray:
    grid = geometry["target_to_source_grid"][target_eye]
    source_x = ((grid[..., 0] + 1.0) * width - 1.0) * 0.5
    source_y = ((grid[..., 1] + 1.0) * height - 1.0) * 0.5
    x0, x1 = tile_x * width // 4, (tile_x + 1) * width // 4
    y0, y1 = tile_y * height // 4, (tile_y + 1) * height // 4
    support = (
        np.isfinite(source_x)
        & np.isfinite(source_y)
        & (source_x >= x0)
        & (source_x < x1)
        & (source_y >= y0)
        & (source_y < y1)
    )
    if "target_to_source_mask" in geometry:
        support &= geometry["target_to_source_mask"][target_eye, 0] > 0
    tensor = torch.from_numpy(support.astype(np.float32))[None, None]
    dilated = _dilate_support(tensor, radius=64)
    return dilated[0, 0].numpy() > 0


def run_legacy_interventions(
    root: Path,
    legacy: Path,
    dataset_manifest: Path,
    *,
    device_name: str = "cuda",
) -> Path:
    device = torch.device(device_name)
    rows: list[dict[str, Any]] = []
    visual_predictions: dict[str, np.ndarray] = {}
    used_analysis_sha256: set[str] = set()
    dataset_sha256 = sha256(dataset_manifest)
    analysis_sha256 = sha256(Path(__file__).resolve())
    for model_id in SEVEN_MODELS:
        selected_checkpoint = checkpoint_path(root, legacy, model_id)
        checkpoint_sha256 = sha256(selected_checkpoint)
        model, metadata = load_model(
            selected_checkpoint, model_id, device
        )
        cache, records = dataset_for_model(dataset_manifest, model_id)
        expected_rows = 70 if "centered" in model_components(model_id) else 68
        for index, record in enumerate(records):
            sample_id = str(record["id"])
            part_json, part_npz = intervention_part_paths(
                root, model_id, sample_id
            )
            cached = load_intervention_part(
                part_json,
                part_npz,
                model_id=model_id,
                sample_id=sample_id,
                checkpoint_sha256=checkpoint_sha256,
                dataset_sha256=dataset_sha256,
                analysis_sha256=analysis_sha256,
                expected_rows=expected_rows,
                expected_visual_keys=intervention_visual_keys(
                    model_id, record
                ),
            )
            if cached is not None:
                cached_rows, cached_visuals, cached_analysis_sha256 = cached
                rows.extend(cached_rows)
                visual_predictions.update(cached_visuals)
                used_analysis_sha256.add(cached_analysis_sha256)
                print(f"INTERVENTIONS CACHED {model_id} {sample_id}", flush=True)
                continue
            row_start = len(rows)
            sample_visuals: dict[str, np.ndarray] = {}
            current = cache.get(index)
            value, geometry, target, metric_geometry = tensors_for_sample(
                current, model_id, device, metadata.get("input_contract")
            )
            with torch.inference_mode():
                baseline_pair, baseline_debug = forward(
                    model,
                    model_id,
                    value,
                    geometry,
                    metadata,
                    cross_eye_modes=stereo_modes(model_id),
                )
                target_pair, target_debug = forward(
                    model,
                    model_id,
                    value,
                    geometry,
                    metadata,
                    cross_eye_modes=target_modes(model_id),
                )
            for target_eye in range(2):
                rows.append(
                    intervention_row(
                        model_id=model_id,
                        record=record,
                        target_eye=target_eye,
                        condition="correct-stereo",
                        prediction=baseline_pair[target_eye],
                        baseline=baseline_pair[target_eye],
                        target=target,
                        geometry=metric_geometry,
                        debug=baseline_debug,
                    )
                )
                rows.append(
                    intervention_row(
                        model_id=model_id,
                        record=record,
                        target_eye=target_eye,
                        condition="target-only",
                        prediction=target_pair[target_eye],
                        baseline=baseline_pair[target_eye],
                        target=target,
                        geometry=metric_geometry,
                        debug=target_debug,
                    )
                )
                changed_value = value.clone()
                changed_value[:, 1 - target_eye].zero_()
                with torch.inference_mode():
                    changed_pair, changed_debug = forward(
                        model,
                        model_id,
                        changed_value,
                        geometry,
                        metadata,
                        cross_eye_modes=stereo_modes(model_id),
                    )
                rows.append(
                    intervention_row(
                        model_id=model_id,
                        record=record,
                        target_eye=target_eye,
                        condition="source-zero",
                        prediction=changed_pair[target_eye],
                        baseline=baseline_pair[target_eye],
                        target=target,
                        geometry=metric_geometry,
                        debug=changed_debug,
                    )
                )

                if "centered" in model_components(model_id):
                    source_only_modes = target_modes(model_id)
                    source_only_modes["centered"] = "source-only"
                    with torch.inference_mode():
                        source_pair, source_debug = forward(
                            model,
                            model_id,
                            value,
                            geometry,
                            metadata,
                            cross_eye_modes=source_only_modes,
                        )
                    rows.append(
                        intervention_row(
                            model_id=model_id,
                            record=record,
                            target_eye=target_eye,
                            condition="centered-source-only",
                            prediction=source_pair[target_eye],
                            baseline=baseline_pair[target_eye],
                            target=target,
                            geometry=metric_geometry,
                            debug=source_debug,
                        )
                    )

                reference_source = torch.from_numpy(
                    target[1 - target_eye]
                ).to(device=device, dtype=value.dtype)[None]
                reference_source = pu_encode(
                    reference_source,
                    peak_luminance=float(
                        dict(metadata.get("input_contract", {})).get(
                            "peak_luminance", 100.0
                        )
                    ),
                ).clamp_max(1.0)
                for quality in QUALITY_LEVELS[1:]:
                    quality_value = value.clone()
                    noisy_source = value[:, 1 - target_eye, :3]
                    quality_value[:, 1 - target_eye, :3] = (
                        (1.0 - quality) * noisy_source
                        + quality * reference_source
                    )
                    with torch.inference_mode():
                        quality_pair, quality_debug = forward(
                            model,
                            model_id,
                            quality_value,
                            geometry,
                            metadata,
                            cross_eye_modes=stereo_modes(model_id),
                        )
                    rows.append(
                        intervention_row(
                            model_id=model_id,
                            record=record,
                            target_eye=target_eye,
                            condition="source-quality",
                            prediction=quality_pair[target_eye],
                            baseline=baseline_pair[target_eye],
                            target=target,
                            geometry=metric_geometry,
                            debug=quality_debug,
                            source_quality=quality,
                        )
                    )
                rows.append(
                    intervention_row(
                        model_id=model_id,
                        record=record,
                        target_eye=target_eye,
                        condition="source-quality",
                        prediction=baseline_pair[target_eye],
                        baseline=baseline_pair[target_eye],
                        target=target,
                        geometry=metric_geometry,
                        debug=baseline_debug,
                        source_quality=0.0,
                    )
                )

            shuffled_pairs: dict[int, np.ndarray] = {}
            geometry_pairs: dict[int, np.ndarray] = {}
            for donor_offset, donor_scene in zip(
                (1, -1), donor_scenes(str(record["scene"]))
            ):
                donor_sample = cache.by_key(donor_scene, str(record["reuse"]))
                donor_value, donor_geometry, _, _ = tensors_for_sample(
                    donor_sample,
                    model_id,
                    device,
                    metadata.get("input_contract"),
                )
                wrong_geometry = altered_geometry(
                    geometry, donor_geometry, model_id
                )
                with torch.inference_mode():
                    wrong_geometry_pair, wrong_geometry_debug = forward(
                        model,
                        model_id,
                        value,
                        wrong_geometry,
                        metadata,
                        cross_eye_modes=stereo_modes(model_id),
                    )
                geometry_pairs[donor_offset] = wrong_geometry_pair
                for target_eye in range(2):
                    rows.append(
                        intervention_row(
                            model_id=model_id,
                            record=record,
                            target_eye=target_eye,
                            condition="geometry-shuffle",
                            prediction=wrong_geometry_pair[target_eye],
                            baseline=baseline_pair[target_eye],
                            target=target,
                            geometry=metric_geometry,
                            debug=wrong_geometry_debug,
                            donor_offset=donor_offset,
                            donor_scene=donor_scene,
                        )
                    )
                    channel_groups = {
                        "rgb": slice(0, 3),
                        "albedo": slice(3, 6),
                        "normal": slice(6, 9),
                        "all": slice(0, 9),
                    }
                    for channel_group, channels in channel_groups.items():
                        shuffled = value.clone()
                        source_eye = 1 - target_eye
                        shuffled[:, source_eye, channels] = donor_value[
                            :, source_eye, channels
                        ]
                        with torch.inference_mode():
                            shuffled_pair, shuffled_debug = forward(
                                model,
                                model_id,
                                shuffled,
                                geometry,
                                metadata,
                                cross_eye_modes=stereo_modes(model_id),
                            )
                        condition = (
                            "content-shuffle"
                            if channel_group == "all"
                            else "channel-shuffle"
                        )
                        rows.append(
                            intervention_row(
                                model_id=model_id,
                                record=record,
                                target_eye=target_eye,
                                condition=condition,
                                prediction=shuffled_pair[target_eye],
                                baseline=baseline_pair[target_eye],
                                target=target,
                                geometry=metric_geometry,
                                debug=shuffled_debug,
                                donor_offset=donor_offset,
                                donor_scene=donor_scene,
                                channel_group=channel_group,
                            )
                        )
                        if channel_group == "all" and donor_offset == 1:
                            shuffled_pairs[target_eye] = shuffled_pair[target_eye]

                if donor_offset == 1:
                    height, width = value.shape[-2:]
                    for target_eye in range(2):
                        source_eye = 1 - target_eye
                        for tile_y, tile_x in itertools.product(range(4), repeat=2):
                            patch_value = value.clone()
                            x0, x1 = tile_x * width // 4, (tile_x + 1) * width // 4
                            y0, y1 = tile_y * height // 4, (tile_y + 1) * height // 4
                            patch_value[
                                :, source_eye, :, y0:y1, x0:x1
                            ] = donor_value[:, source_eye, :, y0:y1, x0:x1]
                            with torch.inference_mode():
                                patch_pair, patch_debug = forward(
                                    model,
                                    model_id,
                                    patch_value,
                                    geometry,
                                    metadata,
                                    cross_eye_modes=stereo_modes(model_id),
                                )
                            support = _patch_support(
                                metric_geometry,
                                target_eye,
                                tile_y,
                                tile_x,
                                height,
                                width,
                            )
                            difference = (
                                patch_pair[target_eye].astype(np.float64)
                                - baseline_pair[target_eye].astype(np.float64)
                            )
                            energy = np.sum(difference * difference, axis=0)
                            total_energy = float(np.sum(energy))
                            localization = (
                                float(np.sum(energy[support])) / total_energy
                                if total_energy > 0
                                else 1.0
                            )
                            rows.append(
                                intervention_row(
                                    model_id=model_id,
                                    record=record,
                                    target_eye=target_eye,
                                    condition="patch-shuffle",
                                    prediction=patch_pair[target_eye],
                                    baseline=baseline_pair[target_eye],
                                    target=target,
                                    geometry=metric_geometry,
                                    debug=patch_debug,
                                    structural=False,
                                    donor_offset=donor_offset,
                                    donor_scene=donor_scene,
                                    tile_y=tile_y,
                                    tile_x=tile_x,
                                    patch_localization=localization,
                                    patch_support_coverage=float(np.mean(support)),
                                )
                            )
                del donor_value, donor_geometry

            if (
                str(record["scene"]) == "kitchen-center"
                and str(record["reuse"]) in REUSES
            ):
                prefix = f"{model_id}|{record['reuse']}"
                sample_visuals[f"{prefix}|correct"] = baseline_pair.astype(
                    np.float16
                )
                sample_visuals[f"{prefix}|target-only"] = target_pair.astype(
                    np.float16
                )
                sample_visuals[f"{prefix}|content-shuffle"] = np.stack(
                    [shuffled_pairs[0], shuffled_pairs[1]], axis=0
                ).astype(np.float16)
                sample_visuals[f"{prefix}|geometry-shuffle"] = geometry_pairs[
                    1
                ].astype(np.float16)
                sample_visuals[f"{prefix}|gate"] = debug_visual_array(
                    baseline_debug, "gate"
                )
                sample_visuals[f"{prefix}|valid-mask"] = debug_visual_array(
                    baseline_debug, "valid_mask"
                )
                sample_visuals[f"{prefix}|reference"] = target.astype(np.float16)
            sample_rows = rows[row_start:]
            if len(sample_rows) != expected_rows:
                raise RuntimeError(
                    f"intervention row count mismatch for {model_id} {sample_id}: "
                    f"expected {expected_rows}, got {len(sample_rows)}"
                )
            write_intervention_part(
                part_json,
                part_npz,
                model_id=model_id,
                sample_id=sample_id,
                checkpoint_sha256=checkpoint_sha256,
                dataset_sha256=dataset_sha256,
                analysis_sha256=analysis_sha256,
                rows=sample_rows,
                visuals=sample_visuals,
            )
            used_analysis_sha256.add(analysis_sha256)
            visual_predictions.update(sample_visuals)
            print(f"INTERVENTIONS {model_id} {record['id']}", flush=True)
            del value, geometry
            torch.cuda.empty_cache()
        del model, cache
        torch.cuda.empty_cache()

    evaluation = root / "evaluation"
    write_csv(evaluation / "interventions.csv", rows)
    report = {
        "schema": "tauray.stereo-oidn.causal-interventions.v1",
        "checkpoint_selection": "legacy best full-six-sample reconstruction loss",
        "analysis_implementation_sha256": sorted(used_analysis_sha256),
        "analysis_compatibility": (
            "Hashes may differ only by eager retention versus immediate CPU "
            "compaction of unused debug tensors; numerical outputs and metrics "
            "are identical."
        ),
        "rows": rows,
    }
    destination = evaluation / "interventions.json"
    write_json(destination, report)
    visual_path = root / "visuals" / "causal-key-predictions.npz"
    visual_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(visual_path, **visual_predictions)
    write_json(
        root / "visuals" / "causal-key-predictions.json",
        {
            "schema": "tauray.stereo-oidn.causal-key-predictions.v1",
            "archive": file_record(visual_path),
            "keys": sorted(visual_predictions),
        },
    )
    print(destination, flush=True)
    return destination


def run_reuse_matrix(
    root: Path,
    legacy: Path,
    dataset_manifest: Path,
    *,
    device_name: str = "cuda",
) -> Path:
    device = torch.device(device_name)
    rows: list[dict[str, Any]] = []
    for model_id in SEVEN_MODELS:
        model, metadata = load_model(
            checkpoint_path(root, legacy, model_id), model_id, device
        )
        cache, records = dataset_for_model(dataset_manifest, model_id)
        record_lookup = {
            (str(record["scene"]), str(record["reuse"])): record
            for record in records
        }
        for scene in SCENE_ORDER:
            for target_reuse, source_reuse in itertools.product(REUSES, repeat=2):
                current = cache.by_key(scene, target_reuse)
                source = cache.by_key(scene, source_reuse)
                value, geometry, target, metric_geometry = tensors_for_sample(
                    current, model_id, device, metadata.get("input_contract")
                )
                source_value, _, _, _ = tensors_for_sample(
                    source, model_id, device, metadata.get("input_contract")
                )
                record = record_lookup[(scene, target_reuse)]
                for target_eye in range(2):
                    hybrid = value.clone()
                    hybrid[:, 1 - target_eye] = source_value[:, 1 - target_eye]
                    for mode, modes in (
                        ("full-stereo", stereo_modes(model_id)),
                        ("target-only-control", target_modes(model_id)),
                    ):
                        with torch.inference_mode():
                            prediction, debug = forward(
                                model,
                                model_id,
                                hybrid,
                                geometry,
                                metadata,
                                cross_eye_modes=modes,
                            )
                        metrics = eye_metrics(
                            prediction[target_eye],
                            target[target_eye],
                            metric_geometry,
                            target_eye,
                        )
                        rows.append(
                            {
                                "model_id": model_id,
                                "scene": scene,
                                "sample_id": str(record["id"]),
                                "target_eye": EYES[target_eye],
                                "target_reuse": target_reuse,
                                "source_reuse": source_reuse,
                                "mode": mode,
                                **metrics,
                                **debug_metrics(debug, target_eye),
                            }
                        )
                del value, source_value, geometry
                torch.cuda.empty_cache()
        del model, cache
        torch.cuda.empty_cache()
        print(f"REUSE MATRIX {model_id}", flush=True)
    destination = root / "evaluation" / "reuse-2x2.json"
    write_csv(root / "evaluation" / "reuse-2x2.csv", rows)
    write_json(
        destination,
        {
            "schema": "tauray.stereo-oidn.causal-reuse-matrix.v1",
            "rows": rows,
        },
    )
    print(destination, flush=True)
    return destination


def run_factorials(
    root: Path,
    legacy: Path,
    dataset_manifest: Path,
    *,
    device_name: str = "cuda",
) -> Path:
    device = torch.device(device_name)
    rows: list[dict[str, Any]] = []
    for model_id in COMBINATION_MODELS:
        model, metadata = load_model(
            checkpoint_path(root, legacy, model_id), model_id, device
        )
        cache, records = dataset_for_model(dataset_manifest, model_id)
        components = tuple(
            name
            for name in ("decision", "adapter", "centered")
            if name in model_components(model_id)
        )
        states = tuple(itertools.product((0, 1), repeat=len(components)))
        for index, record in enumerate(records):
            value, geometry, target, metric_geometry = tensors_for_sample(
                cache.get(index),
                model_id,
                device,
                metadata.get("input_contract"),
            )
            for factorial_type in ("cross-eye", "branch-enable"):
                for state in states:
                    state_id = "".join(str(bit) for bit in state)
                    cross_modes = None
                    branch_enable = None
                    if factorial_type == "cross-eye":
                        cross_modes = {
                            component: ("stereo" if bit else "target-only")
                            for component, bit in zip(components, state)
                        }
                    else:
                        branch_enable = {
                            component: float(bit)
                            for component, bit in zip(components, state)
                        }
                    with torch.inference_mode():
                        prediction, debug = forward(
                            model,
                            model_id,
                            value,
                            geometry,
                            metadata,
                            cross_eye_modes=cross_modes,
                            branch_enable_overrides=branch_enable,
                        )
                    for target_eye in range(2):
                        rows.append(
                            {
                                "model_id": model_id,
                                "sample_id": str(record["id"]),
                                "scene": str(record["scene"]),
                                "reuse": str(record["reuse"]),
                                "target_eye": EYES[target_eye],
                                "factorial_type": factorial_type,
                                "components": "+".join(components),
                                "state": state_id,
                                **eye_metrics(
                                    prediction[target_eye],
                                    target[target_eye],
                                    metric_geometry,
                                    target_eye,
                                ),
                                **debug_metrics(debug, target_eye),
                            }
                        )
            del value, geometry
            torch.cuda.empty_cache()
        del model, cache
        torch.cuda.empty_cache()
        print(f"FACTORIAL {model_id}", flush=True)
    destination = root / "evaluation" / "cross-factorial.json"
    write_csv(root / "evaluation" / "cross-factorial.csv", rows)
    write_json(
        destination,
        {
            "schema": "tauray.stereo-oidn.causal-factorial.v1",
            "rows": rows,
        },
    )
    print(destination, flush=True)
    return destination


def run_paired_evaluation(
    root: Path,
    source: Path,
    legacy: Path,
    dataset_manifest: Path,
    *,
    device_name: str = "cuda",
) -> Path:
    device = torch.device(device_name)
    eye_rows: list[dict[str, Any]] = []
    pair_rows: list[dict[str, Any]] = []

    mono_path = source / "training" / "mono" / "best.safetensors"
    mono, mono_metadata = load_model(mono_path, "mono", device)
    mono_cache, mono_records = dataset_for_model(dataset_manifest, "mono")
    mono_lookup: dict[tuple[str, str, str], dict[str, float]] = {}
    for index, record in enumerate(mono_records):
        value, geometry, target, metric_geometry = tensors_for_sample(
            mono_cache.get(index),
            "mono",
            device,
            mono_metadata.get("input_contract"),
        )
        with torch.inference_mode():
            prediction, _ = forward(
                mono,
                "mono",
                value,
                geometry,
                mono_metadata,
                return_debug=False,
            )
        pair = sample_metrics(prediction, target, metric_geometry)
        pair_rows.append(
            {
                "model_id": "mono",
                "seed": 0,
                "mode": "mono",
                "sample_id": str(record["id"]),
                "scene": str(record["scene"]),
                "reuse": str(record["reuse"]),
                **pair,
            }
        )
        for target_eye in range(2):
            metrics = eye_metrics(
                prediction[target_eye],
                target[target_eye],
                metric_geometry,
                target_eye,
            )
            mono_lookup[
                (str(record["scene"]), str(record["reuse"]), EYES[target_eye])
            ] = metrics
            eye_rows.append(
                {
                    "model_id": "mono",
                    "seed": 0,
                    "mode": "mono",
                    "sample_id": str(record["id"]),
                    "scene": str(record["scene"]),
                    "reuse": str(record["reuse"]),
                    "target_eye": EYES[target_eye],
                    **metrics,
                    "residual_bce": pair["residual_bce"],
                    "gate_mean": float("nan"),
                    "gate_p95": float("nan"),
                    "valid_coverage": float("nan"),
                }
            )
        del value, geometry
    del mono, mono_cache
    torch.cuda.empty_cache()

    for seed in SEEDS:
        for model_id in SEVEN_MODELS:
            cache, records = dataset_for_model(dataset_manifest, model_id)
            for mode in MODES:
                path = checkpoint_path(
                    root,
                    legacy,
                    model_id,
                    seed=seed,
                    mode=mode,
                )
                if not path.is_file():
                    raise RuntimeError(f"paired checkpoint is missing: {path}")
                model, metadata = load_model(path, model_id, device)
                expected_modes = (
                    stereo_modes(model_id)
                    if mode == "full-stereo"
                    else target_modes(model_id)
                )
                if dict(metadata.get("cross_eye_modes", {})) != expected_modes:
                    raise RuntimeError(f"checkpoint causal mode mismatch: {path}")
                for index, record in enumerate(records):
                    value, geometry, target, metric_geometry = tensors_for_sample(
                        cache.get(index),
                        model_id,
                        device,
                        metadata.get("input_contract"),
                    )
                    with torch.inference_mode():
                        prediction, debug = forward(
                            model,
                            model_id,
                            value,
                            geometry,
                            metadata,
                            cross_eye_modes=expected_modes,
                        )
                    pair = sample_metrics(prediction, target, metric_geometry)
                    pair_rows.append(
                        {
                            "model_id": model_id,
                            "seed": seed,
                            "mode": mode,
                            "sample_id": str(record["id"]),
                            "scene": str(record["scene"]),
                            "reuse": str(record["reuse"]),
                            **pair,
                        }
                    )
                    for target_eye in range(2):
                        metrics = eye_metrics(
                            prediction[target_eye],
                            target[target_eye],
                            metric_geometry,
                            target_eye,
                        )
                        mono_metrics = mono_lookup[
                            (
                                str(record["scene"]),
                                str(record["reuse"]),
                                EYES[target_eye],
                            )
                        ]
                        eye_rows.append(
                            {
                                "model_id": model_id,
                                "seed": seed,
                                "mode": mode,
                                "sample_id": str(record["id"]),
                                "scene": str(record["scene"]),
                                "reuse": str(record["reuse"]),
                                "target_eye": EYES[target_eye],
                                **metrics,
                                "mono_mse": mono_metrics["mse"],
                                "residual_bce": pair["residual_bce"],
                                **debug_metrics(debug, target_eye),
                            }
                        )
                    del value, geometry
                del model
                torch.cuda.empty_cache()
                print(f"PAIRED EVAL seed={seed} {mode} {model_id}", flush=True)
            del cache
    destination = root / "evaluation" / "paired-evaluation.json"
    write_csv(root / "evaluation" / "paired-evaluation-eye.csv", eye_rows)
    write_csv(root / "evaluation" / "paired-evaluation-pair.csv", pair_rows)
    write_json(
        destination,
        {
            "schema": "tauray.stereo-oidn.causal-paired-evaluation.v1",
            "eye_rows": eye_rows,
            "pair_rows": pair_rows,
        },
    )
    print(destination, flush=True)
    return destination


def _as_float(value: Any) -> float:
    if isinstance(value, str):
        lowered = value.lower()
        if lowered in {"nan", "inf", "-inf"}:
            return float(lowered)
    return float(value)


def _mean(values: Iterable[Any]) -> float:
    selected = [_as_float(value) for value in values]
    finite = [value for value in selected if math.isfinite(value)]
    return float(np.mean(finite)) if finite else float("nan")


def bootstrap_hierarchical(
    values: np.ndarray,
    *,
    replicates: int = 20_000,
    seed: int = 20260826,
) -> dict[str, Any]:
    """Bootstrap [training_seed, scene, within-scene observations]."""

    if values.ndim != 3 or values.shape[:2] != (len(SEEDS), len(SCENE_ORDER)):
        raise ValueError(f"unexpected hierarchical array shape {values.shape}")
    rng = np.random.default_rng(seed)
    samples = np.empty(replicates, dtype=np.float64)
    for replicate in range(replicates):
        chosen = []
        for seed_index in rng.integers(0, values.shape[0], values.shape[0]):
            for scene_index in rng.integers(
                0, values.shape[1], values.shape[1]
            ):
                chosen.extend(values[seed_index, scene_index].tolist())
        samples[replicate] = np.mean(chosen)
    low, high = np.percentile(samples, (2.5, 97.5))
    p_one_sided = (1.0 + float(np.count_nonzero(samples <= 0))) / (
        replicates + 1.0
    )
    return {
        "estimate": float(np.mean(values)),
        "ci95_low": float(low),
        "ci95_high": float(high),
        "p_one_sided": p_one_sided,
        "replicates": replicates,
        "seed": seed,
    }


def bootstrap_scenes(
    values: np.ndarray,
    *,
    replicates: int = 20_000,
    seed: int = 20260826,
) -> dict[str, Any]:
    """Bootstrap [scene, within-scene observations] for legacy interventions."""

    if values.ndim != 2 or values.shape[0] != len(SCENE_ORDER):
        raise ValueError(f"unexpected scene array shape {values.shape}")
    rng = np.random.default_rng(seed)
    samples = np.empty(replicates, dtype=np.float64)
    for replicate in range(replicates):
        selected = values[
            rng.integers(0, values.shape[0], values.shape[0])
        ]
        samples[replicate] = float(np.mean(selected))
    low, high = np.percentile(samples, (2.5, 97.5))
    return {
        "estimate": float(np.mean(values)),
        "ci95_low": float(low),
        "ci95_high": float(high),
        "p_one_sided": (
            1.0 + float(np.count_nonzero(samples <= 0))
        ) / (replicates + 1.0),
        "replicates": replicates,
        "seed": seed,
    }


def holm_adjust(p_values: Mapping[str, float]) -> dict[str, float]:
    ordered = sorted(p_values, key=lambda name: p_values[name])
    count = len(ordered)
    adjusted: dict[str, float] = {}
    running = 0.0
    for rank, name in enumerate(ordered):
        candidate = min(1.0, (count - rank) * float(p_values[name]))
        running = max(running, candidate)
        adjusted[name] = running
    return adjusted


def _paired_array(
    rows: Sequence[Mapping[str, Any]], model_id: str
) -> tuple[np.ndarray, dict[tuple[int, str, str, str, str], Mapping[str, Any]]]:
    lookup = {
        (
            int(row["seed"]),
            str(row["scene"]),
            str(row["reuse"]),
            str(row["target_eye"]),
            str(row["mode"]),
        ): row
        for row in rows
        if row["model_id"] == model_id and row["mode"] in MODES
    }
    result = np.empty((len(SEEDS), len(SCENE_ORDER), 4), dtype=np.float64)
    for seed_index, training_seed in enumerate(SEEDS):
        for scene_index, scene in enumerate(SCENE_ORDER):
            values = []
            for reuse, eye in itertools.product(REUSES, EYES):
                full = lookup[(training_seed, scene, reuse, eye, "full-stereo")]
                control = lookup[
                    (training_seed, scene, reuse, eye, "target-only-control")
                ]
                values.append(
                    10.0
                    * math.log10(
                        _as_float(control["mse"]) / _as_float(full["mse"])
                    )
                )
            result[seed_index, scene_index] = values
    return result, lookup


def intervention_advantage(
    rows: Sequence[Mapping[str, Any]], model_id: str, condition: str
) -> dict[str, Any]:
    baseline = {
        (str(row["sample_id"]), str(row["target_eye"])): row
        for row in rows
        if row["model_id"] == model_id and row["condition"] == "correct-stereo"
    }
    perturbed: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    for row in rows:
        if row["model_id"] == model_id and row["condition"] == condition:
            perturbed.setdefault(
                (str(row["sample_id"]), str(row["target_eye"])), []
            ).append(row)
    values = np.empty((len(SCENE_ORDER), 4), dtype=np.float64)
    for scene_index, scene in enumerate(SCENE_ORDER):
        selected = []
        for reuse, eye in itertools.product(REUSES, EYES):
            sample_id = next(
                str(row["sample_id"])
                for row in baseline.values()
                if row["scene"] == scene and row["reuse"] == reuse
            )
            key = (sample_id, eye)
            correct_mse = _as_float(baseline[key]["mse"])
            changed_mse = _mean(row["mse"] for row in perturbed[key])
            selected.append(10.0 * math.log10(changed_mse / correct_mse))
        values[scene_index] = selected
    return bootstrap_scenes(values)


def factorial_effects(
    rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for model_id in COMBINATION_MODELS:
        model_rows = [row for row in rows if row["model_id"] == model_id]
        components = str(model_rows[0]["components"]).split("+")
        for factorial_type in ("cross-eye", "branch-enable"):
            for reuse in ("all", "off", "on"):
                selected = [
                    row
                    for row in model_rows
                    if row["factorial_type"] == factorial_type
                    and (reuse == "all" or row["reuse"] == reuse)
                ]
                utility = {
                    state: -_mean(
                        row["mse"] for row in selected if row["state"] == state
                    )
                    for state in sorted({str(row["state"]) for row in selected})
                }
                component_count = len(components)
                for order in range(1, component_count + 1):
                    for subset in itertools.combinations(range(component_count), order):
                        other = [
                            index
                            for index in range(component_count)
                            if index not in subset
                        ]
                        contrasts = []
                        for other_bits in itertools.product((0, 1), repeat=len(other)):
                            contrast = 0.0
                            for subset_bits in itertools.product((0, 1), repeat=order):
                                bits = [0] * component_count
                                for index, bit in zip(other, other_bits):
                                    bits[index] = bit
                                for index, bit in zip(subset, subset_bits):
                                    bits[index] = bit
                                sign = (-1.0) ** (order - sum(subset_bits))
                                contrast += sign * utility["".join(map(str, bits))]
                            contrasts.append(contrast)
                        output.append(
                            {
                                "model_id": model_id,
                                "factorial_type": factorial_type,
                                "reuse": reuse,
                                "effect": "".join(
                                    COMPONENT_LABELS[components[index]]
                                    for index in subset
                                ),
                                "order": order,
                                "negative_mse_effect": float(np.mean(contrasts)),
                                "positive_is_better": True,
                            }
                        )
    return output


def summarize(root: Path) -> Path:
    paired_report = json.loads(
        (root / "evaluation" / "paired-evaluation.json").read_text(
            encoding="utf-8"
        )
    )
    intervention_report = json.loads(
        (root / "evaluation" / "interventions.json").read_text(
            encoding="utf-8"
        )
    )
    factorial_report = json.loads(
        (root / "evaluation" / "cross-factorial.json").read_text(
            encoding="utf-8"
        )
    )
    paired_rows = list(paired_report["eye_rows"])
    intervention_rows = list(intervention_report["rows"])
    factorial_rows = list(factorial_report["rows"])

    provisional: dict[str, dict[str, Any]] = {}
    primary_p: dict[str, float] = {}
    for model_id in SEVEN_MODELS:
        values, lookup = _paired_array(paired_rows, model_id)
        cross_bootstrap = bootstrap_hierarchical(values)
        primary_p[model_id] = float(cross_bootstrap["p_one_sided"])
        content = intervention_advantage(
            intervention_rows, model_id, "content-shuffle"
        )
        geometry = intervention_advantage(
            intervention_rows, model_id, "geometry-shuffle"
        )
        selected = [
            row
            for row in paired_rows
            if row["model_id"] == model_id and row["mode"] in MODES
        ]
        mean_mse = {
            mode: _mean(row["mse"] for row in selected if row["mode"] == mode)
            for mode in MODES
        }
        mono_mse = _mean(row["mono_mse"] for row in selected)
        reuse_delta = {}
        subset_ratios: dict[str, float] = {}
        for reuse in REUSES:
            reuse_delta[reuse] = _mean(
                10.0
                * math.log10(
                    _as_float(control["mse"]) / _as_float(full["mse"])
                )
                for key, full in lookup.items()
                if key[2] == reuse and key[4] == "full-stereo"
                for control in [
                    lookup[(key[0], key[1], key[2], key[3], "target-only-control")]
                ]
            )
            for metric in ("glossy_rmse", "disocclusion_rmse"):
                full_value = _mean(
                    row[metric]
                    for row in selected
                    if row["reuse"] == reuse and row["mode"] == "full-stereo"
                )
                control_value = _mean(
                    row[metric]
                    for row in selected
                    if row["reuse"] == reuse
                    and row["mode"] == "target-only-control"
                )
                subset_ratios[f"{reuse}_{metric}_ratio"] = (
                    full_value / control_value
                )
        source_zero = [
            row
            for row in intervention_rows
            if row["model_id"] == model_id and row["condition"] == "source-zero"
        ]
        dependency = _mean(row["output_relative_rmse"] for row in source_zero)
        quality_rows = [
            row
            for row in intervention_rows
            if row["model_id"] == model_id and row["condition"] == "source-quality"
        ]
        quality_mse = {
            quality: _mean(
                row["mse"]
                for row in quality_rows
                if _as_float(row["source_quality"]) == quality
            )
            for quality in QUALITY_LEVELS
        }
        x = np.asarray(QUALITY_LEVELS, dtype=np.float64)
        y = np.asarray([quality_mse[value] for value in QUALITY_LEVELS])
        quality_slope = float(np.polyfit(x, y, 1)[0])
        quality_spearman = float(
            np.corrcoef(
                np.argsort(np.argsort(x)),
                np.argsort(np.argsort(-y)),
            )[0, 1]
        )
        capacity_gain = mono_mse - mean_mse["target-only-control"]
        cross_gain = (
            mean_mse["target-only-control"] - mean_mse["full-stereo"]
        )
        total_gain = mono_mse - mean_mse["full-stereo"]
        capacity_share = (
            capacity_gain / total_gain if total_gain > 0 else float("nan")
        )
        cross_share = cross_gain / total_gain if total_gain > 0 else float("nan")
        provisional[model_id] = {
            "model_id": model_id,
            "mono_mse": mono_mse,
            "target_only_mse": mean_mse["target-only-control"],
            "full_stereo_mse": mean_mse["full-stereo"],
            "capacity_gain_mse": capacity_gain,
            "cross_gain_mse": cross_gain,
            "total_gain_mse": total_gain,
            "capacity_share": capacity_share,
            "cross_share": cross_share,
            "cross_delta_db": cross_bootstrap["estimate"],
            "cross_ci95_low": cross_bootstrap["ci95_low"],
            "cross_ci95_high": cross_bootstrap["ci95_high"],
            "cross_p_one_sided": cross_bootstrap["p_one_sided"],
            "reuse_off_cross_delta_db": reuse_delta["off"],
            "reuse_on_cross_delta_db": reuse_delta["on"],
            "content_shuffle_advantage_db": content["estimate"],
            "content_shuffle_ci95_low": content["ci95_low"],
            "content_shuffle_ci95_high": content["ci95_high"],
            "geometry_shuffle_advantage_db": geometry["estimate"],
            "geometry_shuffle_ci95_low": geometry["ci95_low"],
            "geometry_shuffle_ci95_high": geometry["ci95_high"],
            **subset_ratios,
            "source_zero_relative_output_rmse": dependency,
            "quality_mse_slope": quality_slope,
            "quality_spearman": quality_spearman,
        }

    adjusted = holm_adjust(primary_p)
    summaries: list[dict[str, Any]] = []
    for model_id in SEVEN_MODELS:
        row = provisional[model_id]
        row["cross_p_holm"] = adjusted[model_id]
        subset_ok = all(
            row[f"{reuse}_{metric}_ratio"] <= 1.02
            for reuse in REUSES
            for metric in ("glossy_rmse", "disocclusion_rmse")
        )
        validated = (
            row["cross_gain_mse"] > 0
            and row["cross_ci95_low"] > 0
            and row["cross_p_holm"] < 0.05
            and row["reuse_off_cross_delta_db"] > 0
            and row["reuse_on_cross_delta_db"] > 0
            and row["content_shuffle_ci95_low"] > 0
            and row["geometry_shuffle_ci95_low"] > 0
            and subset_ok
        )
        dependency = row["source_zero_relative_output_rmse"] >= 1.0e-4
        if validated:
            verdict = "validated-cross-eye-benefit"
        elif row["capacity_gain_mse"] > 0 and row["cross_ci95_low"] <= 0:
            verdict = "capacity-only"
        elif dependency and row["cross_ci95_low"] <= 0:
            verdict = "dependent-no-benefit"
        elif not dependency and row["cross_ci95_low"] <= 0 <= row["cross_ci95_high"]:
            verdict = "no-measurable-cross-eye-use"
        else:
            verdict = "inconclusive"
        row["subset_regression_pass"] = subset_ok
        row["verdict"] = verdict
        summaries.append(row)

    effects = factorial_effects(factorial_rows)
    write_csv(root / "evaluation" / "cross-factorial-effects.csv", effects)
    write_json(
        root / "evaluation" / "cross-factorial-effects.json",
        {
            "schema": "tauray.stereo-oidn.causal-factorial-effects.v1",
            "rows": effects,
        },
    )
    write_csv(root / "causal-summary.csv", summaries)
    destination = root / "causal-summary.json"
    write_json(
        destination,
        {
            "schema": "tauray.stereo-oidn.causal-summary.v1",
            "scope": "Kitchen 720p six-pair overfit causal evidence only; no generalization claim",
            "bootstrap": {
                "replicates": 20_000,
                "seed": 20260826,
                "hierarchy": ["training_seed", "camera_pose"],
                "paired_within_pose": ["reuse", "eye"],
                "holm_family": list(SEVEN_MODELS),
            },
            "rows": summaries,
            "factorial_effects": effects,
        },
    )
    write_report(root, summaries, effects)
    print(destination, flush=True)
    return destination


def write_report(
    root: Path,
    summaries: Sequence[Mapping[str, Any]],
    effects: Sequence[Mapping[str, Any]],
) -> Path:
    lines = [
        "# Seven-model cross-eye causal validation",
        "",
        "> Scope: Kitchen 720p, three camera poses, reuse off/on, three training seeds. This is an overfit causal study and is not evidence of scene-level generalization.",
        "",
        "## Matched full-stereo versus target-only controls",
        "",
        "| Model | Capacity ΔMSE | Cross ΔMSE | Cross ΔdB [95% CI] | Off | On | Content ΔdB | Geometry ΔdB | Holm p | Verdict |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in summaries:
        lines.append(
            "| {model_id} | {capacity_gain_mse:.6g} | {cross_gain_mse:.6g} | "
            "{cross_delta_db:+.5f} [{cross_ci95_low:+.5f}, {cross_ci95_high:+.5f}] | "
            "{reuse_off_cross_delta_db:+.5f} | {reuse_on_cross_delta_db:+.5f} | "
            "{content_shuffle_advantage_db:+.5f} | {geometry_shuffle_advantage_db:+.5f} | "
            "{cross_p_holm:.5g} | {verdict} |".format(**row)
        )
    lines.extend(
        (
            "",
            "## Safety subsets",
            "",
            "| Model | Off glossy | Off disocclusion | On glossy | On disocclusion | Pass ≤1.02 | Source-zero relative output RMSE | Quality slope |",
            "|---|---:|---:|---:|---:|---|---:|---:|",
        )
    )
    for row in summaries:
        lines.append(
            "| {model_id} | {off_glossy_rmse_ratio:.5f} | "
            "{off_disocclusion_rmse_ratio:.5f} | {on_glossy_rmse_ratio:.5f} | "
            "{on_disocclusion_rmse_ratio:.5f} | {subset_regression_pass} | "
            "{source_zero_relative_output_rmse:.6g} | {quality_mse_slope:+.6g} |".format(
                **row
            )
        )
    lines.extend(
        (
            "",
            "## Within-checkpoint factorial attribution",
            "",
            "Positive values improve negative MSE. `cross-eye` changes only source information; `branch-enable` removes the entire learned branch.",
            "",
            "| Model | Type | Reuse | Effect | Order | Effect |",
            "|---|---|---|---|---:|---:|",
        )
    )
    for row in effects:
        if row["reuse"] == "all":
            lines.append(
                f"| {row['model_id']} | {row['factorial_type']} | all | "
                f"{row['effect']} | {row['order']} | "
                f"{float(row['negative_mse_effect']):+.6g} |"
            )
    lines.extend(
        (
            "",
            "## Decision rule",
            "",
            "`validated-cross-eye-benefit` requires a positive paired hierarchical-bootstrap interval after Holm correction, positive reuse-off and reuse-on point estimates, correct content and geometry outperforming their shuffled controls, and no glossy/disocclusion regression above 2% in either reuse cell.",
            "",
            "Quality-ladder and patch-localization measurements are mechanism diagnostics and are not hard promotion gates.",
            "",
        )
    )
    destination = root / "report" / "report.md"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(lines), encoding="utf-8")
    return destination


def display_rgb(value: np.ndarray) -> np.ndarray:
    linear = np.maximum(value.astype(np.float32) * EXPOSURE, 0.0)
    mapped = linear / (1.0 + linear)
    srgb = np.where(
        mapped <= 0.0031308,
        12.92 * mapped,
        1.055 * np.power(mapped, 1.0 / 2.4) - 0.055,
    )
    return np.clip(np.moveaxis(srgb, 0, -1) * 255.0 + 0.5, 0, 255).astype(
        np.uint8
    )


def _heatmap(value: np.ndarray) -> np.ndarray:
    scalar = np.clip(np.asarray(value, dtype=np.float32), 0.0, 1.0)
    positions = np.asarray((0.0, 0.25, 0.50, 0.75, 1.0), dtype=np.float32)
    colors = np.asarray(
        (
            (0, 0, 0),
            (28, 30, 135),
            (0, 177, 224),
            (255, 222, 28),
            (255, 48, 12),
        ),
        dtype=np.float32,
    )
    channels = [
        np.interp(scalar, positions, colors[:, channel])
        for channel in range(3)
    ]
    return np.clip(np.stack(channels, axis=-1) + 0.5, 0, 255).astype(
        np.uint8
    )


def display_error(value: np.ndarray, scale: float) -> np.ndarray:
    return _heatmap(np.asarray(value, dtype=np.float32) / max(scale, 1.0e-12))


def display_gate(value: np.ndarray) -> np.ndarray:
    return _heatmap(value)


def display_mask(value: np.ndarray) -> np.ndarray:
    scalar = np.clip(np.asarray(value, dtype=np.float32), 0.0, 1.0)
    return np.repeat((scalar[..., None] * 255.0 + 0.5).astype(np.uint8), 3, axis=2)


def _font(size: int, bold: bool = False):
    candidates = (
        Path(r"C:\Windows\Fonts\arialbd.ttf") if bold else Path(r"C:\Windows\Fonts\arial.ttf"),
        Path(r"C:\Windows\Fonts\segoeuib.ttf") if bold else Path(r"C:\Windows\Fonts\segoeui.ttf"),
    )
    for path in candidates:
        if path.is_file():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default()


def visualize(root: Path, legacy: Path) -> Path:
    source_overall = legacy / "visuals" / "overall-comparison.png"
    overall = root / "visuals" / "overall-comparison.png"
    overall.parent.mkdir(parents=True, exist_ok=True)
    if not overall.exists() or sha256(overall) != sha256(source_overall):
        shutil.copy2(source_overall, overall)

    archive_path = root / "visuals" / "causal-key-predictions.npz"
    summary = json.loads(
        (root / "causal-summary.json").read_text(encoding="utf-8")
    )
    verdict = {row["model_id"]: row["verdict"] for row in summary["rows"]}
    columns = (
        ("correct", "Correct\nstereo", "rgb", "correct"),
        ("correct-error", "Correct\n|error|", "error", "correct"),
        ("target-only", "Target-only", "rgb", "target-only"),
        ("target-error", "Target-only\n|error|", "error", "target-only"),
        ("content-shuffle", "Content\nshuffle", "rgb", "content-shuffle"),
        ("content-error", "Content\n|error|", "error", "content-shuffle"),
        (
            "geometry-shuffle",
            "Geometry\nshuffle",
            "rgb",
            "geometry-shuffle",
        ),
        (
            "geometry-error",
            "Geometry\n|error|",
            "error",
            "geometry-shuffle",
        ),
        ("gate", "Stereo gate", "gate", "gate"),
        ("valid-mask", "Valid mask", "mask", "valid-mask"),
        ("reference", "Reference", "rgb", "reference"),
    )
    model_labels = {
        "decision": "A — Decision",
        "adapter-h4": "B — Adapter-H4",
        "centered-h8-h16-splat": "C — Centered-Splat",
        "decision-adapter-h4": "AB — Decision + Adapter",
        "decision-centered-h8-h16-splat": "AC — Decision + Centered",
        "adapter-h4-centered-h8-h16-splat": "BC — Adapter + Centered",
        "decision-adapter-h4-centered-h8-h16-splat": (
            "ABC — Decision + Adapter + Centered"
        ),
    }
    eye_w, eye_h = 150, 84
    cell_w, cell_h = 2 * eye_w + 16, eye_h + 48
    left_margin, top_margin = 520, 118
    width = left_margin + len(columns) * cell_w + 24
    height = top_margin + len(SEVEN_MODELS) * len(REUSES) * cell_h + 62
    canvas = Image.new("RGB", (width, height), (246, 248, 251))
    draw = ImageDraw.Draw(canvas)
    title_font = _font(30, True)
    header_font = _font(18, True)
    body_font = _font(16)
    small_font = _font(13)
    draw.text(
        (24, 22),
        "Stereo-OIDN cross-eye causal comparison — Kitchen center",
        font=title_font,
        fill=(25, 31, 42),
    )
    for column, (_, label, _, _) in enumerate(columns):
        x = left_margin + column * cell_w
        draw.multiline_text(
            (x + cell_w // 2, 68),
            label,
            font=header_font,
            fill=(45, 53, 68),
            anchor="ma",
            align="center",
            spacing=2,
        )
    with np.load(archive_path, allow_pickle=False) as archive:
        sampled_errors = []
        for model_id in SEVEN_MODELS:
            for reuse in REUSES:
                prefix = f"{model_id}|{reuse}"
                reference = np.asarray(
                    archive[f"{prefix}|reference"], dtype=np.float32
                )
                for condition in (
                    "correct",
                    "target-only",
                    "content-shuffle",
                    "geometry-shuffle",
                ):
                    prediction = np.asarray(
                        archive[f"{prefix}|{condition}"], dtype=np.float32
                    )
                    error = np.mean(np.abs(prediction - reference), axis=1)
                    sampled_errors.append(error[:, ::8, ::8].reshape(-1))
        error_scale = max(
            1.0e-6,
            float(np.percentile(np.concatenate(sampled_errors), 99.0)),
        )
        row_index = 0
        for model_id in SEVEN_MODELS:
            for reuse in REUSES:
                y = top_margin + row_index * cell_h
                draw.text(
                    (20, y + 12),
                    model_labels[model_id],
                    font=header_font,
                    fill=(25, 31, 42),
                )
                draw.text(
                    (20, y + 40),
                    model_id,
                    font=small_font,
                    fill=(65, 74, 90),
                )
                draw.text(
                    (20, y + 66),
                    f"reuse {reuse} · {verdict[model_id]}",
                    font=small_font,
                    fill=(90, 99, 116),
                )
                prefix = f"{model_id}|{reuse}"
                reference = np.asarray(
                    archive[f"{prefix}|reference"], dtype=np.float32
                )
                for column, (_, _, kind, source) in enumerate(columns):
                    source_pair = np.asarray(
                        archive[f"{prefix}|{source}"], dtype=np.float32
                    )
                    x = left_margin + column * cell_w
                    for eye in range(2):
                        if kind == "rgb":
                            pixels = display_rgb(source_pair[eye])
                            resampling = Image.Resampling.LANCZOS
                        elif kind == "error":
                            error = np.mean(
                                np.abs(source_pair[eye] - reference[eye]), axis=0
                            )
                            pixels = display_error(error, error_scale)
                            resampling = Image.Resampling.LANCZOS
                        elif kind == "gate":
                            pixels = display_gate(source_pair[eye, 0])
                            resampling = Image.Resampling.LANCZOS
                        else:
                            pixels = display_mask(source_pair[eye, 0])
                            resampling = Image.Resampling.NEAREST
                        image = Image.fromarray(pixels).resize(
                            (eye_w, eye_h), resampling
                        )
                        canvas.paste(image, (x + eye * (eye_w + 8), y))
                        draw.text(
                            (x + eye * (eye_w + 8) + 6, y + eye_h + 8),
                            EYES[eye],
                            font=small_font,
                            fill=(65, 74, 90),
                        )
                row_index += 1
    legend_x = 24
    legend_y = height - 37
    gradient = _heatmap(np.linspace(0.0, 1.0, 240, dtype=np.float32)[None])
    canvas.paste(Image.fromarray(gradient).resize((240, 14)), (legend_x, legend_y))
    draw.text(
        (legend_x + 250, legend_y - 2),
        f"error heatmap: 0 → global p99 {error_scale:.5g} linear HDR",
        font=small_font,
        fill=(65, 74, 90),
    )
    draw.text(
        (1000, height - 39),
        "Display only: exposure 1.0561335242 · Reinhard · linear-to-sRGB. Metrics use unmodified linear HDR.",
        font=body_font,
        fill=(90, 99, 116),
    )
    destination = root / "visuals" / "causal-comparison.png"
    canvas.save(destination, optimize=True)
    write_json(
        root / "visuals" / "visuals_manifest.json",
        {
            "schema": "tauray.stereo-oidn.causal-visuals.v2",
            "overall": file_record(overall),
            "causal": file_record(destination),
            "source_overall": file_record(source_overall),
            "causal_inputs": file_record(archive_path),
            "causal_columns": [column[0] for column in columns],
            "error_heatmap_global_p99_linear_hdr": error_scale,
            "display": {
                "exposure": EXPOSURE,
                "tonemap": "reinhard-x-over-one-plus-x",
                "encoding": "linear-to-srgb",
            },
        },
    )
    print(destination, flush=True)
    return destination


def _git_lines(repository: Path, *arguments: str) -> list[str]:
    result = subprocess.run(
        ("git", *arguments),
        cwd=repository,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    return [line for line in result.stdout.splitlines() if line]


def write_final_artifact_manifest(
    root: Path,
    dataset_manifest: Path,
    *,
    repository: Path | None = None,
) -> Path:
    repository = (repository or Path(__file__).resolve().parents[1]).resolve()
    destination = root / "artifact-manifest.json"
    sidecar = root / "artifact-manifest.sha256"
    excluded = {destination.resolve(), sidecar.resolve()}
    artifacts = []
    for path in sorted(root.rglob("*"), key=lambda item: item.as_posix()):
        if (
            not path.is_file()
            or path.resolve() in excluded
            or path.name.endswith(".tmp")
        ):
            continue
        record = file_record(path)
        record["relative_path"] = path.relative_to(root).as_posix()
        artifacts.append(record)

    experiment_path = root / "experiment_manifest.json"
    experiment = json.loads(experiment_path.read_text(encoding="utf-8"))
    dataset_value = json.loads(dataset_manifest.read_text(encoding="utf-8"))
    tracked_status = _git_lines(
        repository, "status", "--porcelain=v1", "--untracked-files=no"
    )
    complete_status = _git_lines(repository, "status", "--porcelain=v1")
    revision = _git_lines(repository, "rev-parse", "HEAD")[0]
    write_json_atomic(
        destination,
        {
            "schema": "tauray.stereo-oidn.causal-artifacts.v1",
            "experiment_root": str(root),
            "dataset_manifest": file_record(dataset_manifest),
            "dataset_declared_hash": dataset_value.get("dataset_hash"),
            "repository": {
                "path": str(repository),
                "analysis_revision": revision,
                "training_revision": dict(
                    experiment.get("repository", {})
                ).get("revision"),
                "tracked_dirty": bool(tracked_status),
                "tracked_status": tracked_status,
                "complete_status": complete_status,
            },
            "models": list(SEVEN_MODELS),
            "modes": list(MODES),
            "seeds": list(SEEDS),
            "artifact_count": len(artifacts),
            "artifact_bytes": sum(int(item["bytes"]) for item in artifacts),
            "artifacts": artifacts,
            "self_hash": {
                "manifest": str(destination),
                "sidecar": str(sidecar),
                "algorithm": "sha256",
            },
        },
    )
    sidecar.write_text(
        f"{sha256(destination)}  {destination.name}\n", encoding="ascii"
    )
    return destination


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command",
        choices=(
            "interventions",
            "reuse",
            "factorial",
            "paired",
            "summarize",
            "visualize",
            "all",
        ),
    )
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--legacy", type=Path, default=DEFAULT_LEGACY)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    source = args.source.resolve()
    legacy = args.legacy.resolve()
    dataset = args.dataset.resolve()
    if args.command in {"interventions", "all"}:
        run_legacy_interventions(
            root, legacy, dataset, device_name=args.device
        )
    if args.command in {"reuse", "all"}:
        run_reuse_matrix(root, legacy, dataset, device_name=args.device)
    if args.command in {"factorial", "all"}:
        run_factorials(root, legacy, dataset, device_name=args.device)
    if args.command in {"paired", "all"}:
        run_paired_evaluation(
            root, source, legacy, dataset, device_name=args.device
        )
    if args.command in {"summarize", "all"}:
        summarize(root)
    if args.command in {"visualize", "all"}:
        visualize(root, legacy)
        manifest = write_final_artifact_manifest(root, dataset)
        print(manifest, flush=True)


if __name__ == "__main__":
    main()
