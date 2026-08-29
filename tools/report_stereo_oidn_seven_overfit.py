"""Predict, score, and visualize the Kitchen seven-model overfit study."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
import site
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import torch

# The project venv intentionally locks only training dependencies.  Codex's
# local Python base runtime carries Pillow for artifact rendering; append its
# site-packages only when Pillow is absent so the venv's NumPy/Torch remain the
# authoritative scientific stack.
try:
    from PIL import Image, ImageDraw, ImageFont
except ModuleNotFoundError:
    site.addsitedir(str(Path(sys.base_prefix) / "Lib" / "site-packages"))
    from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import DataLoader

from stereo_oidn.dataset import DatasetFields, StereoDataset, stereo_collate_torch
from stereo_oidn.evaluate import (
    MODEL_GEOMETRY_FIELDS,
    _evaluation_model_tensors,
    ms_ssim_numpy,
    sample_metrics,
)
from stereo_oidn.io import load_checkpoint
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
C1_MODEL = "centered-trunk-h4-splat"
H2_MODEL = "centered-trunk-h2-splat"
H4_H2_MODEL = "centered-trunk-h4-h2-splat"
H4_H2_COMPACT_MODEL = "centered-trunk-h4-h2-compact-splat"
EXTENSION_MODELS = (C1_MODEL, H2_MODEL, H4_H2_MODEL, H4_H2_COMPACT_MODEL)
MODEL_METHODS = ("mono", *SEVEN_MODELS)
METHODS = (
    "noisy",
    "official-oidn",
    *MODEL_METHODS,
    "reference",
)
LABELS = {
    "noisy": "Noisy input",
    "official-oidn": "Official OIDN",
    "mono": "Mono fine-tuned",
    "decision": "A · Decision",
    "adapter-h4": "B · Adapter-H4",
    "centered-h8-h16-splat": "C · Centered splat",
    "decision-adapter-h4": "AB · Decision+Adapter",
    "decision-centered-h8-h16-splat": "AC · Decision+Centered",
    "adapter-h4-centered-h8-h16-splat": "BC · Adapter+Centered",
    "decision-adapter-h4-centered-h8-h16-splat": "ABC · All paths",
    "centered-trunk-h4-splat": "C1 · Center trunk H/4",
    "centered-trunk-h2-splat": "H2 · Center trunk H/2",
    "centered-trunk-h4-h2-splat": "H4→H2 · Full center",
    "centered-trunk-h4-h2-compact-splat": "H4→H2-C · Compact center",
    "reference": "Reference",
}
DEFAULT_ROOT = Path(r"G:\stereo-oidn-kitchen-720p-seven-model-overfit")
DEFAULT_SOURCE = Path(
    r"G:\stereo-oidn-kitchen-720p-official-finetune-overfit"
)
DEFAULT_DATASET = Path(
    r"G:\stereo-oidn-kitchen-720p-overfit\dataset\dataset_manifest.json"
)
DEFAULT_REFERENCE_ROOT = Path(
    r"G:\stereo-oidn-kitchen-720p-seven-model-overfit"
)
DEFAULT_C1_ROOT = Path(r"G:\stereo-oidn-kitchen-720p-c1-h4-overfit")
DEFAULT_H4_H2_ROOT = Path(r"G:\stereo-oidn-kitchen-720p-h4-h2-overfit")
DEFAULT_H4_H2_COMPACT_ROOT = Path(
    r"G:\stereo-oidn-kitchen-720p-h4-h2-compact-overfit"
)
NUMERIC_METRICS = (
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
)
EXPOSURE = 1.0561335242076801


def configure_methods(
    *,
    include_c1: bool,
    include_h2: bool = False,
    include_h4_h2: bool = False,
    include_h4_h2_compact: bool = False,
) -> None:
    """Select the sealed report and any independently trained extensions."""

    global MODEL_METHODS, METHODS
    extensions = (
        *((C1_MODEL,) if include_c1 else ()),
        *((H2_MODEL,) if include_h2 else ()),
        *((H4_H2_MODEL,) if include_h4_h2 else ()),
        *((H4_H2_COMPACT_MODEL,) if include_h4_h2_compact else ()),
    )
    MODEL_METHODS = ("mono", *SEVEN_MODELS, *extensions)
    METHODS = ("noisy", "official-oidn", *MODEL_METHODS, "reference")


def _extension_title() -> str:
    extensions = [model_id for model_id in EXTENSION_MODELS if model_id in MODEL_METHODS]
    labels = {
        C1_MODEL: "C1",
        H2_MODEL: "H2",
        H4_H2_MODEL: "H4→H2",
        H4_H2_COMPACT_MODEL: "H4→H2-C",
    }
    return "seven-model" + "".join(f" + {labels[item]}" for item in extensions)


def _schema_suffix() -> str:
    extensions = [model_id for model_id in EXTENSION_MODELS if model_id in MODEL_METHODS]
    slugs = {
        C1_MODEL: "c1",
        H2_MODEL: "h2",
        H4_H2_MODEL: "h4-h2",
        H4_H2_COMPACT_MODEL: "h4-h2-compact",
    }
    return "seven" + "".join(f"-plus-{slugs[item]}" for item in extensions)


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


def copy_verified(source: Path, destination: Path) -> None:
    source_hash = sha256(source)
    if destination.exists():
        if sha256(destination) != source_hash:
            raise RuntimeError(f"existing baseline differs: {destination}")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    if sha256(destination) != source_hash:
        raise RuntimeError(f"copied baseline hash mismatch: {destination}")


def checkpoint_path(
    root: Path,
    source: Path,
    model_id: str,
    reference_root: Path | None = None,
    c1_root: Path | None = None,
    h4_h2_root: Path | None = None,
    h4_h2_compact_root: Path | None = None,
) -> Path:
    if model_id == "mono":
        return source / "training" / "mono" / "best.safetensors"
    if model_id == C1_MODEL and c1_root is not None:
        return c1_root / "training" / model_id / "best.safetensors"
    if model_id == H4_H2_MODEL and h4_h2_root is not None:
        return h4_h2_root / "training" / model_id / "best.safetensors"
    if model_id == H4_H2_COMPACT_MODEL and h4_h2_compact_root is not None:
        return h4_h2_compact_root / "training" / model_id / "best.safetensors"
    if reference_root is not None and model_id not in EXTENSION_MODELS:
        return reference_root / "training" / model_id / "best.safetensors"
    return root / "training" / model_id / "best.safetensors"


def predict(
    root: Path,
    source: Path,
    dataset_manifest: Path,
    reference_root: Path | None = None,
    c1_root: Path | None = None,
    h4_h2_root: Path | None = None,
    h4_h2_compact_root: Path | None = None,
) -> None:
    prediction_root = root / "predictions"
    prediction_root.mkdir(parents=True, exist_ok=True)
    copy_verified(
        source / "visuals" / "predictions" / "inputs.npz",
        prediction_root / "inputs.npz",
    )
    copy_verified(
        source / "visuals" / "predictions" / "official-pretrained.npz",
        prediction_root / "official-oidn.npz",
    )

    device = torch.device("cuda")
    artifacts: list[dict[str, Any]] = []
    reference_ids: list[str] | None = None
    for model_id in MODEL_METHODS:
        checkpoint = checkpoint_path(
            root,
            source,
            model_id,
            reference_root,
            c1_root,
            h4_h2_root,
            h4_h2_compact_root,
        )
        destination = prediction_root / f"{model_id}.npz"
        reusable_root = (
            c1_root
            if model_id == C1_MODEL and c1_root is not None
            else h4_h2_root
            if model_id == H4_H2_MODEL and h4_h2_root is not None
            else h4_h2_compact_root
            if model_id == H4_H2_COMPACT_MODEL and h4_h2_compact_root is not None
            else reference_root
            if reference_root is not None and model_id not in EXTENSION_MODELS
            else None
        )
        if reusable_root is not None and reusable_root.resolve() == root.resolve():
            reusable_root = None
        if (
            reusable_root is not None
            and not destination.is_file()
        ):
            copy_verified(
                reusable_root / "predictions" / f"{model_id}.npz",
                destination,
            )
        if destination.is_file():
            print(f"SKIP prediction {model_id}: {destination}", flush=True)
            artifacts.append(
                {
                    "model_id": model_id,
                    "checkpoint": file_record(checkpoint),
                    "prediction": file_record(destination),
                    "reused": True,
                }
            )
            continue
        state, metadata = load_checkpoint(checkpoint)
        model, _ = build_model(model_id)
        model.load_state_dict(state, strict=True)
        model.to(device).eval()
        fields = DatasetFields(
            static=frozenset({"target"}),
            geometry=frozenset(MODEL_GEOMETRY_FIELDS[model_id]),
            sample=frozenset({"color", "albedo", "normal"}),
        )
        dataset = StereoDataset(
            dataset_manifest,
            split="train",
            verify_hashes=False,
            fields=fields,
        )
        loader = DataLoader(
            dataset,
            batch_size=1,
            shuffle=False,
            num_workers=0,
            collate_fn=stereo_collate_torch,
        )
        predictions: list[np.ndarray] = []
        sample_ids: list[str] = []
        scenes: list[str] = []
        reuse_values: list[str] = []
        with torch.inference_mode():
            for batch in loader:
                value, geometry, _ = _evaluation_model_tensors(
                    batch,
                    model_id,
                    device,
                    metadata.get("input_contract"),
                )
                output = forward_model(
                    model,
                    model_id,
                    value,
                    geometry,
                    return_debug=False,
                    input_contract=metadata.get("input_contract"),
                )
                array = output.cpu().numpy().astype(np.float32, copy=False)
                if not np.isfinite(array).all():
                    raise RuntimeError(f"{model_id} produced a non-finite output")
                predictions.append(array[0])
                sample_ids.append(str(batch["sample_id"][0]))
                scenes.append(str(batch["scene"][0]))
                reuse_values.append(str(batch["reuse"][0]))
        if reference_ids is None:
            reference_ids = sample_ids
        elif sample_ids != reference_ids:
            raise RuntimeError(f"sample ordering changed for {model_id}")
        np.savez_compressed(
            destination,
            prediction=np.stack(predictions),
            sample_id=np.asarray(sample_ids),
            scene=np.asarray(scenes),
            reuse=np.asarray(reuse_values),
        )
        artifacts.append(
            {
                "model_id": model_id,
                "checkpoint": file_record(checkpoint),
                "prediction": file_record(destination),
                "reused": False,
            }
        )
        print(f"DONE prediction {model_id}", flush=True)
        del loader, dataset, model, predictions
        torch.cuda.empty_cache()

    manifest = {
        "schema": f"tauray.stereo-oidn.{_schema_suffix()}-overfit-predictions.v1",
        "dataset_manifest": file_record(dataset_manifest),
        "baselines": {
            "inputs": file_record(prediction_root / "inputs.npz"),
            "official_oidn": file_record(prediction_root / "official-oidn.npz"),
        },
        "artifacts": artifacts,
    }
    destination = prediction_root / "predictions_manifest.json"
    destination.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(destination, flush=True)


def diagnose_source_intervention(
    root: Path,
    source: Path,
    dataset_manifest: Path,
    reference_root: Path | None = None,
    c1_root: Path | None = None,
    h4_h2_root: Path | None = None,
    h4_h2_compact_root: Path | None = None,
) -> Path:
    """Measure true cross-eye dependence while holding the target eye fixed."""

    device = torch.device("cuda")
    rows: list[dict[str, Any]] = []
    aggregates: list[dict[str, Any]] = []
    diagnostic_models = (
        *SEVEN_MODELS,
        *(model_id for model_id in EXTENSION_MODELS if model_id in MODEL_METHODS),
    )
    for model_id in diagnostic_models:
        checkpoint = checkpoint_path(
            root,
            source,
            model_id,
            reference_root,
            c1_root,
            h4_h2_root,
            h4_h2_compact_root,
        )
        state, metadata = load_checkpoint(checkpoint)
        model, _ = build_model(model_id)
        model.load_state_dict(state, strict=True)
        model.to(device).eval()
        fields = DatasetFields(
            static=frozenset({"target"}),
            geometry=frozenset(MODEL_GEOMETRY_FIELDS[model_id]),
            sample=frozenset({"color", "albedo", "normal"}),
        )
        dataset = StereoDataset(
            dataset_manifest,
            split="train",
            verify_hashes=False,
            fields=fields,
        )
        loader = DataLoader(
            dataset,
            batch_size=1,
            shuffle=False,
            num_workers=0,
            collate_fn=stereo_collate_torch,
        )
        with torch.inference_mode():
            for batch in loader:
                value, geometry, _ = _evaluation_model_tensors(
                    batch,
                    model_id,
                    device,
                    metadata.get("input_contract"),
                )
                baseline = forward_model(
                    model,
                    model_id,
                    value,
                    geometry,
                    return_debug=False,
                    input_contract=metadata.get("input_contract"),
                )
                for target_eye, eye_name in enumerate(("left", "right")):
                    source_eye = 1 - target_eye
                    intervened = value.clone()
                    intervened[:, source_eye].zero_()
                    changed = forward_model(
                        model,
                        model_id,
                        intervened,
                        geometry,
                        return_debug=False,
                        input_contract=metadata.get("input_contract"),
                    )
                    difference = (
                        changed[:, target_eye] - baseline[:, target_eye]
                    ).double()
                    base_value = baseline[:, target_eye].double()
                    mse = float(torch.mean(difference * difference).cpu())
                    rmse = math.sqrt(mse)
                    base_rms = float(
                        torch.sqrt(torch.mean(base_value * base_value)).cpu()
                    )
                    rows.append(
                        {
                            "model_id": model_id,
                            "sample_id": str(batch["sample_id"][0]),
                            "scene": str(batch["scene"][0]),
                            "reuse": str(batch["reuse"][0]),
                            "target_eye": eye_name,
                            "intervention": "zero_opposite_eye_normalized_features",
                            "mean_abs": float(torch.mean(torch.abs(difference)).cpu()),
                            "rmse": rmse,
                            "max_abs": float(torch.max(torch.abs(difference)).cpu()),
                            "relative_rmse": rmse / max(base_rms, 1.0e-12),
                        }
                    )
        model_rows = [row for row in rows if row["model_id"] == model_id]
        aggregates.append(
            {
                "model_id": model_id,
                "target_eyes": len(model_rows),
                "mean_abs": float(
                    np.mean([float(row["mean_abs"]) for row in model_rows])
                ),
                "rmse": float(np.mean([float(row["rmse"]) for row in model_rows])),
                "max_abs": float(
                    np.max([float(row["max_abs"]) for row in model_rows])
                ),
                "relative_rmse": float(
                    np.mean([float(row["relative_rmse"]) for row in model_rows])
                ),
            }
        )
        print(f"SOURCE INTERVENTION {model_id}", flush=True)
        del loader, dataset, model
        torch.cuda.empty_cache()

    evaluation = root / "evaluation"
    csv_path = evaluation / "source-intervention.csv"
    _write_csv(csv_path, rows)
    report = {
        "schema": "tauray.stereo-oidn.source-intervention.v1",
        "definition": (
            "For each target eye, hold its normalized 9-channel input and all "
            "geometry fixed, zero the opposite eye input, and compare the "
            "target-eye linear-HDR output with the unmodified forward pass."
        ),
        "checkpoint_selection": "best full-six-sample reconstruction loss",
        "aggregates": aggregates,
        "rows": rows,
        "artifact": file_record(csv_path),
    }
    destination = evaluation / "source-intervention.json"
    destination.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(destination, flush=True)
    return destination


def _method_archive(root: Path, method_id: str) -> tuple[Path, str]:
    prediction_root = root / "predictions"
    if method_id in {"noisy", "reference"}:
        return prediction_root / "inputs.npz", method_id
    if method_id == "official-oidn":
        return prediction_root / "official-oidn.npz", "prediction"
    return prediction_root / f"{method_id}.npz", "prediction"


def _eye_metrics(prediction: np.ndarray, target: np.ndarray) -> dict[str, float]:
    error = prediction.astype(np.float64) - target.astype(np.float64)
    mse = float(np.mean(error * error))
    mae = float(np.mean(np.abs(error)))
    peak = max(1.0, float(np.max(np.abs(target))))
    psnr = math.inf if mse == 0.0 else 10.0 * math.log10(peak * peak / mse)
    return {
        "mse": mse,
        "mae": mae,
        "psnr": psnr,
        "ms_ssim": 1.0
        if mse == 0.0
        else float(ms_ssim_numpy(prediction, target)),
    }


def _identity_pair_metrics() -> dict[str, float]:
    return {
        "mse": 0.0,
        "mae": 0.0,
        "psnr": math.inf,
        "ms_ssim": 1.0,
        "left_psnr": math.inf,
        "right_psnr": math.inf,
        "left_ms_ssim": 1.0,
        "right_ms_ssim": 1.0,
        "residual_bce": 0.0,
        "depth_edge_rmse": 0.0,
        "disocclusion_rmse": 0.0,
        "glossy_rmse": 0.0,
    }


def _dataset_metric_inputs(
    dataset_manifest: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, np.ndarray]]]:
    manifest = json.loads(dataset_manifest.read_text(encoding="utf-8"))
    rows = list(manifest["samples"])
    geometry_values: list[dict[str, np.ndarray]] = []
    for sample in rows:
        with np.load(
            dataset_manifest.parent / sample["geometry_archive"]["path"],
            allow_pickle=False,
        ) as archive:
            geometry = {
                name: np.asarray(archive[name], dtype=np.float32)
                for name in (
                    "target_to_source_grid",
                    "target_to_source_mask",
                    "depth",
                )
            }
        with np.load(
            dataset_manifest.parent / sample["sample_archive"]["path"],
            allow_pickle=False,
        ) as archive:
            geometry["material"] = np.asarray(archive["material"], dtype=np.float32)
        geometry_values.append(geometry)
    return rows, geometry_values


def _write_csv(path: Path, rows: list[Mapping[str, Any]]) -> None:
    if not rows:
        raise RuntimeError(f"cannot write an empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        for name in row:
            if name not in fieldnames:
                fieldnames.append(name)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _internal_aggregate_lookup(
    root: Path,
    reference_root: Path | None = None,
    c1_root: Path | None = None,
    h4_h2_root: Path | None = None,
    h4_h2_compact_root: Path | None = None,
) -> dict[tuple[str, str], dict[str, Any]]:
    paths = []
    if reference_root is not None:
        paths.append(
            reference_root / "evaluation" / "stereo-internal" / "summary.json"
        )
    if c1_root is not None:
        paths.append(
            c1_root / "evaluation" / "c1-internal" / "summary.json"
        )
    if h4_h2_root is not None:
        paths.append(
            h4_h2_root / "evaluation" / "h4-h2-internal" / "summary.json"
        )
    if h4_h2_compact_root is not None:
        paths.append(
            h4_h2_compact_root
            / "evaluation"
            / "h4-h2-compact-internal"
            / "summary.json"
        )
    paths.extend(
        (
            root / "evaluation" / "stereo-internal" / "summary.json",
            root / "evaluation" / "c1-internal" / "summary.json",
            root / "evaluation" / "h2-internal" / "summary.json",
            root / "evaluation" / "h4-h2-internal" / "summary.json",
            root / "evaluation" / "h4-h2-compact-internal" / "summary.json",
        )
    )
    result: dict[tuple[str, str], dict[str, Any]] = {}
    for path in paths:
        if not path.is_file():
            continue
        report = json.loads(path.read_text(encoding="utf-8"))
        for row in report.get("aggregates", []):
            result[(str(row["model_id"]), str(row["reuse"]))] = dict(row)
    return result


def _mean_numeric(rows: Iterable[Mapping[str, Any]], name: str) -> float:
    values = [float(row[name]) for row in rows]
    finite = [value for value in values if math.isfinite(value)]
    if any(math.isinf(value) for value in values):
        return math.inf
    return float(np.mean(finite)) if finite else float("nan")


def _factorial_effects(
    aggregates: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    states = {
        "0": "mono",
        "A": "decision",
        "B": "adapter-h4",
        "C": "centered-h8-h16-splat",
        "AB": "decision-adapter-h4",
        "AC": "decision-centered-h8-h16-splat",
        "BC": "adapter-h4-centered-h8-h16-splat",
        "ABC": "decision-adapter-h4-centered-h8-h16-splat",
    }
    lookup = {
        (str(row["method_id"]), str(row["reuse"])): row for row in aggregates
    }
    output: list[dict[str, Any]] = []
    for reuse in ("off", "on", "all"):
        for metric in ("psnr", "ms_ssim", "negative_mse"):
            y = {}
            for state, method in states.items():
                row = lookup[(method, reuse)]
                y[state] = (
                    -float(row["mse"])
                    if metric == "negative_mse"
                    else float(row[metric])
                )
            effects = {
                "A_main": np.mean([y["A"], y["AB"], y["AC"], y["ABC"]])
                - np.mean([y["0"], y["B"], y["C"], y["BC"]]),
                "B_main": np.mean([y["B"], y["AB"], y["BC"], y["ABC"]])
                - np.mean([y["0"], y["A"], y["C"], y["AC"]]),
                "C_main": np.mean([y["C"], y["AC"], y["BC"], y["ABC"]])
                - np.mean([y["0"], y["A"], y["B"], y["AB"]]),
                "AB_interaction": y["AB"] - y["A"] - y["B"] + y["0"],
                "AC_interaction": y["AC"] - y["A"] - y["C"] + y["0"],
                "BC_interaction": y["BC"] - y["B"] - y["C"] + y["0"],
                "ABC_interaction": (
                    y["ABC"]
                    - y["AB"]
                    - y["AC"]
                    - y["BC"]
                    + y["A"]
                    + y["B"]
                    + y["C"]
                    - y["0"]
                ),
            }
            for effect, value in effects.items():
                output.append(
                    {
                        "reuse": reuse,
                        "metric": metric,
                        "effect": effect,
                        "value": float(value),
                        "positive_is_better": True,
                    }
                )
    return output


def summarize(
    root: Path,
    dataset_manifest: Path,
    reference_root: Path | None = None,
    c1_root: Path | None = None,
    h4_h2_root: Path | None = None,
    h4_h2_compact_root: Path | None = None,
) -> None:
    inputs_path = root / "predictions" / "inputs.npz"
    with np.load(inputs_path, allow_pickle=False) as inputs:
        references = np.asarray(inputs["reference"], dtype=np.float32)
        scenes = [str(value) for value in inputs["scene"]]
        reuse_values = [str(value) for value in inputs["reuse"]]
    samples, geometries = _dataset_metric_inputs(dataset_manifest)
    sample_ids = [str(sample["id"]) for sample in samples]
    if scenes != [str(sample["scene"]) for sample in samples]:
        raise RuntimeError("input archive scene order differs from dataset manifest")
    if reuse_values != [str(sample["reuse"]) for sample in samples]:
        raise RuntimeError("input archive reuse order differs from dataset manifest")

    per_eye: list[dict[str, Any]] = []
    per_pair: list[dict[str, Any]] = []
    for method_id in METHODS:
        path, field = _method_archive(root, method_id)
        with np.load(path, allow_pickle=False) as archive:
            predictions = np.asarray(archive[field], dtype=np.float32)
            if "sample_id" in archive.files:
                output_ids = [str(value) for value in archive["sample_id"]]
                if output_ids != sample_ids:
                    raise RuntimeError(f"sample ordering differs for {method_id}")
        if predictions.shape != references.shape:
            raise RuntimeError(
                f"{method_id} shape {predictions.shape} != {references.shape}"
            )
        for index, sample_id in enumerate(sample_ids):
            pair = (
                _identity_pair_metrics()
                if method_id == "reference"
                else sample_metrics(
                    predictions[index], references[index], geometries[index]
                )
            )
            per_pair.append(
                {
                    "method_id": method_id,
                    "method": LABELS[method_id],
                    "sample_id": sample_id,
                    "scene": scenes[index],
                    "reuse": reuse_values[index],
                    **pair,
                }
            )
            for eye, eye_name in enumerate(("left", "right")):
                eye_metric = (
                    {"mse": 0.0, "mae": 0.0, "psnr": math.inf, "ms_ssim": 1.0}
                    if method_id == "reference"
                    else _eye_metrics(
                        predictions[index, eye], references[index, eye]
                    )
                )
                per_eye.append(
                    {
                        "method_id": method_id,
                        "method": LABELS[method_id],
                        "sample_id": sample_id,
                        "scene": scenes[index],
                        "reuse": reuse_values[index],
                        "eye": eye_name,
                        **eye_metric,
                    }
                )
        print(f"METRICS {method_id}", flush=True)
        del predictions

    internal = _internal_aggregate_lookup(
        root,
        reference_root,
        c1_root,
        h4_h2_root,
        h4_h2_compact_root,
    )
    aggregates: list[dict[str, Any]] = []
    for method_id in METHODS:
        method_rows = [row for row in per_pair if row["method_id"] == method_id]
        for reuse in ("off", "on", "all"):
            selected = (
                method_rows
                if reuse == "all"
                else [row for row in method_rows if row["reuse"] == reuse]
            )
            row: dict[str, Any] = {
                "method_id": method_id,
                "method": LABELS[method_id],
                "role": (
                    "reference"
                    if method_id == "reference"
                    else "evaluated_output"
                ),
                "reuse": reuse,
                "samples": len(selected),
            }
            for name in NUMERIC_METRICS:
                row[name] = _mean_numeric(selected, name)
            internal_id = "no-denoise" if method_id == "noisy" else method_id
            internal_row = internal.get((internal_id, reuse), {})
            if not internal_row and reuse == "all":
                internal_parts = [
                    internal.get((internal_id, value), {})
                    for value in ("off", "on")
                ]
                if all(internal_parts):
                    internal_row = {
                        name: float(
                            np.mean([float(part[name]) for part in internal_parts])
                        )
                        for name in internal_parts[0]
                        if all(
                            name in part
                            and isinstance(part[name], (int, float))
                            for part in internal_parts
                        )
                    }
            for name in (
                "swap_error",
                "gate_mean",
                "gate_p95",
                "gate_open_fraction",
                "decision_best_hard_route_mse",
                "decision_best_hard_route_delta_mse",
                "inference_ms",
                "peak_vram_mb",
            ):
                row[name] = float(internal_row.get(name, float("nan")))
            aggregates.append(row)

    aggregate_lookup = {
        (str(row["method_id"]), str(row["reuse"])): row for row in aggregates
    }
    for row in aggregates:
        reuse = str(row["reuse"])
        row["psnr_delta_vs_noisy"] = (
            float(row["psnr"])
            - float(aggregate_lookup[("noisy", reuse)]["psnr"])
            if row["method_id"] != "reference"
            else float("nan")
        )
        row["psnr_delta_vs_mono"] = (
            float(row["psnr"])
            - float(aggregate_lookup[("mono", reuse)]["psnr"])
            if row["method_id"] not in {"reference", "mono"}
            else (0.0 if row["method_id"] == "mono" else float("nan"))
        )

    factorial = _factorial_effects(aggregates)
    evaluation = root / "evaluation"
    _write_csv(evaluation / "per-eye.csv", per_eye)
    _write_csv(evaluation / "per-pair.csv", per_pair)
    _write_csv(evaluation / "aggregate.csv", aggregates)
    _write_csv(evaluation / "factorial-effects.csv", factorial)
    comparison = {
        "schema": f"tauray.stereo-oidn.{_schema_suffix()}-overfit-comparison.v1",
        "dataset_manifest": file_record(dataset_manifest),
        "resolution": {"width": 1280, "height": 720},
        "reference_spp": 4096,
        "samples": 6,
        "eyes": 12,
        "methods": list(METHODS),
        "evaluated_outputs": len(METHODS) - 1,
        "reference_is_ranked": False,
        "aggregation": "mean of stereo-pair metrics over selected samples",
        "aggregates": aggregates,
        "factorial_effects": factorial,
        "artifacts": {
            name: file_record(evaluation / filename)
            for name, filename in (
                ("per_eye", "per-eye.csv"),
                ("per_pair", "per-pair.csv"),
                ("aggregate", "aggregate.csv"),
                ("factorial", "factorial-effects.csv"),
            )
        },
    }
    comparison_path = evaluation / "comparison.json"
    comparison_path.write_text(
        json.dumps(comparison, indent=2, ensure_ascii=False, allow_nan=True) + "\n",
        encoding="utf-8",
    )
    _write_markdown_report(root, aggregate_lookup, factorial)
    print(comparison_path, flush=True)


def _write_markdown_report(
    root: Path,
    lookup: Mapping[tuple[str, str], Mapping[str, Any]],
    factorial: list[Mapping[str, Any]],
) -> None:
    lines = [
        f"# Kitchen 720p {_extension_title()} stereo OIDN overfit comparison",
        "",
        "Training-set capacity experiment: 3 camera poses × Stereo ReSTIR reuse off/on, 4096 spp reference. Exact-center models are excluded.",
        "",
        "| Method | PSNR all | Reuse off | Reuse on | MS-SSIM | MAE | ΔPSNR vs Mono |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for method_id in METHODS[:-1]:
        all_row = lookup[(method_id, "all")]
        off_row = lookup[(method_id, "off")]
        on_row = lookup[(method_id, "on")]
        lines.append(
            f"| {LABELS[method_id]} | {float(all_row['psnr']):.3f} | "
            f"{float(off_row['psnr']):.3f} | {float(on_row['psnr']):.3f} | "
            f"{float(all_row['ms_ssim']):.6f} | {float(all_row['mae']):.6f} | "
            f"{float(all_row['psnr_delta_vs_mono']):+.3f} |"
        )
    lines.extend(
        (
            "",
            "## Image and experiment parameters",
            "",
            "| Parameter | Value |",
            "|---|---|",
            "| Resolution | 1280 × 720 per eye |",
            "| Samples | 3 poses × reuse off/on = 6 stereo pairs |",
            "| Reference | 4096 spp |",
            "| Training | 50 epochs × 6 pairs = 300 updates |",
            "| Metric domain | Unmodified linear HDR |",
            "| Display exposure | 1.0561335242 |",
            "| Display transform | Reinhard x/(1+x), linear-to-sRGB, Lanczos |",
        )
    )
    if C1_MODEL in MODEL_METHODS:
        lines.append("| C1 centered trunk | H/4 split, 48-channel centered latent; local H/2 and H/1 skips |")
    if H2_MODEL in MODEL_METHODS:
        lines.append("| H2 centered trunk | H/2 split, 32-channel centered latent; local H/1 skip |")
    if H4_H2_MODEL in MODEL_METHODS:
        lines.append("| H4→H2 transfer | H/2 × 64 channels, uncompressed (H/4 centering) |")
    if H4_H2_COMPACT_MODEL in MODEL_METHODS:
        lines.append("| H4→H2-C latent | H/2 × 16 channels (H/4 centering) |")
    lines.extend(("", "## Factorial PSNR effects", ""))
    for row in factorial:
        if row["reuse"] == "all" and row["metric"] == "psnr":
            lines.append(f"- {row['effect']}: {float(row['value']):+.6f} dB")
    lines.extend(
        (
            "",
            "Reference is shown in the comparison image as ground truth and is not ranked. Metrics are computed on unmodified linear HDR; the PNG uses one fixed display transform.",
            "",
        )
    )
    destination = root / "report" / "overfit-report.md"
    destination.write_text("\n".join(lines), encoding="utf-8")


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    name = "seguisb.ttf" if bold else "segoeui.ttf"
    return ImageFont.truetype(str(Path(r"C:\Windows\Fonts") / name), size)


def _tonemap(value: np.ndarray, size: tuple[int, int]) -> Image.Image:
    linear = np.moveaxis(np.maximum(value.astype(np.float64), 0.0), 0, -1)
    linear *= EXPOSURE
    mapped = linear / (1.0 + linear)
    srgb = np.where(
        mapped <= 0.0031308,
        12.92 * mapped,
        1.055 * np.power(mapped, 1.0 / 2.4) - 0.055,
    )
    image = Image.fromarray(
        np.uint8(np.rint(np.clip(srgb, 0.0, 1.0) * 255.0))
    )
    return image.resize(size, Image.Resampling.LANCZOS)


def _center_text(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    text: str,
    font: ImageFont.FreeTypeFont,
    fill: tuple[int, int, int],
) -> None:
    bounds = draw.multiline_textbbox((0, 0), text, font=font, align="center", spacing=2)
    width = bounds[2] - bounds[0]
    height = bounds[3] - bounds[1]
    x = (box[0] + box[2] - width) // 2
    y = (box[1] + box[3] - height) // 2 - bounds[1]
    draw.multiline_text((x, y), text, font=font, fill=fill, align="center", spacing=2)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def visualize(root: Path) -> Path:
    aggregate_rows = _read_csv(root / "evaluation" / "aggregate.csv")
    pair_rows = _read_csv(root / "evaluation" / "per-pair.csv")
    factorial_rows = _read_csv(root / "evaluation" / "factorial-effects.csv")
    aggregates = {
        (row["method_id"], row["reuse"]): row for row in aggregate_rows
    }
    pairs = {
        (row["method_id"], row["scene"], row["reuse"]): row
        for row in pair_rows
    }
    with np.load(root / "predictions" / "inputs.npz", allow_pickle=False) as archive:
        scenes = [str(value) for value in archive["scene"]]
        reuse_values = [str(value) for value in archive["reuse"]]
    row_keys = [
        (scene, reuse)
        for scene in ("kitchen-center", "kitchen-left", "kitchen-right")
        for reuse in ("off", "on")
    ]
    indices = {
        key: next(
            index
            for index, value in enumerate(zip(scenes, reuse_values))
            if value == key
        )
        for key in row_keys
    }

    paper = (247, 249, 252)
    ink = (28, 35, 45)
    muted = (87, 98, 113)
    border = (128, 137, 151)
    group_colors = {
        "baseline": (95, 104, 118),
        "single": (45, 116, 218),
        "combo": (227, 126, 34),
        "c1": (132, 78, 190),
        "h2": (13, 148, 136),
        "hybrid": (0, 132, 122),
        "reference": (30, 37, 47),
    }
    eye_w, eye_h, eye_gap = 236, 133, 4
    cell_w, cell_h = eye_w * 2 + eye_gap, 169
    col_gap, row_gap = 8, 12
    left, top = 188, 154
    table_top = top + len(row_keys) * cell_h + (len(row_keys) - 1) * row_gap + 48
    width = left + len(METHODS) * cell_w + (len(METHODS) - 1) * col_gap + 24
    height = table_top + 330
    canvas = Image.new("RGB", (width, height), paper)
    draw = ImageDraw.Draw(canvas)
    title_font = _font(33, True)
    subtitle_font = _font(18)
    header_font = _font(16, True)
    small_font = _font(14)
    tiny_font = _font(12)
    body_font = _font(15)
    body_bold = _font(15, True)

    draw.text(
        (24, 16),
        f"Kitchen 720p — {_extension_title()} stereo OIDN overfit comparison",
        font=title_font,
        fill=ink,
    )
    draw.text(
        (25, 61),
        "3 poses × reuse off/on · each tile is Left | Right · 4096 spp reference · exact-center models excluded",
        font=subtitle_font,
        fill=muted,
    )
    draw.text(
        (25, 89),
        "Tile metrics: stereo-pair linear-HDR PSNR / MS-SSIM / MAE. Display transform is fixed globally.",
        font=small_font,
        fill=muted,
    )

    for column, method_id in enumerate(METHODS):
        x = left + column * (cell_w + col_gap)
        if method_id == "reference":
            subtitle = "4096 spp GT"
            group = "reference"
        else:
            row = aggregates[(method_id, "all")]
            subtitle = f"{float(row['psnr']):.3f} dB · {float(row['ms_ssim']):.6f}"
            group = (
                "baseline"
                if method_id in {"noisy", "official-oidn", "mono"}
                else "hybrid"
                if method_id == H4_H2_COMPACT_MODEL
                else "h2"
                if method_id == H2_MODEL
                else "c1"
                if method_id == C1_MODEL
                else "single"
                if method_id in SEVEN_MODELS[:3]
                else "combo"
            )
        draw.rectangle((x, 116, x + cell_w, 121), fill=group_colors[group])
        _center_text(
            draw,
            (x, 121, x + cell_w, top - 4),
            f"{LABELS[method_id]}\n{subtitle}",
            header_font,
            ink,
        )

    for row_index, (scene, reuse) in enumerate(row_keys):
        y = top + row_index * (cell_h + row_gap)
        _center_text(
            draw,
            (8, y, left - 12, y + cell_h),
            f"{scene.removeprefix('kitchen-').title()}\nReuse {reuse}",
            body_bold,
            ink,
        )
        sample = indices[(scene, reuse)]
        for column, method_id in enumerate(METHODS):
            x = left + column * (cell_w + col_gap)
            path, field = _method_archive(root, method_id)
            with np.load(path, allow_pickle=False) as archive:
                value = np.asarray(archive[field][sample], dtype=np.float32)
            for eye in range(2):
                eye_x = x + eye * (eye_w + eye_gap)
                canvas.paste(_tonemap(value[eye], (eye_w, eye_h)), (eye_x, y))
                draw.rectangle(
                    (eye_x, y, eye_x + eye_w - 1, y + eye_h - 1),
                    outline=border,
                    width=1,
                )
                if method_id == "reference":
                    overlay = "GT"
                else:
                    row = pairs[(method_id, scene, reuse)]
                    score = float(row["left_psnr" if eye == 0 else "right_psnr"])
                    overlay = f"{'L' if eye == 0 else 'R'} {score:.2f} dB"
                bounds = draw.textbbox((0, 0), overlay, font=tiny_font)
                overlay_w = bounds[2] - bounds[0] + 12
                overlay_h = bounds[3] - bounds[1] + 7
                draw.rectangle(
                    (eye_x + 5, y + 5, eye_x + 5 + overlay_w, y + 5 + overlay_h),
                    fill=(0, 0, 0),
                )
                draw.text(
                    (eye_x + 11, y + 8 - bounds[1]),
                    overlay,
                    font=tiny_font,
                    fill=(255, 255, 255),
                )
            if method_id == "reference":
                metric_text = "Ground truth · not ranked"
            else:
                row = pairs[(method_id, scene, reuse)]
                metric_text = (
                    f"{float(row['psnr']):.2f} dB · "
                    f"{float(row['ms_ssim']):.5f} · MAE {float(row['mae']):.4f}"
                )
            _center_text(
                draw,
                (x, y + eye_h, x + cell_w, y + cell_h),
                metric_text,
                tiny_font,
                ink,
            )
            del value

    draw.line((24, table_top - 20, width - 24, table_top - 20), fill=(205, 211, 220), width=2)
    draw.text((24, table_top), "Aggregate image metrics", font=header_font, fill=ink)
    table_methods = METHODS[:-1]
    rows_per_block = math.ceil(len(table_methods) / 2)
    block_w = (width - 72) // 2
    headers = ("Method", "All", "Off", "On", "MS-SSIM", "MAE", "ΔMono")
    col_x = (0, 235, 335, 435, 535, 665, 785)
    for block in range(2):
        x0 = 24 + block * (block_w + 24)
        for index, name in enumerate(headers):
            draw.text((x0 + col_x[index], table_top + 35), name, font=body_bold, fill=muted)
        selected = table_methods[
            block * rows_per_block : (block + 1) * rows_per_block
        ]
        for row_index, method_id in enumerate(selected):
            y = table_top + 66 + row_index * 30
            all_row = aggregates[(method_id, "all")]
            values = (
                LABELS[method_id],
                f"{float(all_row['psnr']):.3f}",
                f"{float(aggregates[(method_id, 'off')]['psnr']):.3f}",
                f"{float(aggregates[(method_id, 'on')]['psnr']):.3f}",
                f"{float(all_row['ms_ssim']):.6f}",
                f"{float(all_row['mae']):.5f}",
                f"{float(all_row['psnr_delta_vs_mono']):+.3f}",
            )
            for index, value in enumerate(values):
                draw.text((x0 + col_x[index], y), value, font=body_font, fill=ink)

    psnr_effects = {
        row["effect"]: float(row["value"])
        for row in factorial_rows
        if row["reuse"] == "all" and row["metric"] == "psnr"
    }
    effect_text = " · ".join(
        f"{name.replace('_interaction', '')} {psnr_effects[name]:+.3f} dB"
        for name in (
            "AB_interaction",
            "AC_interaction",
            "BC_interaction",
            "ABC_interaction",
        )
    )
    draw.text(
        (24, height - 66),
        "Factorial PSNR interactions: " + effect_text,
        font=body_bold,
        fill=ink,
    )
    draw.text(
        (24, height - 36),
        "Display only: exposure 1.0561335242 · Reinhard x/(1+x) · linear-to-sRGB · Lanczos. Metrics use unmodified linear HDR.",
        font=small_font,
        fill=muted,
    )

    output = root / "visuals" / "overall-comparison.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output, optimize=True)
    preview = root / "visuals" / "overall-comparison-preview.png"
    preview_height = round(canvas.height * 2048 / canvas.width)
    canvas.resize((2048, preview_height), Image.Resampling.LANCZOS).save(
        preview, optimize=True
    )
    manifest = {
        "schema": f"tauray.stereo-oidn.{_schema_suffix()}-overfit-visuals.v1",
        "methods": list(METHODS),
        "rows": [f"{scene}/{reuse}" for scene, reuse in row_keys],
        "display": {
            "exposure": EXPOSURE,
            "tonemap": "reinhard-x-over-one-plus-x",
            "encoding": "linear-to-srgb",
        },
        "overall": file_record(output),
        "preview": file_record(preview),
    }
    destination = root / "visuals" / "visuals_manifest.json"
    destination.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(output, flush=True)
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command",
        choices=("predict", "diagnose", "summarize", "visualize", "all"),
    )
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--include-c1", action="store_true")
    parser.add_argument("--include-h2", action="store_true")
    parser.add_argument("--include-h4-h2", action="store_true")
    parser.add_argument("--include-h4-h2-compact", action="store_true")
    parser.add_argument(
        "--reference-root", type=Path, default=DEFAULT_REFERENCE_ROOT
    )
    parser.add_argument("--c1-root", type=Path, default=DEFAULT_C1_ROOT)
    parser.add_argument("--h4-h2-root", type=Path, default=DEFAULT_H4_H2_ROOT)
    parser.add_argument(
        "--h4-h2-compact-root",
        type=Path,
        default=DEFAULT_H4_H2_COMPACT_ROOT,
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    source = args.source.resolve()
    dataset = args.dataset.resolve()
    configure_methods(
        include_c1=args.include_c1,
        include_h2=args.include_h2,
        include_h4_h2=args.include_h4_h2,
        include_h4_h2_compact=args.include_h4_h2_compact,
    )
    extended = (
        args.include_c1
        or args.include_h2
        or args.include_h4_h2
        or args.include_h4_h2_compact
    )
    reference_root = args.reference_root.resolve() if extended else None
    c1_root = args.c1_root.resolve() if args.include_c1 else None
    h4_h2_root = args.h4_h2_root.resolve() if args.include_h4_h2 else None
    h4_h2_compact_root = (
        args.h4_h2_compact_root.resolve()
        if args.include_h4_h2_compact
        else None
    )
    if args.command in {"predict", "all"}:
        predict(
            root,
            source,
            dataset,
            reference_root,
            c1_root,
            h4_h2_root,
            h4_h2_compact_root,
        )
    if args.command in {"diagnose", "all"}:
        diagnose_source_intervention(
            root,
            source,
            dataset,
            reference_root,
            c1_root,
            h4_h2_root,
            h4_h2_compact_root,
        )
    if args.command in {"summarize", "all"}:
        summarize(
            root,
            dataset,
            reference_root,
            c1_root,
            h4_h2_root,
            h4_h2_compact_root,
        )
    if args.command in {"visualize", "all"}:
        visualize(root)


if __name__ == "__main__":
    main()
