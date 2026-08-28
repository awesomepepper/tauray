#!/usr/bin/env python3
"""Evaluate native OIDN, mono fine-tuning and seven stereo models on a rig dataset."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import site
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch

try:
    from PIL import Image, ImageDraw, ImageFont
except ModuleNotFoundError:
    site.addsitedir(str(Path(sys.base_prefix) / "Lib" / "site-packages"))
    from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import DataLoader

from stereo_oidn.dataset import (
    DatasetFields,
    StereoDataset,
    stereo_collate_torch,
    verify_dataset_archives,
)
from stereo_oidn.evaluate import (
    MODEL_GEOMETRY_FIELDS,
    _evaluation_model_tensors,
    ms_ssim_numpy,
    sample_metrics,
)
from stereo_oidn.io import load_checkpoint, read_manifest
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
MODEL_METHODS = ("mono", *SEVEN_MODELS)
METHODS = ("noisy", "official-oidn", *MODEL_METHODS, "reference")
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
    "reference": "Reference",
}
METRIC_FIELDS = (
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


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def file_record(path: Path) -> dict[str, Any]:
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path)}


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise RuntimeError(f"cannot write an empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for name in row:
            if name not in fields:
                fields.append(name)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def save_npz(path: Path, **arrays: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    os.replace(temporary, path)


def archive_is_current(
    path: Path,
    *,
    dataset_sha256: str,
    sample_ids: Sequence[str],
    source_sha256: str | None = None,
) -> bool:
    if not path.is_file():
        return False
    try:
        with np.load(path, allow_pickle=False) as archive:
            if str(archive["dataset_sha256"].item()) != dataset_sha256:
                return False
            if [str(value) for value in archive["sample_id"]] != list(sample_ids):
                return False
            if source_sha256 is not None and (
                str(archive["source_sha256"].item()) != source_sha256
            ):
                return False
            field = "noisy" if "noisy" in archive.files else "prediction"
            return bool(np.isfinite(archive[field]).all())
    except (KeyError, OSError, ValueError):
        return False


def tier_for_scene(scene: str) -> str:
    lowered = scene.lower()
    if "d1" in lowered:
        return "D1"
    if "d2" in lowered:
        return "D2"
    return "other"


def selected_records(dataset_manifest: Path, split: str) -> list[dict[str, Any]]:
    manifest = read_manifest(dataset_manifest, "tauray.stereo-oidn.dataset.v1")
    records = [dict(sample) for sample in manifest["samples"] if sample["split"] == split]
    if not records:
        raise RuntimeError(f"dataset split {split!r} is empty")
    return records


def prepare_inputs(
    root: Path,
    dataset_manifest: Path,
    split: str,
    records: Sequence[Mapping[str, Any]],
) -> Path:
    destination = root / "predictions" / "inputs.npz"
    dataset_digest = sha256(dataset_manifest)
    sample_ids = [str(record["id"]) for record in records]
    if archive_is_current(
        destination, dataset_sha256=dataset_digest, sample_ids=sample_ids
    ):
        print(f"SKIP inputs: {destination}", flush=True)
        return destination
    if destination.exists():
        raise RuntimeError(f"refusing to replace stale input archive: {destination}")
    fields = DatasetFields(
        static=frozenset({"target"}),
        sample=frozenset({"color", "albedo", "normal"}),
    )
    dataset = StereoDataset(
        dataset_manifest,
        split=split,
        verify_hashes=True,
        fields=fields,
    )
    if [str(sample["id"]) for sample in dataset.samples] != sample_ids:
        raise RuntimeError("dataset ordering differs from selected manifest records")
    noisy, reference, albedo, normal = [], [], [], []
    for index in range(len(dataset)):
        item = dataset[index]
        for name, output in (
            ("color", noisy),
            ("target", reference),
            ("albedo", albedo),
            ("normal", normal),
        ):
            value = np.asarray(item[name], dtype=np.float32)
            if not np.isfinite(value).all():
                raise RuntimeError(f"{sample_ids[index]} has non-finite {name}")
            output.append(value)
    save_npz(
        destination,
        noisy=np.stack(noisy),
        reference=np.stack(reference),
        albedo=np.stack(albedo),
        normal=np.stack(normal),
        sample_id=np.asarray(sample_ids),
        scene=np.asarray([str(record["scene"]) for record in records]),
        frame=np.asarray([int(record["frame"]) for record in records], dtype=np.int32),
        reuse=np.asarray([str(record["reuse"]) for record in records]),
        tier=np.asarray([tier_for_scene(str(record["scene"])) for record in records]),
        dataset_sha256=np.asarray(dataset_digest),
    )
    print(f"DONE inputs: {destination}", flush=True)
    return destination


def write_pfm(path: Path, chw: np.ndarray) -> None:
    value = np.asarray(chw, dtype=np.float32)
    if value.ndim != 3 or value.shape[0] != 3 or not np.isfinite(value).all():
        raise ValueError(f"PFM input must be finite [3,H,W], got {value.shape}")
    hwc = np.ascontiguousarray(value.transpose(1, 2, 0)[::-1], dtype="<f4")
    height, width, _ = hwc.shape
    with path.open("wb") as stream:
        stream.write(f"PF\n{width} {height}\n-1.0\n".encode("ascii"))
        stream.write(hwc.tobytes(order="C"))


def read_pfm(path: Path) -> np.ndarray:
    with path.open("rb") as stream:
        if stream.readline().strip() != b"PF":
            raise ValueError(f"expected RGB PFM: {path}")
        dimensions = stream.readline().split()
        if len(dimensions) != 2:
            raise ValueError(f"invalid PFM dimensions: {path}")
        width, height = map(int, dimensions)
        scale = float(stream.readline())
        payload = stream.read()
    expected = width * height * 3 * 4
    if len(payload) != expected:
        raise ValueError(f"PFM payload mismatch: {path}")
    dtype = "<f4" if scale < 0 else ">f4"
    hwc = np.frombuffer(payload, dtype=dtype).reshape(height, width, 3)[::-1]
    return np.ascontiguousarray(hwc.transpose(2, 0, 1), dtype=np.float32)


def predict_official_oidn(
    root: Path,
    inputs_path: Path,
    oidn_exe: Path,
    dataset_manifest: Path,
) -> tuple[Path, dict[str, Any]]:
    destination = root / "predictions" / "official-oidn.npz"
    dataset_digest = sha256(dataset_manifest)
    executable_digest = sha256(oidn_exe)
    with np.load(inputs_path, allow_pickle=False) as archive:
        sample_ids = [str(value) for value in archive["sample_id"]]
        scenes = np.asarray(archive["scene"])
        frames = np.asarray(archive["frame"])
        reuse = np.asarray(archive["reuse"])
        color = np.asarray(archive["noisy"], dtype=np.float32)
        albedo = np.asarray(archive["albedo"], dtype=np.float32)
        normal = np.asarray(archive["normal"], dtype=np.float32)
    if archive_is_current(
        destination,
        dataset_sha256=dataset_digest,
        sample_ids=sample_ids,
        source_sha256=executable_digest,
    ):
        print(f"SKIP official OIDN: {destination}", flush=True)
        return destination, {"reused": True, "mean_pair_ms": float("nan")}
    if destination.exists():
        raise RuntimeError(f"refusing to replace stale prediction: {destination}")
    listing = subprocess.run(
        [str(oidn_exe), "--list_devices", "--verbose", "2"],
        check=True,
        capture_output=True,
        text=True,
    )
    log_lines = [listing.stdout, listing.stderr]
    predictions: list[np.ndarray] = []
    pair_seconds: list[float] = []
    work_parent = root / "work"
    work_parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="native-oidn-", dir=work_parent) as value:
        work = Path(value)
        for sample_index, sample_id in enumerate(sample_ids):
            output = np.empty_like(color[sample_index])
            started_pair = time.perf_counter()
            for eye in range(2):
                stem = f"s{sample_index:04d}-e{eye}"
                paths = {
                    "color": work / f"{stem}-color.pfm",
                    "albedo": work / f"{stem}-albedo.pfm",
                    "normal": work / f"{stem}-normal.pfm",
                    "output": work / f"{stem}-output.pfm",
                }
                write_pfm(paths["color"], color[sample_index, eye])
                write_pfm(paths["albedo"], albedo[sample_index, eye])
                write_pfm(paths["normal"], normal[sample_index, eye])
                command = [
                    str(oidn_exe),
                    "--device",
                    "0",
                    "--filter",
                    "RT",
                    "--hdr",
                    str(paths["color"]),
                    "--alb",
                    str(paths["albedo"]),
                    "--nrm",
                    str(paths["normal"]),
                    "--clean_aux",
                    "--quality",
                    "balanced",
                    "--type",
                    "float",
                    "--output",
                    str(paths["output"]),
                    "--verbose",
                    "2",
                ]
                completed = subprocess.run(
                    command, check=False, capture_output=True, text=True
                )
                log_lines.append(
                    "COMMAND " + subprocess.list2cmdline(command) + "\n"
                    + completed.stdout
                    + completed.stderr
                )
                if completed.returncode:
                    raise RuntimeError(
                        f"official OIDN failed for {sample_id}/eye-{eye}: "
                        f"{completed.returncode}"
                    )
                output[eye] = read_pfm(paths["output"])
            pair_seconds.append(time.perf_counter() - started_pair)
            if not np.isfinite(output).all():
                raise RuntimeError(f"official OIDN produced non-finite {sample_id}")
            predictions.append(output)
            print(f"OIDN {sample_index + 1}/{len(sample_ids)} {sample_id}", flush=True)
    save_npz(
        destination,
        prediction=np.stack(predictions),
        sample_id=np.asarray(sample_ids),
        scene=scenes,
        frame=frames,
        reuse=reuse,
        dataset_sha256=np.asarray(dataset_digest),
        source_sha256=np.asarray(executable_digest),
    )
    log_path = root / "logs" / "official-oidn.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("\n".join(log_lines), encoding="utf-8")
    return destination, {
        "reused": False,
        "mean_pair_ms": float(np.mean(pair_seconds) * 1000.0),
        "log": file_record(log_path),
        "configuration": {
            "filter": "RT",
            "quality": "balanced",
            "hdr": True,
            "cleanAux": True,
            "builtin_official_weights": True,
            "device": 0,
        },
    }


def checkpoint_path(
    model_id: str, *, mono_root: Path, seven_root: Path
) -> Path:
    root = mono_root if model_id == "mono" else seven_root
    return root / "training" / model_id / "best.safetensors"


def predict_model(
    root: Path,
    dataset_manifest: Path,
    split: str,
    records: Sequence[Mapping[str, Any]],
    *,
    model_id: str,
    checkpoint: Path,
    device: torch.device,
) -> tuple[Path, dict[str, Any]]:
    destination = root / "predictions" / f"{model_id}.npz"
    dataset_digest = sha256(dataset_manifest)
    checkpoint_digest = sha256(checkpoint)
    sample_ids = [str(record["id"]) for record in records]
    if archive_is_current(
        destination,
        dataset_sha256=dataset_digest,
        sample_ids=sample_ids,
        source_sha256=checkpoint_digest,
    ):
        print(f"SKIP {model_id}: {destination}", flush=True)
        return destination, {"reused": True, "mean_pair_ms": float("nan")}
    if destination.exists():
        raise RuntimeError(f"refusing to replace stale prediction: {destination}")
    state, metadata = load_checkpoint(checkpoint)
    if str(metadata.get("model_id")) != model_id:
        raise RuntimeError(f"checkpoint model ID mismatch: {checkpoint}")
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
        split=split,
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
    predictions, elapsed = [], []
    output_ids: list[str] = []
    torch.cuda.reset_peak_memory_stats(device) if device.type == "cuda" else None
    with torch.inference_mode():
        for batch_index, batch in enumerate(loader):
            value, geometry, _ = _evaluation_model_tensors(
                batch, model_id, device, metadata.get("input_contract")
            )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            started = time.perf_counter()
            output = forward_model(
                model,
                model_id,
                value,
                geometry,
                return_debug=False,
                input_contract=metadata.get("input_contract"),
            )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed.append(time.perf_counter() - started)
            array = output.cpu().numpy().astype(np.float32, copy=False)[0]
            if not np.isfinite(array).all():
                raise RuntimeError(f"{model_id} produced a non-finite output")
            predictions.append(array)
            output_ids.append(str(batch["sample_id"][0]))
            print(
                f"{model_id} {batch_index + 1}/{len(dataset)} {output_ids[-1]}",
                flush=True,
            )
    if output_ids != sample_ids:
        raise RuntimeError(f"sample ordering changed for {model_id}")
    peak_vram = (
        float(torch.cuda.max_memory_allocated(device) / (1024 * 1024))
        if device.type == "cuda"
        else float("nan")
    )
    save_npz(
        destination,
        prediction=np.stack(predictions),
        sample_id=np.asarray(output_ids),
        scene=np.asarray([str(record["scene"]) for record in records]),
        frame=np.asarray([int(record["frame"]) for record in records], dtype=np.int32),
        reuse=np.asarray([str(record["reuse"]) for record in records]),
        dataset_sha256=np.asarray(dataset_digest),
        source_sha256=np.asarray(checkpoint_digest),
    )
    del loader, dataset, model, predictions
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return destination, {
        "reused": False,
        "mean_pair_ms": float(np.mean(elapsed) * 1000.0),
        "peak_vram_mb": peak_vram,
        "checkpoint_metadata": {
            "model_id": metadata.get("model_id"),
            "epoch": metadata.get("epoch"),
            "dataset_manifest_sha256": metadata.get("dataset_manifest_sha256"),
            "input_contract_sha256": metadata.get("input_contract_sha256"),
        },
    }


def prediction_source(root: Path, method_id: str) -> tuple[Path, str]:
    if method_id == "noisy":
        return root / "predictions" / "inputs.npz", "noisy"
    if method_id == "reference":
        return root / "predictions" / "inputs.npz", "reference"
    return root / "predictions" / f"{method_id}.npz", "prediction"


def geometry_inputs(
    dataset_manifest: Path,
    records: Sequence[Mapping[str, Any]],
) -> list[dict[str, np.ndarray]]:
    values = []
    for record in records:
        with np.load(
            dataset_manifest.parent / record["geometry_archive"]["path"],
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
            dataset_manifest.parent / record["sample_archive"]["path"],
            allow_pickle=False,
        ) as archive:
            geometry["material"] = np.asarray(archive["material"], dtype=np.float32)
        values.append(geometry)
    return values


def eye_metrics(prediction: np.ndarray, reference: np.ndarray) -> dict[str, float]:
    error = prediction.astype(np.float64) - reference.astype(np.float64)
    mse = float(np.mean(error * error))
    mae = float(np.mean(np.abs(error)))
    peak = max(1.0, float(np.max(np.abs(reference))))
    return {
        "mse": mse,
        "mae": mae,
        "psnr": math.inf if mse == 0.0 else 10.0 * math.log10(peak * peak / mse),
        "ms_ssim": 1.0 if mse == 0.0 else float(ms_ssim_numpy(prediction, reference)),
    }


def identity_pair_metrics() -> dict[str, float]:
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


def finite_mean(values: Iterable[float]) -> float:
    values = [float(value) for value in values]
    if values and all(math.isinf(value) and value > 0 for value in values):
        return math.inf
    finite = [value for value in values if math.isfinite(value)]
    return float(np.mean(finite)) if finite else float("nan")


def temporal_residual_rmse(
    prediction: np.ndarray,
    reference: np.ndarray,
    records: Sequence[Mapping[str, Any]],
) -> dict[tuple[str, str], float]:
    groups: dict[tuple[str, str], list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        groups[(str(record["scene"]), str(record["reuse"]))].append(index)
    output = {}
    for key, indices in groups.items():
        indices.sort(key=lambda index: int(records[index]["frame"]))
        residuals = [prediction[index].astype(np.float64) - reference[index] for index in indices]
        changes = [
            float(np.sqrt(np.mean((current - previous) ** 2)))
            for previous, current in zip(residuals, residuals[1:])
        ]
        output[key] = float(np.mean(changes)) if changes else float("nan")
    return output


def calculate_metrics(
    root: Path,
    dataset_manifest: Path,
    records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    with np.load(root / "predictions" / "inputs.npz", allow_pickle=False) as inputs:
        references = np.asarray(inputs["reference"], dtype=np.float32)
        sample_ids = [str(value) for value in inputs["sample_id"]]
    geometries = geometry_inputs(dataset_manifest, records)
    per_pair: list[dict[str, Any]] = []
    per_eye: list[dict[str, Any]] = []
    temporal: dict[tuple[str, str, str], float] = {}
    for method_id in METHODS:
        path, field = prediction_source(root, method_id)
        with np.load(path, allow_pickle=False) as archive:
            prediction = np.asarray(archive[field], dtype=np.float32)
            if "sample_id" in archive.files and (
                [str(value) for value in archive["sample_id"]] != sample_ids
            ):
                raise RuntimeError(f"sample ordering differs for {method_id}")
        if prediction.shape != references.shape or not np.isfinite(prediction).all():
            raise RuntimeError(f"invalid predictions for {method_id}: {prediction.shape}")
        for index, record in enumerate(records):
            pair = (
                identity_pair_metrics()
                if method_id == "reference"
                else sample_metrics(prediction[index], references[index], geometries[index])
            )
            base = {
                "method_id": method_id,
                "method": LABELS[method_id],
                "sample_id": sample_ids[index],
                "tier": tier_for_scene(str(record["scene"])),
                "scene": str(record["scene"]),
                "frame": int(record["frame"]),
                "reuse": str(record["reuse"]),
            }
            per_pair.append({**base, **pair})
            for eye, eye_name in enumerate(("left", "right")):
                metrics = (
                    {"mse": 0.0, "mae": 0.0, "psnr": math.inf, "ms_ssim": 1.0}
                    if method_id == "reference"
                    else eye_metrics(prediction[index, eye], references[index, eye])
                )
                per_eye.append({**base, "eye": eye_name, **metrics})
        for (scene, reuse), value in temporal_residual_rmse(
            prediction, references, records
        ).items():
            temporal[(method_id, scene, reuse)] = value
        print(f"METRICS {method_id}", flush=True)
        del prediction

    aggregates: list[dict[str, Any]] = []
    for method_id in METHODS:
        method_rows = [row for row in per_pair if row["method_id"] == method_id]
        for tier in ("D1", "D2", "all"):
            for reuse in ("off", "on", "all"):
                selected = [
                    row
                    for row in method_rows
                    if (tier == "all" or row["tier"] == tier)
                    and (reuse == "all" or row["reuse"] == reuse)
                ]
                if not selected:
                    continue
                scenes = sorted({str(row["scene"]) for row in selected})
                temporal_values = [
                    temporal[(method_id, scene, cell)]
                    for scene in scenes
                    for cell in ("off", "on")
                    if (reuse == "all" or reuse == cell)
                    and (method_id, scene, cell) in temporal
                ]
                aggregates.append(
                    {
                        "method_id": method_id,
                        "method": LABELS[method_id],
                        "tier": tier,
                        "reuse": reuse,
                        "samples": len(selected),
                        **{
                            name: finite_mean(row[name] for row in selected)
                            for name in METRIC_FIELDS
                        },
                        "temporal_residual_rmse_unwarped": finite_mean(temporal_values),
                    }
                )
    lookup = {
        (row["method_id"], row["tier"], row["reuse"]): row for row in aggregates
    }
    for row in aggregates:
        key = (row["tier"], row["reuse"])
        mono = lookup[("mono", *key)]
        noisy = lookup[("noisy", *key)]
        row["psnr_delta_vs_mono"] = (
            float(row["psnr"]) - float(mono["psnr"])
            if row["method_id"] != "reference"
            else float("nan")
        )
        row["psnr_delta_vs_noisy"] = (
            float(row["psnr"]) - float(noisy["psnr"])
            if row["method_id"] != "reference"
            else float("nan")
        )
    rankings = []
    for tier in ("D1", "D2", "all"):
        for reuse in ("off", "on", "all"):
            selected = [
                row
                for row in aggregates
                if row["tier"] == tier
                and row["reuse"] == reuse
                and row["method_id"] != "reference"
            ]
            ordered = sorted(selected, key=lambda row: float(row["psnr"]), reverse=True)
            for rank, row in enumerate(ordered, 1):
                rankings.append(
                    {
                        "tier": tier,
                        "reuse": reuse,
                        "rank": rank,
                        "method_id": row["method_id"],
                        "method": row["method"],
                        "psnr": row["psnr"],
                    }
                )
    evaluation = root / "evaluation"
    write_csv(evaluation / "per-pair.csv", per_pair)
    write_csv(evaluation / "per-eye.csv", per_eye)
    write_csv(evaluation / "aggregate.csv", aggregates)
    write_csv(evaluation / "rankings.csv", rankings)
    report = {
        "schema": "tauray.stereo-oidn.rig-dataset-comparison.v1",
        "metric_domain": "unmodified linear HDR",
        "psnr_peak": "max(1,max(abs(reference))) per sample/eye",
        "ms_ssim_domain": "OIDN PU2, five-level global structural score",
        "temporal_metric": (
            "RMSE of consecutive prediction residual changes without motion warping; "
            "lower is better"
        ),
        "methods": list(METHODS),
        "aggregates": aggregates,
        "rankings": rankings,
        "artifacts": {
            "per_pair": file_record(evaluation / "per-pair.csv"),
            "per_eye": file_record(evaluation / "per-eye.csv"),
            "aggregate": file_record(evaluation / "aggregate.csv"),
            "rankings": file_record(evaluation / "rankings.csv"),
        },
    }
    destination = evaluation / "comparison.json"
    write_json(destination, report)
    return report


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    choices = (
        Path("C:/Windows/Fonts/seguisb.ttf") if bold else Path("C:/Windows/Fonts/segoeui.ttf"),
        Path("C:/Windows/Fonts/arialbd.ttf") if bold else Path("C:/Windows/Fonts/arial.ttf"),
    )
    for path in choices:
        if path.is_file():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def tonemap(value: np.ndarray, size: tuple[int, int]) -> Image.Image:
    linear = np.maximum(value.transpose(1, 2, 0).astype(np.float64) * EXPOSURE, 0.0)
    display = linear / (1.0 + linear)
    srgb = np.where(
        display <= 0.0031308,
        12.92 * display,
        1.055 * np.power(display, 1.0 / 2.4) - 0.055,
    )
    image = Image.fromarray(np.uint8(np.clip(srgb * 255.0 + 0.5, 0, 255)), "RGB")
    return image.resize(size, Image.Resampling.LANCZOS)


def center_text(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    text: str,
    text_font: ImageFont.ImageFont,
    fill: tuple[int, int, int],
) -> None:
    bounds = draw.multiline_textbbox((0, 0), text, font=text_font, align="center", spacing=2)
    width, height = bounds[2] - bounds[0], bounds[3] - bounds[1]
    x = (box[0] + box[2] - width) // 2
    y = (box[1] + box[3] - height) // 2 - bounds[1]
    draw.multiline_text((x, y), text, font=text_font, fill=fill, align="center", spacing=2)


def visualize(
    root: Path,
    records: Sequence[Mapping[str, Any]],
    report: Mapping[str, Any],
) -> Path:
    aggregates = {
        (row["method_id"], row["tier"], row["reuse"]): row
        for row in report["aggregates"]
    }
    with (root / "evaluation" / "per-pair.csv").open(newline="", encoding="utf-8") as stream:
        pair_rows = list(csv.DictReader(stream))
    pairs = {(row["method_id"], row["sample_id"]): row for row in pair_rows}
    row_indices = sorted(
        range(len(records)),
        key=lambda index: (
            tier_for_scene(str(records[index]["scene"])),
            int(records[index]["frame"]),
            0 if records[index]["reuse"] == "off" else 1,
        ),
    )
    paper, ink, muted, border = (247, 249, 252), (28, 35, 45), (87, 98, 113), (128, 137, 151)
    eye_w, eye_h, eye_gap = 168, 95, 3
    cell_w, cell_h, col_gap, row_gap = eye_w * 2 + eye_gap, 119, 6, 7
    left, top = 145, 150
    table_top = top + len(row_indices) * cell_h + (len(row_indices) - 1) * row_gap + 38
    width = left + len(METHODS) * cell_w + (len(METHODS) - 1) * col_gap + 20
    height = table_top + 430
    canvas = Image.new("RGB", (width, height), paper)
    draw = ImageDraw.Draw(canvas)
    draw.text((20, 13), "Kitchen 720p — synthetic D1/D2 stereo OIDN comparison", font=font(29, True), fill=ink)
    draw.text(
        (21, 54),
        "Not measured HMD data · D1 fixed synthetic rig · D2 synthetic 90 Hz head motion, static scene · 4096 spp × 2 reference seeds",
        font=font(16),
        fill=muted,
    )
    draw.text(
        (21, 80),
        "Each tile is Left | Right. Metrics use unmodified linear HDR; the fixed display transform is visualization-only.",
        font=font(14),
        fill=muted,
    )
    colors = {"baseline": (95, 104, 118), "single": (45, 116, 218), "combo": (227, 126, 34), "reference": (30, 37, 47)}
    for column, method_id in enumerate(METHODS):
        x = left + column * (cell_w + col_gap)
        group = (
            "reference" if method_id == "reference" else
            "baseline" if method_id in {"noisy", "official-oidn", "mono"} else
            "single" if method_id in SEVEN_MODELS[:3] else "combo"
        )
        draw.rectangle((x, 109, x + cell_w, 114), fill=colors[group])
        subtitle = "GT" if method_id == "reference" else f"{float(aggregates[(method_id, 'all', 'all')]['psnr']):.3f} dB"
        center_text(draw, (x, 114, x + cell_w, top - 3), f"{LABELS[method_id]}\n{subtitle}", font(13, True), ink)
    sample_ids = [str(record["id"]) for record in records]
    for column, method_id in enumerate(METHODS):
        path, field = prediction_source(root, method_id)
        with np.load(path, allow_pickle=False) as archive:
            values = np.asarray(archive[field], dtype=np.float32)
        x = left + column * (cell_w + col_gap)
        for display_row, sample_index in enumerate(row_indices):
            record = records[sample_index]
            y = top + display_row * (cell_h + row_gap)
            if column == 0:
                center_text(
                    draw,
                    (5, y, left - 8, y + cell_h),
                    f"{tier_for_scene(str(record['scene']))} · f{int(record['frame'])}\nReuse {str(record['reuse']).upper()}",
                    font(14, True),
                    ink,
                )
            for eye in range(2):
                eye_x = x + eye * (eye_w + eye_gap)
                canvas.paste(tonemap(values[sample_index, eye], (eye_w, eye_h)), (eye_x, y))
                draw.rectangle((eye_x, y, eye_x + eye_w - 1, y + eye_h - 1), outline=border)
                overlay = "GT" if method_id == "reference" else (
                    f"{'L' if eye == 0 else 'R'} "
                    f"{float(pairs[(method_id, sample_ids[sample_index])]['left_psnr' if eye == 0 else 'right_psnr']):.2f} dB"
                )
                bounds = draw.textbbox((0, 0), overlay, font=font(10, True))
                box_w, box_h = bounds[2] - bounds[0] + 9, bounds[3] - bounds[1] + 5
                draw.rectangle((eye_x + 4, y + 4, eye_x + 4 + box_w, y + 4 + box_h), fill=(0, 0, 0))
                draw.text((eye_x + 8, y + 6 - bounds[1]), overlay, font=font(10, True), fill=(255, 255, 255))
            metric = "Ground truth" if method_id == "reference" else (
                f"{float(pairs[(method_id, sample_ids[sample_index])]['psnr']):.2f} dB · "
                f"{float(pairs[(method_id, sample_ids[sample_index])]['ms_ssim']):.5f}"
            )
            center_text(draw, (x, y + eye_h, x + cell_w, y + cell_h), metric, font(10), ink)
        del values
    draw.line((20, table_top - 16, width - 20, table_top - 16), fill=(205, 211, 220), width=2)
    draw.text((20, table_top), "Aggregate image metrics (reuse off/on combined)", font=font(16, True), fill=ink)
    table_methods = METHODS[:-1]
    block_w = (width - 60) // 2
    headers = ("Method", "D1 PSNR", "D2 PSNR", "All PSNR", "MS-SSIM", "ΔMono", "Temporal")
    positions = (0, 220, 310, 400, 500, 610, 700)
    for block in range(2):
        x0 = 20 + block * (block_w + 20)
        for index, name in enumerate(headers):
            draw.text((x0 + positions[index], table_top + 31), name, font=font(12, True), fill=muted)
        for row_index, method_id in enumerate(table_methods[block * 5 : (block + 1) * 5]):
            row = aggregates[(method_id, "all", "all")]
            values = (
                LABELS[method_id],
                f"{float(aggregates[(method_id, 'D1', 'all')]['psnr']):.3f}",
                f"{float(aggregates[(method_id, 'D2', 'all')]['psnr']):.3f}",
                f"{float(row['psnr']):.3f}",
                f"{float(row['ms_ssim']):.6f}",
                f"{float(row['psnr_delta_vs_mono']):+.3f}",
                f"{float(row['temporal_residual_rmse_unwarped']):.5f}",
            )
            y = table_top + 60 + row_index * 29
            for index, value in enumerate(values):
                draw.text((x0 + positions[index], y), value, font=font(12), fill=ink)
    draw.text(
        (20, height - 62),
        "Scope: Kitchen-overfit checkpoints under a synthetic rig/FOV/pose shift. This is not a scene-generalization or physical-HMD promotion test.",
        font=font(13, True),
        fill=ink,
    )
    draw.text(
        (20, height - 34),
        f"Display only: exposure {EXPOSURE:.10f} · Reinhard · linear-to-sRGB · Lanczos. Temporal = unwarped residual-change RMSE.",
        font=font(12),
        fill=muted,
    )
    destination = root / "visuals" / "overall-comparison.png"
    destination.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(destination, optimize=True)
    preview = root / "visuals" / "overall-comparison-preview.png"
    preview_height = round(canvas.height * 2048 / canvas.width)
    canvas.resize((2048, preview_height), Image.Resampling.LANCZOS).save(preview, optimize=True)
    write_json(
        root / "visuals" / "visuals_manifest.json",
        {
            "schema": "tauray.stereo-oidn.rig-dataset-visuals.v1",
            "methods": list(METHODS),
            "rows": [sample_ids[index] for index in row_indices],
            "display": {"exposure": EXPOSURE, "tonemap": "Reinhard", "encoding": "sRGB"},
            "overall": file_record(destination),
            "preview": file_record(preview),
        },
    )
    return destination


def write_report(
    root: Path,
    dataset_manifest: Path,
    comparison: Mapping[str, Any],
    prediction_manifest: Path,
    visual: Path,
) -> Path:
    lookup = {
        (row["method_id"], row["tier"], row["reuse"]): row
        for row in comparison["aggregates"]
    }
    lines = [
        "# Kitchen synthetic D1/D2 stereo OIDN comparison",
        "",
        "This run uses Tauray's tracked-rig replay path at 1280×720. D1 is a fixed synthetic asymmetric rig. D2 is a synthetic 90 Hz head trajectory over the static Kitchen scene. No physical headset/OpenXR trace or dynamic object animation is present, so these outputs must not be presented as measured HMD D1/D2 data.",
        "",
        "The checkpoints were overfit on three Kitchen views. This is therefore an in-scene rig/FOV/pose-shift test, not a held-out scene-generalization or promotion experiment.",
        "",
        "## Aggregate linear-HDR metrics",
        "",
        "| Method | D1 PSNR | D2 PSNR | All PSNR | All MS-SSIM | ΔPSNR vs mono | Edge RMSE | Disocclusion RMSE | Glossy RMSE | Temporal residual RMSE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method_id in METHODS[:-1]:
        all_row = lookup[(method_id, "all", "all")]
        lines.append(
            "| {label} | {d1:.3f} | {d2:.3f} | {all_psnr:.3f} | {ssim:.6f} | {delta:+.3f} | {edge:.6f} | {disocc:.6f} | {glossy:.6f} | {temporal:.6f} |".format(
                label=LABELS[method_id],
                d1=float(lookup[(method_id, "D1", "all")]["psnr"]),
                d2=float(lookup[(method_id, "D2", "all")]["psnr"]),
                all_psnr=float(all_row["psnr"]),
                ssim=float(all_row["ms_ssim"]),
                delta=float(all_row["psnr_delta_vs_mono"]),
                edge=float(all_row["depth_edge_rmse"]),
                disocc=float(all_row["disocclusion_rmse"]),
                glossy=float(all_row["glossy_rmse"]),
                temporal=float(all_row["temporal_residual_rmse_unwarped"]),
            )
        )
    candidates = METHODS[:-1]
    best = {
        tier: max(candidates, key=lambda method: float(lookup[(method, tier, "all")]["psnr"]))
        for tier in ("D1", "D2", "all")
    }
    lines.extend(
        [
            "",
            "## Reading the result",
            "",
            f"- Best D1 PSNR: **{LABELS[best['D1']]}**, {float(lookup[(best['D1'], 'D1', 'all')]['psnr']):.3f} dB.",
            f"- Best D2 PSNR: **{LABELS[best['D2']]}**, {float(lookup[(best['D2'], 'D2', 'all')]['psnr']):.3f} dB.",
            f"- Best overall PSNR: **{LABELS[best['all']]}**, {float(lookup[(best['all'], 'all', 'all')]['psnr']):.3f} dB.",
            "- Temporal residual RMSE is an unwarped diagnostic. It is useful for this controlled sequence but is not a substitute for motion-compensated VR temporal quality or a headset study.",
            "- Official OIDN is the native `oidnDenoise` RT/HDR/cleanAux/balanced filter with built-in official weights; it is not the PyTorch weight import approximation.",
            "",
            "## Artifacts",
            "",
            f"- Dataset manifest: `{dataset_manifest}`",
            f"- Prediction provenance: `{prediction_manifest}`",
            f"- Full comparison image: `{visual}`",
            f"- Metrics: `{root / 'evaluation' / 'aggregate.csv'}` and `{root / 'evaluation' / 'comparison.json'}`",
            "",
        ]
    )
    destination = root / "report" / "report.md"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(lines), encoding="utf-8")
    return destination


def git_record(repo: Path) -> dict[str, Any]:
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True, text=True
    ).stdout.strip()
    status = subprocess.run(
        ["git", "status", "--porcelain"], cwd=repo, check=True, capture_output=True, text=True
    ).stdout
    return {"path": str(repo), "revision": revision, "dirty": bool(status.strip()), "status": status.splitlines()}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(r"G:\stereo-oidn-kitchen-d1-d2-eval"))
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--split", default="train")
    parser.add_argument(
        "--mono-root",
        type=Path,
        default=Path(r"G:\stereo-oidn-kitchen-720p-official-finetune-overfit"),
    )
    parser.add_argument(
        "--seven-root",
        type=Path,
        default=Path(r"G:\stereo-oidn-kitchen-720p-seven-model-overfit"),
    )
    parser.add_argument(
        "--oidn-exe",
        type=Path,
        default=Path(r"C:\code\build-tauray-stereo-oidn-native\Release\oidnDenoise.exe"),
    )
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    dataset_manifest = (
        args.dataset.resolve() if args.dataset else root / "dataset" / "dataset_manifest.json"
    )
    mono_root, seven_root = args.mono_root.resolve(), args.seven_root.resolve()
    oidn_exe, repo = args.oidn_exe.resolve(), args.repo.resolve()
    required = [dataset_manifest, oidn_exe]
    required.extend(
        checkpoint_path(model_id, mono_root=mono_root, seven_root=seven_root)
        for model_id in MODEL_METHODS
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"required inputs are missing: {missing}")
    verification = verify_dataset_archives(dataset_manifest, splits=[args.split])
    records = selected_records(dataset_manifest, args.split)
    inputs = prepare_inputs(root, dataset_manifest, args.split, records)
    artifacts: list[dict[str, Any]] = []
    official_path, official_runtime = predict_official_oidn(
        root, inputs, oidn_exe, dataset_manifest
    )
    artifacts.append(
        {
            "method_id": "official-oidn",
            "source": file_record(oidn_exe),
            "prediction": file_record(official_path),
            "runtime": official_runtime,
        }
    )
    device = torch.device(args.device)
    for model_id in MODEL_METHODS:
        checkpoint = checkpoint_path(model_id, mono_root=mono_root, seven_root=seven_root)
        prediction, runtime = predict_model(
            root,
            dataset_manifest,
            args.split,
            records,
            model_id=model_id,
            checkpoint=checkpoint,
            device=device,
        )
        artifacts.append(
            {
                "method_id": model_id,
                "source": file_record(checkpoint),
                "prediction": file_record(prediction),
                "runtime": runtime,
            }
        )
    prediction_manifest = root / "predictions" / "predictions_manifest.json"
    write_json(
        prediction_manifest,
        {
            "schema": "tauray.stereo-oidn.rig-dataset-predictions.v1",
            "dataset": file_record(dataset_manifest),
            "dataset_verification": verification,
            "split": args.split,
            "samples": len(records),
            "inputs": file_record(inputs),
            "artifacts": artifacts,
            "repository": git_record(repo),
        },
    )
    comparison = calculate_metrics(root, dataset_manifest, records)
    visual = visualize(root, records, comparison)
    report = write_report(
        root, dataset_manifest, comparison, prediction_manifest, visual
    )
    final_manifest = root / "result_manifest.json"
    write_json(
        final_manifest,
        {
            "schema": "tauray.stereo-oidn.kitchen-d1-d2-result.v1",
            "classification": {
                "D1": "synthetic HMD-like fixed rig, not measured",
                "D2": "synthetic HMD-like head motion, static scene, not measured",
                "D3": "absent",
            },
            "claim_limit": "Kitchen-overfit in-scene rig/FOV/pose shift only",
            "dataset": file_record(dataset_manifest),
            "predictions": file_record(prediction_manifest),
            "comparison": file_record(root / "evaluation" / "comparison.json"),
            "visual": file_record(visual),
            "visual_preview": file_record(root / "visuals" / "overall-comparison-preview.png"),
            "report": file_record(report),
            "repository": git_record(repo),
        },
    )
    print(final_manifest, flush=True)


if __name__ == "__main__":
    main()
