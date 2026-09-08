"""Geometry-free, scene-isolated single-image training data import."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .dataset import split_scenes, validate_sample_records
from .io import DATASET_SCHEMA, PipelineError, file_record, provenance, read_json, write_manifest


IMAGE_SCHEMA = "tauray.residual-experts-oidn.images.v1"
FIELDS = frozenset({"color", "albedo", "normal", "target"})


def validate_arrays(arrays: Mapping[str, np.ndarray], label: str) -> tuple[int, int]:
    missing = FIELDS.difference(arrays)
    if missing:
        raise PipelineError(f"{label}: missing image fields: {sorted(missing)}")
    shape = arrays["color"].shape
    if len(shape) != 3 or shape[0] != 3 or min(shape[1:]) < 1:
        raise PipelineError(f"{label}: images must be [3,H,W], got {shape}")
    for name in FIELDS:
        value = arrays[name]
        if value.shape != shape or not np.issubdtype(value.dtype, np.floating):
            raise PipelineError(f"{label}/{name}: requires matching floating-point [3,H,W]")
        if not np.isfinite(value).all():
            raise PipelineError(f"{label}/{name}: NaN/Inf is not valid training data")
        if np.any(np.abs(value) > np.finfo(np.float32).max):
            raise PipelineError(f"{label}/{name}: values must fit finite float32")
        if name in {"color", "target", "albedo"} and np.any(value < 0):
            raise PipelineError(f"{label}/{name}: negative radiance/albedo")
        if name == "albedo" and np.any(value > 1):
            raise PipelineError(f"{label}/albedo: expected clean reflectance in [0,1]")
        if name == "normal":
            length = np.linalg.norm(value, axis=0)
            if np.any((length > 1e-6) & (np.abs(length - 1) > 0.02)):
                raise PipelineError(f"{label}/normal: expected signed unit vectors or zero background")
    return shape[1], shape[2]


def _validate_contract(value: Mapping[str, Any]) -> None:
    if value.get("radiometric_domain") != "linear_hdr" or value.get("clean_aux") is not True:
        raise PipelineError("single-view data requires radiometric_domain=linear_hdr and clean_aux=true")
    if value.get("normal_space") not in {"world", "camera"}:
        raise PipelineError("declare a consistent normal_space: world or camera")
    if value.get("exposure_convention") != "unity_linear_exposure_no_autoexposure":
        raise PipelineError("single-view data requires unity_linear_exposure_no_autoexposure")


def _validate_metadata(sample: Mapping[str, Any]) -> None:
    for key in ("seed", "reference_seed", "frame", "spp", "reference_spp"):
        value = sample.get(key)
        if type(value) is not int or value < (1 if "spp" in key else 0):
            raise PipelineError(f"single-view sample requires a valid integer {key}")
    if sample["reference_seed"] == sample["seed"]:
        raise PipelineError("reference_seed must be independent of noisy seed")
    if sample["reference_spp"] <= sample["spp"]:
        raise PipelineError("reference_spp must exceed noisy spp")


def validate_single_view_dataset(
    path: Path, manifest: Mapping[str, Any], *, splits: tuple[str, ...] | None = None
) -> None:
    _validate_contract(manifest)
    samples = manifest.get("samples", [])
    validate_sample_records(samples, view_contract="single-view")
    for sample in samples:
        if splits is not None and sample["split"] not in splits:
            continue
        _validate_metadata(sample)
        archive_path = Path(sample["sample_archive"]["path"])
        if not archive_path.is_absolute():
            archive_path = path.parent / archive_path
        try:
            with np.load(archive_path, allow_pickle=False) as archive:
                validate_arrays({name: archive[name] for name in archive.files}, sample["id"])
        except (ValueError, OSError) as error:
            raise PipelineError(f"cannot read single-view archive {archive_path}: {error}") from error


def _read_image(path: Path) -> np.ndarray:
    try:
        if path.suffix.lower() == ".npy":
            return np.load(path, allow_pickle=False)
        if path.suffix.lower() == ".exr":
            from .preprocess import read_exr

            return read_exr(path, expected_channels=3)
    except (ValueError, OSError) as error:
        raise PipelineError(f"cannot read image {path}: {error}") from error
    raise PipelineError(f"unsupported image {path}; use RGB EXR or CHW floating-point NPY")


def _origins(extent: int, size: int) -> list[int]:
    return sorted(set(range(0, extent - size + 1, size)) | {extent - size})


def preprocess_single_view(
    source_manifest: str | Path,
    output_root: str | Path,
    *,
    split_seed: int = 20260824,
    split_ratios: Mapping[str, float] | None = None,
    patch_size: int | None = None,
    repo: str | Path | None = None,
) -> Path:
    """Import four aligned images per render; split scenes before making patches.

    The source JSON is an editable image list, not an authenticated manifest.
    Its file hash and every source image hash are recorded in the sealed output.
    """
    source = Path(source_manifest).resolve()
    value = read_json(source)
    if not isinstance(value, Mapping) or value.get("schema") != IMAGE_SCHEMA:
        raise PipelineError(f"single-view image list must use schema {IMAGE_SCHEMA}")
    _validate_contract(value)
    samples = value.get("samples")
    if not isinstance(samples, list) or not samples:
        raise PipelineError("single-view image list needs a non-empty samples list")
    if patch_size is not None and (type(patch_size) is not int or patch_size < 16):
        raise PipelineError("patch_size must be an integer >= 16")
    destination = Path(output_root).resolve()
    if destination.exists() and any(destination.iterdir()):
        raise PipelineError(f"single-view output directory must be empty: {destination}")
    ids: set[str] = set()
    for sample in samples:
        if not isinstance(sample, Mapping):
            raise PipelineError("each single-view sample must be an object")
        sample_id = sample.get("id")
        if not isinstance(sample_id, str) or not sample_id or sample_id in ids:
            raise PipelineError("single-view input sample IDs must be non-empty and unique")
        ids.add(sample_id)
        if not isinstance(sample.get("scene"), str) or not sample["scene"]:
            raise PipelineError("each sample requires a scene identity for leakage-free splitting")
        _validate_metadata(sample)
    explicit = ["split" in sample for sample in samples]
    if any(explicit) and not all(explicit):
        raise PipelineError("either specify split on every image sample or let scenes split automatically")
    assignment = split_scenes((sample["scene"] for sample in samples), seed=split_seed, ratios=split_ratios)
    # Validate scene isolation before reading or writing image payloads.
    records = [
        {**sample, "split": sample.get("split", assignment[sample["scene"]]), "sample_archive": {}}
        for sample in samples
    ]
    validate_sample_records(records, view_contract="single-view")
    destination.mkdir(parents=True, exist_ok=True)
    output_samples = []
    sources = []
    for source_index, record in enumerate(records):
        arrays = {}
        images = {}
        for name in sorted(FIELDS):
            image_path = record.get(name)
            if not isinstance(image_path, str) or not image_path:
                raise PipelineError(f"{record['id']}: requires {name} image path")
            path = Path(image_path)
            if not path.is_absolute():
                path = source.parent / path
            images[name] = file_record(path.resolve())
            arrays[name] = _read_image(path)
        height, width = validate_arrays(arrays, record["id"])
        if patch_size is not None and min(height, width) < patch_size:
            raise PipelineError(f"{record['id']}: image is smaller than patch_size={patch_size}")
        sources.append({"id": record["id"], "images": images})
        ys = [0] if patch_size is None else _origins(height, patch_size)
        xs = [0] if patch_size is None else _origins(width, patch_size)
        for y in ys:
            for x in xs:
                h, w = (height, width) if patch_size is None else (patch_size, patch_size)
                archive_path = destination / f"sample-{source_index:06d}-{y}-{x}.npz"
                np.savez_compressed(archive_path, **{
                    name: np.ascontiguousarray(array[:, y:y+h, x:x+w], dtype=np.float32)
                    for name, array in arrays.items()
                })
                output_samples.append({
                    **{key: record[key] for key in ("scene", "split", "seed", "reference_seed", "frame", "spp", "reference_spp")},
                    "id": f"sample-{source_index:06d}-{y}-{x}",
                    "source_id": record["id"],
                    "crop_xywh": [x, y, w, h],
                    "sample_archive": file_record(archive_path, relative_to=destination),
                })
    path = destination / "dataset_manifest.json"
    write_manifest(path, {
        "schema": DATASET_SCHEMA,
        "view_contract": "single-view",
        **{key: value[key] for key in ("radiometric_domain", "clean_aux", "normal_space", "exposure_convention")},
        "source_manifest": file_record(source),
        "source_images": sources,
        "split_seed": split_seed,
        "patch_size": patch_size,
        "samples": output_samples,
        "provenance": provenance(repo),
    })
    return path
