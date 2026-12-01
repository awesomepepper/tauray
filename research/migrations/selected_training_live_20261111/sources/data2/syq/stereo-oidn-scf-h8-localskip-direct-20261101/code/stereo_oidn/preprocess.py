"""Convert Tauray RAW captures into compact stereo OIDN NPZ datasets."""

from __future__ import annotations

import json
import os
import struct
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .dataset import REUSE_MODES, SPLIT_NAMES, split_scenes, validate_sample_records
from .io import (
    CAPTURE_SCHEMA,
    DATASET_SCHEMA,
    PipelineError,
    file_record,
    provenance,
    read_json,
    read_manifest,
    require_module,
    verify_file_record,
    write_manifest,
)


GEOMETRY_MAGIC = b"TV21G01\0"
MAP_VALID = 1 << 0
SURFACE_KEY_MAGIC = b"TRSKEY1\0"
SURFACE_KEY_HEADER_BYTES = 96


def read_raw_rgba(path: str | Path, width: int, height: int) -> np.ndarray:
    source = Path(path)
    expected = width * height * 4
    values = np.fromfile(source, dtype="<f4")
    if values.size != expected:
        raise PipelineError(
            f"RAW size mismatch for {source}: expected {expected} floats, got {values.size}"
        )
    return values.reshape(height, width, 4).transpose(2, 0, 1).copy()


def read_exr(path: str | Path, expected_channels: int | None = None) -> np.ndarray:
    """Read lossless FP32 EXR emitted by the synchronous capture stage."""

    OpenEXR = require_module("OpenEXR", "capture")
    Imath = require_module("Imath", "capture")
    source = OpenEXR.InputFile(str(Path(path)))
    try:
        header = source.header()
        window = header["dataWindow"]
        width = int(window.max.x - window.min.x + 1)
        height = int(window.max.y - window.min.y + 1)
        available = list(header["channels"].keys())
        preferred = [name for name in ("R", "G", "B", "A", "Y") if name in available]
        names = preferred or sorted(available)
        if expected_channels is not None:
            if len(names) < expected_channels:
                raise PipelineError(
                    f"EXR {path} has {len(names)} channels, expected {expected_channels}"
                )
            names = names[:expected_channels]
        pixel_type = Imath.PixelType(Imath.PixelType.FLOAT)
        channels = [
            np.frombuffer(source.channel(name, pixel_type), dtype="<f4").reshape(
                height, width
            )
            for name in names
        ]
        return np.stack(channels, axis=0).copy()
    finally:
        source.close()


def read_surface_keys(
    path: str | Path,
    *,
    width: int,
    height: int,
    frame: int | None = None,
    eye: int | None = None,
) -> np.ndarray:
    source = Path(path)
    raw = source.read_bytes()
    if len(raw) < SURFACE_KEY_HEADER_BYTES or raw[:8] != SURFACE_KEY_MAGIC:
        raise PipelineError(f"unsupported surface-key file: {source}")
    version, header_bytes, stored_width, stored_height, channels, scalar = struct.unpack_from(
        "<IIIIII", raw, 8
    )
    stored_frame, stored_eye = struct.unpack_from("<II", raw, 32)
    if (
        version != 1
        or header_bytes != SURFACE_KEY_HEADER_BYTES
        or stored_width != width
        or stored_height != height
        or channels != 2
        or scalar != 1
    ):
        raise PipelineError(f"surface-key header mismatch: {source}")
    if frame is not None and stored_frame != frame:
        raise PipelineError(f"surface-key frame mismatch: {source}")
    if eye is not None and stored_eye != eye:
        raise PipelineError(f"surface-key eye mismatch: {source}")
    values = np.frombuffer(raw, dtype="<u4", offset=header_bytes)
    if values.size != width * height * 2:
        raise PipelineError(f"surface-key payload size mismatch: {source}")
    return values.reshape(height, width, 2).transpose(2, 0, 1).copy()


def read_geometry_cache(path: str | Path) -> dict[str, np.ndarray]:
    source = Path(path)
    raw = source.read_bytes()
    if len(raw) < 16 or raw[:8] != GEOMETRY_MAGIC:
        raise PipelineError(f"unsupported geometry cache: {source}")
    width, height = struct.unpack_from("<II", raw, 8)
    count = width * height
    dtype = np.dtype(
        [
            ("source_x", "<f4"),
            ("source_y", "<f4"),
            ("view_depth", "<f4"),
            ("flags", "<u4"),
        ]
    )
    records = np.frombuffer(raw, dtype=dtype, count=2 * count, offset=16)
    if records.size != 2 * count or len(raw) != 16 + 2 * count * dtype.itemsize:
        raise PipelineError(f"geometry cache size mismatch: {source}")
    records = records.reshape(2, height, width)
    grid = np.empty((2, height, width, 2), dtype=np.float32)
    grid[..., 0] = records["source_x"] * (2.0 / width) - 1.0
    grid[..., 1] = records["source_y"] * (2.0 / height) - 1.0
    mask = ((records["flags"] & MAP_VALID) != 0)[:, None].astype(np.float32)
    grid = np.where(mask.transpose(0, 2, 3, 1) > 0, grid, 2.0).astype(np.float32)
    depth = records["view_depth"][:, None].astype(np.float32)
    flags = records["flags"][:, None].copy()
    return {
        "target_to_source_grid": grid,
        "target_to_source_mask": mask,
        "geometry_view_depth": depth,
        "geometry_flags": flags,
    }


def _record_path(
    record: Mapping[str, Any], manifest_path: Path, verify_hashes: bool
) -> Path:
    path = Path(str(record["path"]))
    if not path.is_absolute():
        path = manifest_path.parent / path
    path = path.resolve()
    if verify_hashes:
        return verify_file_record(record, manifest_path.parent)
    if not path.is_file():
        raise PipelineError(f"capture artifact is missing: {path}")
    return path


def _load_pair(
    records: Sequence[Mapping[str, Any]],
    manifest_path: Path,
    width: int,
    height: int,
    verify_hashes: bool,
) -> np.ndarray:
    if len(records) != 2:
        raise PipelineError("stereo artifact list must contain exactly two eyes")
    return np.stack(
        [
            read_raw_rgba(
                _record_path(record, manifest_path, verify_hashes), width, height
            )
            for record in records
        ],
        axis=0,
    )


def _matrix(values: Sequence[float]) -> np.ndarray:
    if len(values) != 16:
        raise PipelineError("camera matrix must contain 16 column-major values")
    return np.asarray(values, dtype=np.float64).reshape(4, 4).T


def load_camera(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    value = read_json(path)
    try:
        projection = _matrix(value["projection"])
        view = _matrix(value["frames"][0]["view"])
    except (KeyError, IndexError, TypeError) as error:
        raise PipelineError(f"incomplete camera log: {path}") from error
    return projection, view


def camera_from_stage(value: Mapping[str, Any]) -> dict[str, np.ndarray]:
    required = ("projection", "inverse_projection", "view", "inverse_view")
    try:
        return {name: _matrix(value[name]) for name in required}
    except (KeyError, TypeError) as error:
        raise PipelineError("incomplete synchronous-stage camera record") from error


def reconstruct_world_from_depth(
    depth: np.ndarray,
    camera: Mapping[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reconstruct world position and footprint from actual captured matrices."""

    if depth.ndim == 3:
        depth = depth[0]
    height, width = depth.shape
    y, x = np.meshgrid(
        np.arange(height, dtype=np.float64) + 0.5,
        np.arange(width, dtype=np.float64) + 0.5,
        indexing="ij",
    )

    def unproject(pixel_x: np.ndarray, pixel_y: np.ndarray) -> np.ndarray:
        ndc_x = pixel_x / width * 2.0 - 1.0
        ndc_y = (1.0 - pixel_y / height) * 2.0 - 1.0
        clip = np.stack((ndc_x, ndc_y, depth, np.ones_like(depth)), axis=0)
        view = camera["inverse_projection"] @ clip.reshape(4, -1)
        view /= np.where(np.abs(view[3:4]) > 1.0e-12, view[3:4], 1.0)
        world = camera["inverse_view"] @ view
        world /= np.where(np.abs(world[3:4]) > 1.0e-12, world[3:4], 1.0)
        return world[:3].reshape(3, height, width)

    world = unproject(x, y)
    world_x = unproject(x + 1.0, y)
    world_y = unproject(x, y + 1.0)
    footprint = np.maximum(
        np.linalg.norm(world_x - world, axis=0),
        np.linalg.norm(world_y - world, axis=0),
    )
    valid = (
        np.isfinite(depth)
        & (depth >= 0.0)
        & (depth < 1.0)
        & np.isfinite(world).all(axis=0)
        & np.isfinite(footprint)
        & (footprint > 1.0e-10)
    )
    return world.astype(np.float32), footprint.astype(np.float32), valid


def _project_stage_world(
    world: np.ndarray,
    camera: Mapping[str, np.ndarray],
    width: int,
    height: int,
) -> tuple[np.ndarray, np.ndarray]:
    return _project_world(
        world,
        (camera["projection"], camera["view"]),
        width,
        height,
    )


def build_validated_correspondence(
    *,
    target_depth: np.ndarray,
    target_flat_normal: np.ndarray,
    target_material: np.ndarray,
    target_key: np.ndarray,
    target_camera: Mapping[str, np.ndarray],
    source_depth: np.ndarray,
    source_flat_normal: np.ndarray,
    source_material: np.ndarray,
    source_key: np.ndarray,
    source_camera: Mapping[str, np.ndarray],
    target_world_override: np.ndarray | None = None,
    target_footprint_override: np.ndarray | None = None,
    target_valid_override: np.ndarray | None = None,
    source_world_override: np.ndarray | None = None,
    source_valid_override: np.ndarray | None = None,
    normal_threshold: float = 0.95,
    roughness_epsilon: float = 0.10,
    footprint_scale: float = 1.5,
) -> dict[str, np.ndarray]:
    """Build continuous UV plus independently validated, renormalized taps."""

    if target_world_override is None:
        target_world, footprint, target_valid = reconstruct_world_from_depth(
            target_depth, target_camera
        )
    else:
        target_world = np.asarray(target_world_override, dtype=np.float32)
        if target_footprint_override is None or target_valid_override is None:
            raise PipelineError(
                "target world override requires footprint and validity overrides"
            )
        footprint = np.asarray(target_footprint_override, dtype=np.float32)
        target_valid = np.asarray(target_valid_override, dtype=bool)
    if source_world_override is None:
        source_world, _, source_valid = reconstruct_world_from_depth(
            source_depth, source_camera
        )
    else:
        source_world = np.asarray(source_world_override, dtype=np.float32)
        if source_valid_override is None:
            raise PipelineError("source world override requires a validity override")
        source_valid = np.asarray(source_valid_override, dtype=bool)
    height, width = target_depth.shape[-2:]
    pixel, projection_valid = _project_stage_world(
        target_world, source_camera, width, height
    )
    safe_pixel = np.nan_to_num(pixel, nan=-1.0e9, posinf=1.0e9, neginf=-1.0e9)
    base_x = np.floor(safe_pixel[0] - 0.5).astype(np.int64)
    base_y = np.floor(safe_pixel[1] - 0.5).astype(np.int64)
    fraction_x = pixel[0] - (base_x + 0.5)
    fraction_y = pixel[1] - (base_y + 0.5)
    raw_weights = np.stack(
        (
            (1.0 - fraction_x) * (1.0 - fraction_y),
            fraction_x * (1.0 - fraction_y),
            (1.0 - fraction_x) * fraction_y,
            fraction_x * fraction_y,
        ),
        axis=0,
    ).astype(np.float32)
    raw_weights = np.nan_to_num(raw_weights).clip(0.0, 1.0)
    tap_validity = np.zeros((4, height, width), dtype=bool)
    tap_quality = np.zeros((4, height, width), dtype=np.float32)
    target_normal_length = np.linalg.norm(target_flat_normal, axis=0)
    target_normal_unit = target_flat_normal / np.maximum(
        target_normal_length[None], 1.0e-12
    )
    target_roughness = target_material[1]
    offsets = ((0, 0), (1, 0), (0, 1), (1, 1))
    for tap, (dx, dy) in enumerate(offsets):
        px = base_x + dx
        py = base_y + dy
        inside = (px >= 0) & (px < width) & (py >= 0) & (py < height)
        sx = np.clip(px, 0, width - 1)
        sy = np.clip(py, 0, height - 1)
        sampled_key = source_key[:, sy, sx]
        key_match = (sampled_key == target_key).all(axis=0)
        sampled_normal = source_flat_normal[:, sy, sx]
        sampled_normal_length = np.linalg.norm(sampled_normal, axis=0)
        sampled_normal_unit = sampled_normal / np.maximum(
            sampled_normal_length[None], 1.0e-12
        )
        normal_dot = np.sum(target_normal_unit * sampled_normal_unit, axis=0)
        roughness_delta = np.abs(source_material[1, sy, sx] - target_roughness)
        world_delta = np.linalg.norm(source_world[:, sy, sx] - target_world, axis=0)
        tolerance = np.maximum(footprint_scale * footprint, 1.0e-8)
        valid = (
            target_valid
            & projection_valid
            & inside
            & source_valid[sy, sx]
            & key_match
            & (target_normal_length > 1.0e-8)
            & (sampled_normal_length > 1.0e-8)
            & (normal_dot >= normal_threshold)
            & (roughness_delta <= roughness_epsilon)
            & (world_delta <= tolerance)
        )
        tap_validity[tap] = valid
        normal_quality = np.clip(
            (normal_dot - normal_threshold) / max(1.0 - normal_threshold, 1.0e-8),
            0.0,
            1.0,
        )
        roughness_quality = np.clip(
            1.0 - roughness_delta / max(roughness_epsilon, 1.0e-8), 0.0, 1.0
        )
        world_quality = np.exp(-world_delta / tolerance)
        tap_quality[tap] = np.where(
            valid, normal_quality * roughness_quality * world_quality, 0.0
        )
    accepted_weights = raw_weights * tap_validity.astype(np.float32)
    coverage = accepted_weights.sum(axis=0, keepdims=True)
    normalized = accepted_weights / np.maximum(coverage, 1.0e-12)
    confidence = (
        (normalized * tap_quality).sum(axis=0, keepdims=True) * coverage
    ).astype(np.float32)
    # The legacy grid_sample path is enabled only when all four taps passed.
    # Partial footprints remain available through tap weights for the richer
    # transfer API without ever sampling a rejected neighbour.
    hard_mask = tap_validity.all(axis=0, keepdims=True).astype(np.float32)
    grid = np.empty((height, width, 2), dtype=np.float32)
    grid[..., 0] = pixel[0] * (2.0 / width) - 1.0
    grid[..., 1] = pixel[1] * (2.0 / height) - 1.0
    grid[hard_mask[0] == 0] = 2.0
    target_view = target_camera["view"] @ np.concatenate(
        (target_world.reshape(3, -1), np.ones((1, height * width))), axis=0
    )
    divisor = np.where(np.abs(target_view[3]) > 1.0e-12, target_view[3], 1.0)
    view_depth = (-target_view[2] / divisor).reshape(
        1, height, width
    )
    return {
        "grid": grid,
        "hard_mask": hard_mask,
        "source_uv_pixels": pixel.astype(np.float32),
        "tap_weights": normalized.astype(np.float32),
        "tap_validity": tap_validity.astype(np.float32),
        "coverage": coverage.astype(np.float32),
        "confidence": confidence,
        "view_depth": np.nan_to_num(view_depth).astype(np.float32),
    }


def _project_world(
    world: np.ndarray,
    camera: tuple[np.ndarray, np.ndarray],
    width: int,
    height: int,
) -> tuple[np.ndarray, np.ndarray]:
    projection, view = camera
    flat = world.reshape(3, -1).astype(np.float64)
    homogeneous = np.concatenate((flat, np.ones((1, flat.shape[1]))), axis=0)
    clip = projection @ view @ homogeneous
    w = clip[3]
    safe_w = np.where(np.abs(w) > 1.0e-12, w, 1.0)
    ndc = clip[:3] / safe_w
    pixel = np.empty((2, flat.shape[1]), dtype=np.float64)
    pixel[0] = (ndc[0] * 0.5 + 0.5) * width
    pixel[1] = (1.0 - (ndc[1] * 0.5 + 0.5)) * height
    valid = (
        np.isfinite(clip).all(axis=0)
        & (w > 0)
        & (np.abs(ndc[0]) <= 1)
        & (np.abs(ndc[1]) <= 1)
        & (ndc[2] >= 0)
        & (ndc[2] <= 1)
        & np.isfinite(flat).all(axis=0)
    )
    return pixel.reshape(2, *world.shape[1:]), valid.reshape(world.shape[1:])


def _decode_key(values: np.ndarray) -> np.ndarray:
    rounded = np.rint(values).astype(np.int64)
    valid = np.isfinite(values).all(axis=0) & (values >= 0).all(axis=0) & (
        values <= 65535
    ).all(axis=0)
    valid &= np.equal(values, rounded).all(axis=0)
    key0 = rounded[0] | (rounded[1] << 16)
    key1 = rounded[2] | (rounded[3] << 16)
    return np.stack((key0, key1, valid.astype(np.int64)), axis=0)


def build_exact_gather_map(
    target_world: np.ndarray,
    target_key: np.ndarray,
    source_key: np.ndarray,
    source_camera: tuple[np.ndarray, np.ndarray],
    width: int,
    height: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Project target surfaces into a source view with conservative key checks."""

    pixel, projected_valid = _project_world(target_world, source_camera, width, height)
    base_x = np.floor(pixel[0] - 0.5).astype(np.int64)
    base_y = np.floor(pixel[1] - 0.5).astype(np.int64)
    inside = (
        (base_x >= 0)
        & (base_y >= 0)
        & (base_x + 1 < width)
        & (base_y + 1 < height)
    )
    valid = projected_valid & inside & (target_key[2] != 0)
    clipped_x = np.clip(base_x, 0, width - 2)
    clipped_y = np.clip(base_y, 0, height - 2)
    for dy, dx in ((0, 0), (0, 1), (1, 0), (1, 1)):
        sampled = source_key[:, clipped_y + dy, clipped_x + dx]
        valid &= sampled[2] != 0
        valid &= sampled[0] == target_key[0]
        valid &= sampled[1] == target_key[1]
    grid = np.empty((height, width, 2), dtype=np.float32)
    grid[..., 0] = pixel[0] * (2.0 / width) - 1.0
    grid[..., 1] = pixel[1] * (2.0 / height) - 1.0
    grid[~valid] = 2.0
    return grid, valid[None].astype(np.float32)


def build_center_splat(
    target_to_source_grid: np.ndarray,
    target_to_source_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Turn reciprocal eye gathers into per-eye half-disparity forward maps."""

    if target_to_source_grid.ndim != 4 or target_to_source_grid.shape[0] != 2:
        raise PipelineError("target_to_source_grid must be [2,H,W,2]")
    height, width = target_to_source_grid.shape[1:3]
    y, x = np.meshgrid(
        np.arange(height, dtype=np.float32) + 0.5,
        np.arange(width, dtype=np.float32) + 0.5,
        indexing="ij",
    )
    own = np.stack((x, y), axis=-1)
    source = np.empty_like(target_to_source_grid)
    source[..., 0] = (target_to_source_grid[..., 0] + 1.0) * width * 0.5
    source[..., 1] = (target_to_source_grid[..., 1] + 1.0) * height * 0.5
    center = 0.5 * (source + own[None])
    forward = np.empty_like(center)
    forward[..., 0] = center[..., 0] * (2.0 / width) - 1.0
    forward[..., 1] = center[..., 1] * (2.0 / height) - 1.0
    mask = target_to_source_mask.astype(np.float32, copy=True)
    forward = np.where(mask.transpose(0, 2, 3, 1) > 0, forward, 2.0)
    return forward.astype(np.float32), mask


def build_safety_masks(
    material: np.ndarray,
    hard_mask: np.ndarray,
    geometric_confidence: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return a binary hard allow plus one continuous confidence/risk field."""

    if material.ndim != 4 or material.shape[0:2] != (2, 4):
        raise PipelineError("material must be [2,4,H,W]")
    roughness = material[:, 1:2]
    # Synchronous eye captures come from pack_gbuffer_material:
    # [metallic, roughness, ior_ratio * 0.25, transmittance].  The offline
    # center feature-stage AOV has a different tail layout, but exact-center
    # validation consumes only its shared roughness channel (index 1).
    transmittance = material[:, 3:4]
    material_risk = (roughness <= 0.05) | (transmittance > 0.0)
    invalid_or_occluded = hard_mask <= 0
    hard_risk = material_risk | invalid_or_occluded
    confidence = geometric_confidence.clip(0.0, 1.0)
    safe = (~hard_risk).astype(np.float32)
    risk = np.where(hard_risk, 1.0, 1.0 - confidence).astype(np.float32)
    return safe.astype(np.float32), risk


def _atomic_npz(path: Path, arrays: Mapping[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as output:
        np.savez(output, **arrays)
    os.replace(temporary, path)


_SYNC_CHANNELS = {
    "beauty": 3,
    "albedo": 3,
    "shading_normal": 3,
    "flat_normal": 3,
    "depth": 1,
    "material": 4,
    "confidence": 1,
}
SYNCHRONOUS_AOV_KEYS = frozenset((*_SYNC_CHANNELS, "surface_key"))


def _load_synchronous_sample(
    sample: Mapping[str, Any],
    capture_path: Path,
    width: int,
    height: int,
    verify_hashes: bool,
) -> dict[str, Any]:
    arrays: dict[str, list[np.ndarray]] = {
        name: [] for name in (*_SYNC_CHANNELS, "surface_key")
    }
    for eye_index, eye_name in enumerate(("left", "right")):
        files = sample["files"][eye_name]
        missing = sorted(SYNCHRONOUS_AOV_KEYS - set(files))
        if missing:
            raise PipelineError(
                f"synchronous {eye_name} sample is missing AOV keys: {missing}"
            )
        for name, channels in _SYNC_CHANNELS.items():
            path = _record_path(files[name], capture_path, verify_hashes)
            value = read_exr(path, channels)
            if value.shape[-2:] != (height, width):
                raise PipelineError(f"synchronous EXR dimensions differ: {path}")
            arrays[name].append(value.astype(np.float32))
        key_path = _record_path(files["surface_key"], capture_path, verify_hashes)
        arrays["surface_key"].append(
            read_surface_keys(
                key_path,
                width=width,
                height=height,
                frame=int(sample["frame"]),
                eye=eye_index,
            )
        )
    result: dict[str, Any] = {
        name: np.stack(values, axis=0) for name, values in arrays.items()
    }
    result["cameras"] = [
        camera_from_stage(sample["cameras"][eye]) for eye in ("left", "right")
    ]
    return result


def _camera_log_as_stage(path: Path) -> dict[str, np.ndarray]:
    projection, view = load_camera(path)
    return {
        "projection": projection,
        "inverse_projection": np.linalg.inv(projection),
        "view": view,
        "inverse_view": np.linalg.inv(view),
    }


def _world_footprint(world: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    height, width = world.shape[-2:]
    dx = np.zeros((height, width), dtype=np.float32)
    dy = np.zeros((height, width), dtype=np.float32)
    dx[:, :-1] = np.linalg.norm(world[:, :, 1:] - world[:, :, :-1], axis=0)
    dx[:, -1] = dx[:, -2] if width > 1 else 0
    dy[:-1, :] = np.linalg.norm(world[:, 1:, :] - world[:, :-1, :], axis=0)
    dy[-1, :] = dy[-2, :] if height > 1 else 0
    footprint = np.maximum(dx, dy)
    valid = (
        np.isfinite(world).all(axis=0)
        & np.isfinite(footprint)
        & (footprint > 1.0e-10)
    )
    return footprint, valid


def _load_offline_center_record(
    center: Mapping[str, Any] | None,
    capture_path: Path,
    width: int,
    height: int,
    verify_hashes: bool,
) -> dict[str, Any] | None:
    if not center:
        return None
    aovs = center["aovs"]
    values = {
        name: read_raw_rgba(
            _record_path(record, capture_path, verify_hashes), width, height
        )
        for name, record in aovs.items()
    }
    decoded_key = _decode_key(values["surface-key"])
    world = values["world-pos"][:3].astype(np.float32)
    footprint, valid = _world_footprint(world)
    valid &= decoded_key[2] != 0
    return {
        "world": world,
        "footprint": footprint,
        "valid": valid,
        "flat_normal": values["world-flat-normal"][:3].astype(np.float32),
        "material": values["material"].astype(np.float32),
        "surface_key": decoded_key[:2].astype(np.uint32),
        "camera": _camera_log_as_stage(
            _record_path(center["camera"], capture_path, verify_hashes)
        ),
    }


def _load_offline_center(
    scene: Mapping[str, Any],
    capture_path: Path,
    width: int,
    height: int,
    verify_hashes: bool,
) -> dict[str, Any] | None:
    return _load_offline_center_record(
        scene.get("offline_center"),
        capture_path,
        width,
        height,
        verify_hashes,
    )


def _assert_geometry_independent(
    first: Mapping[str, Any], second: Mapping[str, Any], context: str
) -> None:
    for name in ("albedo", "shading_normal", "flat_normal", "depth", "material"):
        if not np.allclose(first[name], second[name], rtol=0, atol=2.0e-6, equal_nan=True):
            raise PipelineError(
                f"geometry/AOV changed with stereo_reuse for {context}: {name}"
            )
    if not np.array_equal(first["surface_key"], second["surface_key"]):
        raise PipelineError(
            f"surface keys changed with stereo_reuse for {context}"
        )
    for eye in range(2):
        for name in ("projection", "inverse_projection", "view", "inverse_view"):
            if not np.array_equal(first["cameras"][eye][name], second["cameras"][eye][name]):
                raise PipelineError(
                    f"camera {name} changed with stereo_reuse for {context}"
                )


def _synchronous_geometry(
    values: Mapping[str, Any],
    center: Mapping[str, Any] | None = None,
) -> dict[str, np.ndarray]:
    correspondences = []
    for target_eye in range(2):
        source_eye = 1 - target_eye
        correspondences.append(
            build_validated_correspondence(
                target_depth=values["depth"][target_eye],
                target_flat_normal=values["flat_normal"][target_eye],
                target_material=values["material"][target_eye],
                target_key=values["surface_key"][target_eye],
                target_camera=values["cameras"][target_eye],
                source_depth=values["depth"][source_eye],
                source_flat_normal=values["flat_normal"][source_eye],
                source_material=values["material"][source_eye],
                source_key=values["surface_key"][source_eye],
                source_camera=values["cameras"][source_eye],
            )
        )
    result = {
        "target_to_source_grid": np.stack(
            [item["grid"] for item in correspondences]
        ),
        "target_to_source_mask": np.stack(
            [item["hard_mask"] for item in correspondences]
        ),
        "target_to_source_uv_pixels": np.stack(
            [item["source_uv_pixels"] for item in correspondences]
        ),
        "target_to_source_tap_weights": np.stack(
            [item["tap_weights"] for item in correspondences]
        ),
        "target_to_source_tap_validity": np.stack(
            [item["tap_validity"] for item in correspondences]
        ),
        "target_to_source_coverage": np.stack(
            [item["coverage"] for item in correspondences]
        ),
        "target_to_source_confidence": np.stack(
            [item["confidence"] for item in correspondences]
        ),
        "depth": np.stack([item["view_depth"] for item in correspondences]),
    }
    splat, splat_mask = build_center_splat(
        result["target_to_source_grid"], result["target_to_source_mask"]
    )
    result.update(
        {
            "eye_to_center_splat": splat,
            "eye_to_center_splat_mask": splat_mask,
            # For half-disparity centering the destination of each eye pixel is
            # also the centered coordinate from which that eye gathers back.
            "center_to_eye_grid": splat.copy(),
            "center_to_eye_mask": splat_mask.copy(),
            "gate_features": np.concatenate(
                (
                    result["target_to_source_coverage"],
                    result["target_to_source_confidence"],
                ),
                axis=1,
            ),
        }
    )
    stereo_safe_mask, risk_mask = build_safety_masks(
        values["material"],
        result["target_to_source_mask"],
        result["target_to_source_confidence"],
    )
    result["stereo_safe_mask"] = stereo_safe_mask
    result["risk_mask"] = risk_mask
    if center is not None:
        midpoint_origin = 0.5 * (
            values["cameras"][0]["inverse_view"][:3, 3]
            + values["cameras"][1]["inverse_view"][:3, 3]
        )
        center_origin = center["camera"]["inverse_view"][:3, 3]
        if not np.allclose(midpoint_origin, center_origin, rtol=0, atol=1.0e-4):
            raise PipelineError(
                "offline center camera is not the midpoint of the captured eyes"
            )
        eye_to_center = []
        center_to_eye = []
        dummy_center_depth = np.zeros(
            (1, *center["world"].shape[-2:]), dtype=np.float32
        )
        for eye in range(2):
            eye_to_center.append(
                build_validated_correspondence(
                    target_depth=dummy_center_depth,
                    target_flat_normal=center["flat_normal"],
                    target_material=center["material"],
                    target_key=center["surface_key"],
                    target_camera=center["camera"],
                    source_depth=values["depth"][eye],
                    source_flat_normal=values["flat_normal"][eye],
                    source_material=values["material"][eye],
                    source_key=values["surface_key"][eye],
                    source_camera=values["cameras"][eye],
                    target_world_override=center["world"],
                    target_footprint_override=center["footprint"],
                    target_valid_override=center["valid"],
                )
            )
            eye_world, eye_footprint, eye_valid = reconstruct_world_from_depth(
                values["depth"][eye], values["cameras"][eye]
            )
            center_to_eye.append(
                build_validated_correspondence(
                    target_depth=values["depth"][eye],
                    target_flat_normal=values["flat_normal"][eye],
                    target_material=values["material"][eye],
                    target_key=values["surface_key"][eye],
                    target_camera=values["cameras"][eye],
                    source_depth=dummy_center_depth,
                    source_flat_normal=center["flat_normal"],
                    source_material=center["material"],
                    source_key=center["surface_key"],
                    source_camera=center["camera"],
                    target_world_override=eye_world,
                    target_footprint_override=eye_footprint,
                    target_valid_override=eye_valid,
                    source_world_override=center["world"],
                    source_valid_override=center["valid"],
                )
            )
        result.update(
            {
                "eye_to_center_grid": np.stack(
                    [item["grid"] for item in eye_to_center]
                ),
                "eye_to_center_mask": np.stack(
                    [item["hard_mask"] for item in eye_to_center]
                ),
                "eye_to_center_tap_weights": np.stack(
                    [item["tap_weights"] for item in eye_to_center]
                ),
                "eye_to_center_tap_validity": np.stack(
                    [item["tap_validity"] for item in eye_to_center]
                ),
                "eye_to_center_coverage": np.stack(
                    [item["coverage"] for item in eye_to_center]
                ),
                "eye_to_center_confidence": np.stack(
                    [item["confidence"] for item in eye_to_center]
                ),
                "center_to_eye_grid": np.stack(
                    [item["grid"] for item in center_to_eye]
                ),
                "center_to_eye_mask": np.stack(
                    [item["hard_mask"] for item in center_to_eye]
                ),
                "center_to_eye_tap_weights": np.stack(
                    [item["tap_weights"] for item in center_to_eye]
                ),
                "center_to_eye_tap_validity": np.stack(
                    [item["tap_validity"] for item in center_to_eye]
                ),
                "center_to_eye_coverage": np.stack(
                    [item["coverage"] for item in center_to_eye]
                ),
                "center_to_eye_confidence": np.stack(
                    [item["confidence"] for item in center_to_eye]
                ),
            }
        )
    return result


def _synchronous_model_arrays(
    values: Mapping[str, Any], geometry: Mapping[str, np.ndarray]
) -> dict[str, np.ndarray]:
    return {
        "color": np.nan_to_num(values["beauty"], nan=0.0, posinf=0.0).astype(
            np.float32
        ),
        "albedo": np.nan_to_num(values["albedo"], nan=0.0).astype(np.float32),
        "normal": np.nan_to_num(values["shading_normal"], nan=0.0).astype(
            np.float32
        ),
        "depth": geometry["depth"].astype(np.float32),
        "flat_normal": np.nan_to_num(values["flat_normal"], nan=0.0).astype(
            np.float32
        ),
        "material": np.nan_to_num(values["material"], nan=0.0).astype(np.float32),
        "confidence": np.nan_to_num(values["confidence"], nan=0.0).astype(
            np.float32
        ),
        "surface_key": values["surface_key"].astype(np.uint32),
    }


def _static_arrays(
    scene: Mapping[str, Any],
    capture_path: Path,
    width: int,
    height: int,
    verify_hashes: bool,
) -> dict[str, np.ndarray]:
    aovs = scene["aovs"]
    required = ("world-pos", "world-normal", "albedo", "distance", "surface-key")
    missing = [name for name in required if name not in aovs]
    if missing:
        raise PipelineError(f"capture is missing required AOVs: {missing}")
    world = _load_pair(aovs["world-pos"], capture_path, width, height, verify_hashes)
    normal = _load_pair(aovs["world-normal"], capture_path, width, height, verify_hashes)
    albedo = _load_pair(aovs["albedo"], capture_path, width, height, verify_hashes)
    distance = _load_pair(aovs["distance"], capture_path, width, height, verify_hashes)
    keys = _load_pair(aovs["surface-key"], capture_path, width, height, verify_hashes)
    references = [
        _load_pair(pair, capture_path, width, height, verify_hashes)
        for pair in scene["references"]
    ]
    target = np.mean(np.stack(references, axis=0)[:, :, :3], axis=0).astype(np.float32)
    geometry_path = _record_path(scene["geometry"], capture_path, verify_hashes)
    arrays = read_geometry_cache(geometry_path)
    splat, splat_mask = build_center_splat(
        arrays["target_to_source_grid"], arrays["target_to_source_mask"]
    )
    arrays.update(
        {
            "target": np.nan_to_num(target),
            "albedo": np.nan_to_num(albedo[:, :3]),
            "normal": np.nan_to_num(normal[:, :3]),
            "depth": np.nan_to_num(distance[:, :1], nan=0.0, posinf=0.0),
            "world_pos": world[:, :3].astype(np.float32),
            "surface_key": keys.astype(np.float32),
            "eye_to_center_splat": splat,
            "eye_to_center_splat_mask": splat_mask,
        }
    )

    center_aovs = scene.get("center_aovs") or {}
    center_camera_record = scene.get("center_camera")
    if center_aovs and center_camera_record:
        center_world = read_raw_rgba(
            _record_path(center_aovs["world-pos"], capture_path, verify_hashes),
            width,
            height,
        )[:3]
        center_key_raw = read_raw_rgba(
            _record_path(center_aovs["surface-key"], capture_path, verify_hashes),
            width,
            height,
        )
        eye_keys = [_decode_key(keys[eye]) for eye in range(2)]
        center_key = _decode_key(center_key_raw)
        eye_cameras = [
            load_camera(_record_path(record, capture_path, verify_hashes))
            for record in scene["cameras"]
        ]
        center_camera = load_camera(
            _record_path(center_camera_record, capture_path, verify_hashes)
        )
        eye_to_center_grid = []
        eye_to_center_mask = []
        center_to_eye_grid = []
        center_to_eye_mask = []
        for eye in range(2):
            grid, mask = build_exact_gather_map(
                center_world,
                center_key,
                eye_keys[eye],
                eye_cameras[eye],
                width,
                height,
            )
            eye_to_center_grid.append(grid)
            eye_to_center_mask.append(mask)
            grid, mask = build_exact_gather_map(
                world[eye, :3],
                eye_keys[eye],
                center_key,
                center_camera,
                width,
                height,
            )
            center_to_eye_grid.append(grid)
            center_to_eye_mask.append(mask)
        arrays.update(
            {
                "eye_to_center_grid": np.stack(eye_to_center_grid),
                "eye_to_center_mask": np.stack(eye_to_center_mask),
                "center_to_eye_grid": np.stack(center_to_eye_grid),
                "center_to_eye_mask": np.stack(center_to_eye_mask),
            }
        )
    return arrays


def preprocess_capture(
    capture_manifest: str | Path,
    output_root: str | Path,
    *,
    split_seed: int = 20260824,
    split_ratios: Mapping[str, float] | None = None,
    verify_hashes: bool = True,
    repo: str | Path | None = None,
) -> Path:
    capture_path = Path(capture_manifest).resolve()
    capture = read_manifest(capture_path, CAPTURE_SCHEMA)
    if capture.get("planned"):
        raise PipelineError("cannot preprocess a planned/dry-run capture")
    dimensions = capture["dimensions"]
    width, height = int(dimensions["width"]), int(dimensions["height"])
    destination = Path(output_root).resolve()
    static_root = destination / "static"
    geometry_root = destination / "geometry"
    sample_root = destination / "samples"
    scenes_by_name = {str(scene["name"]): scene for scene in capture["scenes"]}
    reuse_modes = tuple(str(mode) for mode in capture.get("reuse_modes", REUSE_MODES))
    if (
        not reuse_modes
        or len(set(reuse_modes)) != len(reuse_modes)
        or any(mode not in REUSE_MODES for mode in reuse_modes)
    ):
        raise PipelineError(
            "capture reuse_modes must be a non-empty unique subset of "
            f"{REUSE_MODES}"
        )
    family_by_scene = {
        name: str(scene.get("scene_family") or name)
        for name, scene in scenes_by_name.items()
    }
    explicit_values = {
        name: scene.get("split") for name, scene in scenes_by_name.items()
    }
    has_explicit = [value is not None for value in explicit_values.values()]
    if any(has_explicit) and not all(has_explicit):
        raise PipelineError(
            "explicit scene splits must be supplied for every capture scene"
        )
    if all(has_explicit):
        family_assignment: dict[str, str] = {}
        for name, raw_split in explicit_values.items():
            split = str(raw_split)
            if split not in SPLIT_NAMES:
                raise PipelineError(
                    f"invalid explicit split for {name}: {split!r}"
                )
            family = family_by_scene[name]
            previous = family_assignment.setdefault(family, split)
            if previous != split:
                raise PipelineError(
                    f"scene family leakage: {family!r} is assigned to both "
                    f"{previous!r} and {split!r}"
                )
        split_unit = "scene_family_explicit"
    else:
        family_assignment = split_scenes(
            family_by_scene.values(), seed=split_seed, ratios=split_ratios
        )
        split_unit = "scene_family"
    assignment = {
        name: family_assignment[family] for name, family in family_by_scene.items()
    }
    static_records: dict[tuple[str, int | None], dict[str, Any]] = {}
    geometry_coverage: dict[str, dict[str, float]] = {}
    synchronous = bool(capture.get("synchronous_stage"))
    exact_by_scene = {scene_name: False for scene_name in scenes_by_name}
    for scene_name, scene in scenes_by_name.items():
        references_by_frame = scene.get("references_by_frame", {})
        if synchronous and references_by_frame:
            for frame_text, frame_references in sorted(
                references_by_frame.items(), key=lambda item: int(item[0])
            ):
                frame = int(frame_text)
                references = [
                    _load_pair(pair, capture_path, width, height, verify_hashes)
                    for pair in frame_references
                ]
                arrays = {
                    "target": np.nan_to_num(
                        np.mean(
                            np.stack(references, axis=0)[:, :, :3], axis=0
                        )
                    ).astype(np.float32)
                }
                static_path = static_root / f"{scene_name}__f{frame:06d}.npz"
                _atomic_npz(static_path, arrays)
                static_records[(scene_name, frame)] = file_record(
                    static_path, relative_to=destination
                )
            continue
        if synchronous:
            references = [
                _load_pair(pair, capture_path, width, height, verify_hashes)
                for pair in scene["references"]
            ]
            arrays = {
                "target": np.nan_to_num(
                    np.mean(np.stack(references, axis=0)[:, :, :3], axis=0)
                ).astype(np.float32)
            }
        else:
            arrays = _static_arrays(
                scene, capture_path, width, height, verify_hashes
            )
        static_path = static_root / f"{scene_name}.npz"
        _atomic_npz(static_path, arrays)
        static_records[(scene_name, None)] = file_record(
            static_path, relative_to=destination
        )
        if not synchronous:
            geometry_coverage[scene_name] = {
                name: float(np.mean(value))
                for name, value in arrays.items()
                if name.endswith("_mask")
            }

    records: list[dict[str, Any]] = []
    if synchronous:
        centers_by_scene = {
            scene_name: _load_offline_center(
                scene, capture_path, width, height, verify_hashes
            )
            for scene_name, scene in scenes_by_name.items()
        }
        centers_by_scene_frame: dict[tuple[str, int], dict[str, Any]] = {}
        for scene_name, scene in scenes_by_name.items():
            for frame_text, center_record in scene.get(
                "offline_center_by_frame", {}
            ).items():
                center = _load_offline_center_record(
                    center_record,
                    capture_path,
                    width,
                    height,
                    verify_hashes,
                )
                if center is not None:
                    centers_by_scene_frame[(scene_name, int(frame_text))] = center
        grouped: dict[
            tuple[str, int], dict[tuple[int, str], Mapping[str, Any]]
        ] = {}
        for sample in capture["samples"]:
            if not sample.get("synchronous"):
                raise PipelineError(
                    "capture mixes synchronous and legacy samples; recapture the full grid"
                )
            scene_name = str(sample["scene"])
            frame = int(sample["frame"])
            sample_key = (int(sample["seed"]), str(sample["reuse"]))
            state = grouped.setdefault((scene_name, frame), {})
            if sample_key in state:
                raise PipelineError(
                    f"duplicate synchronous sample: {scene_name}/{frame}/"
                    f"{sample_key[0]}/{sample_key[1]}"
                )
            state[sample_key] = sample
        for (scene_name, frame), state_samples in sorted(grouped.items()):
            seeds = sorted({seed for seed, _reuse in state_samples})
            for seed in seeds:
                present = {
                    reuse for candidate_seed, reuse in state_samples
                    if candidate_seed == seed
                }
                if present != set(reuse_modes):
                    raise PipelineError(
                        f"incomplete synchronous reuse set: "
                        f"{scene_name}/{seed}/{frame}; expected={reuse_modes}, "
                        f"actual={sorted(present)}"
                    )
            ordered = [
                state_samples[(seed, reuse)]
                for seed in seeds
                for reuse in reuse_modes
            ]
            first_sample = ordered[0]
            first_values = _load_synchronous_sample(
                first_sample, capture_path, width, height, verify_hashes
            )
            geometry = _synchronous_geometry(
                first_values,
                centers_by_scene_frame.get(
                    (scene_name, frame), centers_by_scene[scene_name]
                ),
            )
            geometry_path = geometry_root / f"{scene_name}__f{frame:06d}.npz"
            _atomic_npz(geometry_path, geometry)
            geometry_record = file_record(geometry_path, relative_to=destination)
            family = family_by_scene[scene_name]
            pose_id = first_sample.get("pose_id")
            dataset_frame = int(first_sample.get("pose_index", frame))
            context = f"{family}/{pose_id or scene_name}/{dataset_frame}"
            geometry_coverage[context] = {
                "hard_mask": float(np.mean(geometry["target_to_source_mask"])),
                "partial_coverage": float(
                    np.mean(geometry["target_to_source_coverage"])
                ),
                "confidence": float(
                    np.mean(geometry["target_to_source_confidence"])
                ),
            }
            for sample_index, sample in enumerate(ordered):
                values = (
                    first_values
                    if sample_index == 0
                    else _load_synchronous_sample(
                        sample, capture_path, width, height, verify_hashes
                    )
                )
                if sample_index:
                    _assert_geometry_independent(
                        first_values,
                        values,
                        f"{scene_name}/{sample['seed']}/{frame}/"
                        f"reuse-{sample['reuse']}",
                    )
                sample_path = sample_root / f"{sample['id']}.npz"
                _atomic_npz(sample_path, _synchronous_model_arrays(values, geometry))
                record = {
                    "id": str(sample["id"]),
                    "scene": family,
                    "capture_scene": scene_name,
                    "seed": int(sample["seed"]),
                    "frame": int(sample.get("pose_index", frame)),
                    "source_frame": frame,
                    "reuse": str(sample["reuse"]),
                    "split": assignment[scene_name],
                    "sample_archive": file_record(
                        sample_path, relative_to=destination
                    ),
                    "static_archive": static_records.get(
                        (scene_name, frame),
                        static_records.get((scene_name, None)),
                    ),
                    "geometry_archive": geometry_record,
                }
                for field in (
                    "camera_sequence_index",
                    "camera_sequence_id",
                    "scene_time_seconds",
                    "pose_id",
                    "data_tier",
                    "rig_profile_id",
                    "reference_spp",
                ):
                    if field in sample:
                        record[field] = sample[field]
                records.append(record)
    else:
        for sample in capture["samples"]:
            scene_name = str(sample["scene"])
            color = _load_pair(
                sample["color"], capture_path, width, height, verify_hashes
            )[:, :3]
            color = np.nan_to_num(
                color, nan=0.0, posinf=0.0, neginf=0.0
            ).astype(np.float32)
            sample_path = sample_root / f"{sample['id']}.npz"
            _atomic_npz(sample_path, {"color": color})
            records.append(
                {
                    "id": str(sample["id"]),
                    "scene": scene_name,
                    "seed": int(sample["seed"]),
                    "frame": int(sample["frame"]),
                    "reuse": str(sample["reuse"]),
                    "split": assignment[scene_name],
                    "sample_archive": file_record(
                        sample_path, relative_to=destination
                    ),
                    "static_archive": static_records[(scene_name, None)],
                }
            )
    if any(record.get("static_archive") is None for record in records):
        raise PipelineError("a sample has no matching per-frame reference target")
    if synchronous:
        frames_by_capture_scene: dict[str, set[int]] = {}
        for record in records:
            frames_by_capture_scene.setdefault(
                str(record.get("capture_scene", record["scene"])), set()
            ).add(
                int(record.get("source_frame", record["frame"]))
            )
        exact_by_capture_scene = {
            scene_name: bool(frames) and all(
                centers_by_scene[scene_name] is not None
                or (scene_name, frame) in centers_by_scene_frame
                for frame in frames
            )
            for scene_name, frames in frames_by_capture_scene.items()
        }
        exact_by_scene = {}
        for scene_name, available in exact_by_capture_scene.items():
            family = family_by_scene[scene_name]
            exact_by_scene[family] = exact_by_scene.get(family, True) and available
    validate_sample_records(records, required_reuse_modes=reuse_modes)
    manifest = {
        "schema": DATASET_SCHEMA,
        "capture_manifest": file_record(capture_path),
        "dimensions": {"width": width, "height": height},
        "reference_spp": int(capture["reference_spp"]),
        "reference_policy": capture.get(
            "reference_policy",
            {
                "levels": [int(capture["reference_spp"])],
                "decision_source": "fixed",
                "model_outputs_used": False,
            },
        ),
        "adaptive_reference_report": capture.get(
            "adaptive_reference_report"
        ),
        "reuse_modes": list(reuse_modes),
        "capture_mode": "synchronous_stage" if synchronous else "legacy_prepared_aov",
        "geometry_contract": {
            "reuse_independent": synchronous,
            "continuous_uv": synchronous,
            "independent_bilinear_taps": synchronous,
            "renormalized_tap_weights": synchronous,
            "hard_mask_is_all_four_taps_valid": synchronous,
            "coverage_and_confidence": synchronous,
            "exact_center_available": {
                "all": bool(exact_by_scene) and all(exact_by_scene.values()),
                "per_scene": exact_by_scene,
            },
        },
        "split_policy": {
            "unit": split_unit,
            "seed": split_seed,
            "ratios": dict(
                split_ratios
                or {"train": 0.70, "validation": 0.15, "test": 0.15}
            ),
            "scene_assignment": family_assignment,
            "capture_scene_assignment": assignment,
        },
        "geometry_coverage": geometry_coverage,
        "samples": records,
        "provenance": provenance(repo),
    }
    manifest_path = destination / "dataset_manifest.json"
    write_manifest(manifest_path, manifest)
    return manifest_path


__all__ = [
    "SYNCHRONOUS_AOV_KEYS",
    "build_center_splat",
    "build_exact_gather_map",
    "build_safety_masks",
    "build_validated_correspondence",
    "load_camera",
    "preprocess_capture",
    "read_geometry_cache",
    "read_exr",
    "read_raw_rgba",
    "read_surface_keys",
]
