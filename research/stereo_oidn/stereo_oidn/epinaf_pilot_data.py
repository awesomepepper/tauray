"""Tauray archive loading and camera-consistent EpiNAF pilot samples."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
import random

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F
from torch.utils.data import Dataset

from .epinaf_blocks import validate_cross_eye_mode
from .epipolar_geometry import (
    EpipolarGeometry, _viewport_transform, build_epipolar_geometry,
    crop_stereo_cameras, estimate_crop_disparity,
)
from .losses import pu_encode


def oidn_autoexposure(rgb_linear: np.ndarray | Tensor) -> float:
    """Log-average exposure with OIDN's disjoint, at-most-16px luminance bins.

    Accepts HWC NumPy arrays and CHW tensors (the other layout also works
    when unambiguous). Non-finite luminances are excluded from their bin.
    """
    is_tensor = isinstance(rgb_linear, Tensor)
    rgb = rgb_linear.detach().float().cpu().numpy() if is_tensor else np.asarray(rgb_linear)
    if rgb.ndim != 3:
        raise ValueError("autoexposure requires one RGB image")
    if rgb.shape[0] == 3 and (is_tensor or rgb.shape[-1] != 3):
        rgb = np.moveaxis(rgb, 0, -1)
    h, w, channels = rgb.shape
    if channels != 3 or min(h, w) < 1:
        raise ValueError("autoexposure requires a nonempty RGB image")
    rgb = rgb.astype(np.float32, copy=False)
    with np.errstate(invalid="ignore", over="ignore"):
        luminance = rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722
    rows, cols = (h + 15) // 16, (w + 15) // 16
    y, x = np.arange(rows + 1) * h // rows, np.arange(cols + 1) * w // cols

    def bin_sum(value):
        horizontal = np.add.reduceat(value, x[:-1], axis=1, dtype=np.float64)
        return np.add.reduceat(horizontal, y[:-1], axis=0)

    finite = np.isfinite(luminance)
    if finite.all():
        bins = bin_sum(luminance) / (np.diff(y)[:, None] * np.diff(x))
    else:
        counts = bin_sum(finite.astype(np.float32))
        bins = bin_sum(np.where(finite, luminance, 0)) / np.maximum(counts, 1)
    positive = bins[bins > 1e-8]
    return float(0.18 / np.exp2(np.log2(positive).mean())) if positive.size else 1.0


def pair_autoexposure(stereo_linear: np.ndarray | Tensor) -> tuple[float, tuple[float, float]]:
    if stereo_linear.ndim != 4 or stereo_linear.shape[0] != 2:
        raise ValueError("pair autoexposure requires two RGB images")
    left, right = (oidn_autoexposure(eye) for eye in stereo_linear)
    return math.sqrt(left * right), (left, right)


def hable_srgb(linear_hdr: Tensor, exposure: float = 1.0) -> Tensor:
    """OIDN Hable display curve and sRGB OETF in FP32."""
    if not math.isfinite(exposure) or exposure <= 0:
        raise ValueError("display exposure must be positive and finite")

    def filmic(x):
        return (x * (0.22 * x + 0.03) + 0.002) / (x * (0.22 * x + 0.30) + 0.06) - 0.01 / 0.30

    x = (linear_hdr.float() * exposure).nan_to_num(nan=0.0, neginf=0.0).clamp(0.0, 65504.0)
    mapped = (filmic(x * 1.758141) / filmic(11.2)).clamp(0.0, 1.0)
    return torch.where(mapped <= 0.0031308, 12.92 * mapped, 1.055 * mapped.clamp_min(0.0031308).pow(1 / 2.4) - 0.055)


@dataclass(frozen=True)
class PilotSampleRecord:
    id: str
    scene: str
    pose: str
    seed: int
    sample_archive: Path
    static_archive: Path
    geometry_archive: Path
    cameras: Mapping | None = None
    capture_scene: str | None = None
    source_frame: int | None = None
    reuse: str | None = None


def _capture_index(document):
    by_id, by_frame = {}, {}
    for row in document["samples"]:
        if "cameras" not in row:
            continue
        cameras = row["cameras"]
        if "id" in row:
            if by_id.setdefault(str(row["id"]), cameras) != cameras:
                raise ValueError(f"conflicting capture cameras for sample {row['id']!r}")
        scene = row.get("capture_scene", row.get("scene"))
        frame = row.get("source_frame", row.get("frame"))
        if scene is not None and frame is not None:
            key = (str(scene), int(frame))
            if by_frame.setdefault(key, cameras) != cameras:
                # Exact sample IDs remain usable. Ambiguous frame keys must
                # fail at lookup instead of silently choosing a camera pair.
                by_frame[key] = None
    return by_id | by_frame


def load_pilot_samples(
    manifest: str | Path, *, cameras_map: Mapping | str | Path | None = None,
) -> list[PilotSampleRecord]:
    """Read Tauray records and attach cameras in the documented source order.

    Relative archives resolve against their dataset manifest. A camera map
    accepts sample IDs or (capture_scene, source_frame) tuple keys. A capture
    manifest can also be supplied explicitly or placed next to the dataset.
    """
    manifest = Path(manifest).resolve()
    document = json.loads(manifest.read_text(encoding="utf-8-sig"))
    if cameras_map is None:
        sibling = manifest.with_name("capture_manifest.json")
        if sibling != manifest and sibling.is_file():
            cameras_map = sibling
    if isinstance(cameras_map, (str, Path)):
        cameras_map = json.loads(Path(cameras_map).read_text(encoding="utf-8-sig"))
    if cameras_map is not None and "samples" in cameras_map:
        cameras_map = _capture_index(cameras_map)
    camera_index = cameras_map or {}

    def archive(row, field):
        spec = row[field]
        return (manifest.parent / (spec["path"] if isinstance(spec, Mapping) else spec)).resolve()

    records = []
    seen = set()
    for row in document["samples"]:
        sample_id, scene = str(row["id"]), str(row["scene"])
        if sample_id in seen:
            raise ValueError(f"duplicate sample ID {sample_id!r} in {manifest}")
        seen.add(sample_id)
        pose = next((row[key] for key in ("pose_id", "pose", "pose_index", "frame") if row.get(key) is not None), None)
        if pose is None:
            raise ValueError(f"sample {sample_id!r} is missing a pose identifier")
        capture_scene = str(row.get("capture_scene", scene))
        source_frame = row.get("source_frame", row.get("frame"))
        source_frame = int(source_frame) if source_frame is not None else None
        cameras = row.get("cameras")
        if cameras is None:
            frame_key = (capture_scene, source_frame)
            if sample_id in camera_index:
                cameras = camera_index[sample_id]
            elif frame_key in camera_index:
                cameras = camera_index[frame_key]
                if cameras is None:
                    raise ValueError(f"ambiguous camera match for sample {sample_id!r} at {frame_key!r}")
        records.append(PilotSampleRecord(
            sample_id, scene, str(pose), int(row["seed"]),
            archive(row, "sample_archive"), archive(row, "static_archive"), archive(row, "geometry_archive"),
            cameras, capture_scene, source_frame, row.get("reuse"),
        ))
    return records


def is_kitchen_scene(scene: str) -> bool:
    scene = scene.strip().casefold().replace("_", "-")
    return scene == "kitchen" or scene.startswith("kitchen-")


def select_stratified_pairs(
    samples: Sequence[PilotSampleRecord], *, max_pairs: int | None = 96,
    exclude_scenes=("kitchen",), seed=20261202,
) -> list[PilotSampleRecord]:
    """Round-robin scenes, with one pair per pose before taking repeat seeds."""
    if max_pairs is not None and max_pairs < 1:
        raise ValueError("max_pairs must be positive or None")
    rng = random.Random(seed)
    excluded = {scene.strip().casefold() for scene in exclude_scenes}
    groups = defaultdict(lambda: defaultdict(list))
    for sample in sorted(samples, key=lambda item: (item.scene, item.pose, item.seed, item.id)):
        if sample.scene.strip().casefold() not in excluded and not (
            is_kitchen_scene(sample.scene) or is_kitchen_scene(sample.capture_scene or "")
        ):
            groups[sample.scene][sample.pose].append(sample)
    scenes = list(groups)
    rng.shuffle(scenes)
    for poses in groups.values():
        for pose, pairs in poses.items():
            rng.shuffle(pairs)
            by_seed = defaultdict(list)
            for pair in pairs:
                by_seed[pair.seed].append(pair)
            poses[pose] = [
                bucket[index]
                for index in range(max(map(len, by_seed.values())))
                for bucket in by_seed.values() if index < len(bucket)
            ]
    pose_orders = {scene: sorted(groups[scene]) for scene in scenes}
    for poses in pose_orders.values():
        rng.shuffle(poses)

    selected = []
    depth = max((len(pairs) for poses in groups.values() for pairs in poses.values()), default=0)
    for index in range(depth):
        buckets = [
            [groups[scene][pose][index] for pose in pose_orders[scene] if len(groups[scene][pose]) > index]
            for scene in scenes
        ]
        for position in range(max(map(len, buckets), default=0)):
            selected.extend(bucket[position] for bucket in buckets if position < len(bucket))
    return selected[:max_pairs]


def _read_pair(archive, name, channels):
    value = torch.from_numpy(archive[name]).float()
    if channels == 1 and value.ndim == 3:
        value = value.unsqueeze(1)
    if value.ndim != 4 or value.shape[:2] != (2, channels):
        raise ValueError(f"archive field {name!r} must be [2,{channels},H,W]")
    return value


def _read_cameras(record, archive):
    names = ("projection", "inverse_projection", "inverse_view")
    if record.cameras is not None:
        cameras = []
        for name in names:
            pair = torch.as_tensor([record.cameras[eye][name] for eye in ("left", "right")], dtype=torch.float32)
            if pair.shape != (2, 16):
                raise ValueError(f"{record.id}: expected column-major camera arrays for {name}")
            cameras.append(pair.reshape(2, 4, 4).transpose(-1, -2))
    else:
        if not all(name in archive for name in names):
            raise ValueError(f"{record.id}: cameras required in sample, capture index, or geometry archive")
        cameras = []
        for name in names:
            pair = torch.from_numpy(archive[name]).float()
            if pair.shape == (2, 16):
                pair = pair.reshape(2, 4, 4).transpose(-1, -2)
            if pair.shape != (2, 4, 4):
                raise ValueError(f"{record.id}: expected two matrix arrays for {name}")
            cameras.append(pair)
    projection, inverse_projection, inverse_view = cameras
    identity = torch.eye(4).expand_as(projection)
    row = projection.new_tensor((0, 0, -1, 0)).expand(2, 4)
    if not torch.allclose(projection @ inverse_projection, identity, atol=2e-4, rtol=1e-4):
        raise ValueError(f"{record.id}: projection and inverse projection disagree")
    if not torch.allclose(projection[:, 3], row, atol=1e-5):
        raise ValueError(f"{record.id}: expected perspective cameras with view forward -Z")
    return projection, inverse_projection, inverse_view


def build_pilot_geometry(depth, inverse_projections, inverse_views, attention_scales, reflection_hit_dist=None):
    attention_scales = tuple(attention_scales)
    return build_epipolar_geometry(
        depth, inverse_projections, inverse_views, scales=(1, *attention_scales),
        epipolar_dir_scales=attention_scales, reflection_hit_dist=reflection_hit_dist,
    )


def mask_cross_eye_dropout(geometry: EpipolarGeometry, dropped: Tensor) -> EpipolarGeometry:
    """Disable both primary and reflection validity for just the dropped pairs."""
    first = next(iter(geometry.levels.values())).valid
    if dropped.shape != first.shape[:1] or dropped.dtype != torch.bool:
        raise ValueError("cross-eye dropout mask must be boolean with one entry per pair")
    keep = ~dropped.to(first.device).view(-1, 1, 1, 1, 1)
    return replace(geometry, levels={
        scale: replace(
            level, valid=level.valid * keep,
            reflection_valid=level.reflection_valid * keep if level.reflection_valid is not None else None,
        )
        for scale, level in geometry.levels.items()
    })


class EpiNAFPilotDataset(Dataset):
    """One stereo item with original linear target and exposed PU2 input.

    The optional draw number in an index gives repeat passes over a pose a
    fresh augmentation while keeping an epoch reproducible across workers.
    """

    def __init__(
        self, samples: Sequence[PilotSampleRecord], *, crop_size=(384, 384), training=True,
        align_disparity=True, gain_range=(0.25, 4.0), cross_eye_mode="stereo",
        cross_eye_dropout_prob=None, seed=20261202, attention_scales=(4, 8, 16), build_geometry=True,
    ):
        validate_cross_eye_mode(cross_eye_mode)
        if crop_size is not None and (
            len(crop_size) != 2 or any(type(size) is not int or size < 16 or size % 16 for size in crop_size)
        ):
            raise ValueError("crop size must have two positive dimensions divisible by 16")
        low, high = gain_range
        if not 0 < low <= high < math.inf:
            raise ValueError("gain_range must contain ordered positive finite values")
        if cross_eye_dropout_prob is None:
            cross_eye_dropout_prob = 0.15 if cross_eye_mode == "stereo" and training else 0.0
        if not 0 <= cross_eye_dropout_prob <= 1:
            raise ValueError("cross_eye_dropout_prob must be in [0, 1]")
        if training and any(is_kitchen_scene(item.scene) or is_kitchen_scene(item.capture_scene or "") for item in samples):
            raise ValueError("kitchen is reserved for evaluation")
        self.samples = tuple(samples)
        self.crop_size = crop_size if training else None
        self.training = training
        self.align_disparity = align_disparity
        self.gain_range = (math.log(low), math.log(high))
        self.dropout = cross_eye_dropout_prob if training and cross_eye_mode == "stereo" else 0.0
        self.seed = seed
        self.epoch = 0
        self.attention_scales = tuple(attention_scales)
        self.compute_geometry = build_geometry

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        index, draw = index if isinstance(index, tuple) else (index, 0)
        sample = self.samples[index]
        # Seed derivation is independent of worker scheduling and global RNG.
        seed = random.Random(f"{self.seed}:{self.epoch}:{index}:{draw}").getrandbits(63)
        rng = torch.Generator().manual_seed(seed)
        with np.load(sample.sample_archive, allow_pickle=False) as archive:
            noisy = _read_pair(archive, "color", 3)
            albedo = _read_pair(archive, "albedo", 3)
            normal = _read_pair(archive, "normal", 3)
        with np.load(sample.static_archive, allow_pickle=False) as archive:
            target = _read_pair(archive, "target", 3)
        with np.load(sample.geometry_archive, allow_pickle=False) as archive:
            depth = _read_pair(archive, "depth", 1)
            projection, ip, pose = _read_cameras(sample, archive)
            reflection = _read_pair(archive, "reflection_hit_dist", 1) if "reflection_hit_dist" in archive else None

        h, w = image_size = tuple(noisy.shape[-2:])
        images = [noisy, albedo, normal, target, depth]
        if reflection is not None:
            images.append(reflection)
        if any(value.shape[-2:] != image_size for value in images):
            raise ValueError(f"{sample.id}: mismatched archive dimensions")
        exposure, _ = pair_autoexposure(noisy)
        boxes = ((0, 0, h, w),) * 2
        if self.crop_size is not None:
            ch, cw = self.crop_size
            if ch > h or cw > w:
                raise ValueError(f"{sample.id}: crop {self.crop_size} exceeds image {image_size}")
            top = torch.randint(h - ch + 1, (), generator=rng).item()
            left = torch.randint(w - cw + 1, (), generator=rng).item()
            anchor = torch.randint(2, (), generator=rng).item()
            box = (top, left, ch, cw)
            dx = estimate_crop_disparity(depth, ip, pose, box, anchor_eye=anchor) if self.align_disparity else 0.0
            other_box = (top, min(max(round(left + dx), 0), w - cw), ch, cw)
            boxes = (box, other_box) if anchor == 0 else (other_box, box)
            ip = crop_stereo_cameras(ip, image_size, boxes)[0]
            images = [
                torch.stack([value[eye, :, y:y + ch, x:x + cw] for eye, (y, x, _, _) in enumerate(boxes)])
                for value in images
            ]
        else:
            ch, cw = h, w
            pad_h, pad_w = (-h) % 16, (-w) % 16
            if pad_h or pad_w:
                ip = _viewport_transform(projection, ip, image_size, (0, 0, h + pad_h, w + pad_w))[1]
                # Replicate image borders for inference. Padded depth has no surface.
                padding = (0, pad_w, 0, pad_h)
                images = [F.pad(value, padding, mode="replicate") for value in images[:4]] + [
                    F.pad(value, padding) for value in images[4:]
                ]

        gain = 1.0
        permutation = slice(None)
        drop = False
        if self.training:
            gain = math.exp(torch.empty(()).uniform_(*self.gain_range, generator=rng).item())
            permutation = torch.randperm(3, generator=rng)
            if torch.rand((), generator=rng).item() < 0.5:
                images = [image.flip(0) for image in images]
                ip, pose = ip.flip(0), pose.flip(0)
                boxes = boxes[::-1]
            drop = torch.rand((), generator=rng).item() < self.dropout
        noisy, albedo, normal, target, depth, *extras = images
        reflection = extras[0] if extras else None
        exposure *= gain
        noisy = noisy[:, permutation].nan_to_num(nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
        target = target[:, permutation].nan_to_num(nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
        albedo = albedo[:, permutation].clamp(0.0, 1.0)
        # Capture normals are signed world-space vectors. The model expects [0, 1].
        normal = normal.clamp(-1.0, 1.0) * 0.5 + 0.5
        model_input = torch.cat((pu_encode(noisy * exposure).clamp_max(1.0), albedo, normal), dim=1)
        result = {
            "id": sample.id, "scene": sample.scene, "input": model_input, "target": target,
            "depth": depth, "inverse_projections": ip, "inverse_views": pose, "reflection_hit_dist": reflection,
            "image_size": (ch, cw), "boxes": boxes, "exposure": exposure, "gain": gain, "drop_cross_eye": drop,
        }
        if self.compute_geometry:
            result["geometry"] = build_pilot_geometry(
                depth[None], ip[None], pose[None], self.attention_scales,
                reflection[None] if reflection is not None else None,
            )
        return result
