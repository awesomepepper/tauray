#!/usr/bin/env python3
"""Validate Tauray Stereo ReSTIR v2.1 RAW sequences and timing logs.

This utility intentionally uses only the Python standard library so that the
Windows test workflow does not depend on NumPy, Pillow, OpenEXR, or ImageMagick.
"""

from __future__ import annotations

import argparse
import array
import json
import math
import re
import statistics
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


ImageKey = Tuple[int, int]  # (view, frame)


class ValidationError(RuntimeError):
    pass


def percentile_nearest_rank(values: Sequence[float], fraction: float) -> float:
    if not values:
        raise ValidationError("cannot calculate a percentile of an empty series")
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.ceil(fraction * len(ordered)) - 1))
    return ordered[index]


def distribution(values: Sequence[float]) -> Mapping[str, float]:
    if not values:
        raise ValidationError("timing series is empty")
    return {
        "count": len(values),
        "median_ms": statistics.median(values),
        "p95_ms": percentile_nearest_rank(values, 0.95),
        "min_ms": min(values),
        "max_ms": max(values),
    }


def discover_raw_sequence(
    directory: Path,
    prefix: str,
    expected_views: int,
    expected_frames: int,
) -> Dict[ImageKey, Path]:
    if not directory.is_dir():
        raise ValidationError("RAW sequence directory does not exist: %s" % directory)

    filename_re = re.compile(
        r"^%s(?P<view>\d+)_(?P<frame>\d+)\.raw$" % re.escape(prefix)
    )
    result: Dict[ImageKey, Path] = {}
    for path in directory.iterdir():
        if not path.is_file():
            continue
        match = filename_re.match(path.name)
        if not match:
            continue
        key = (int(match.group("view")), int(match.group("frame")))
        if key in result:
            raise ValidationError("duplicate RAW image index %s in %s" % (key, directory))
        result[key] = path

    expected = {
        (view, frame)
        for view in range(expected_views)
        for frame in range(expected_frames)
    }
    missing = sorted(expected.difference(result))
    unexpected = sorted(set(result).difference(expected))
    if missing or unexpected:
        raise ValidationError(
            "RAW sequence indices do not match expectation; missing=%s unexpected=%s"
            % (missing, unexpected)
        )
    return result


def load_raw(path: Path, width: int, height: int) -> array.array:
    expected_floats = width * height * 4
    expected_bytes = expected_floats * 4
    actual_bytes = path.stat().st_size
    if actual_bytes != expected_bytes:
        raise ValidationError(
            "%s is %d bytes; expected %d for %dx%d RGBA float32"
            % (path, actual_bytes, expected_bytes, width, height)
        )

    pixels = array.array("f")
    with path.open("rb") as source:
        pixels.fromfile(source, expected_floats)
    if len(pixels) != expected_floats:
        raise ValidationError("short RAW read from %s" % path)

    for index, value in enumerate(pixels):
        if not math.isfinite(value):
            pixel = index // 4
            raise ValidationError(
                "%s contains non-finite value at pixel (%d,%d), channel %d"
                % (path, pixel % width, pixel // width, index % 4)
            )
    return pixels


def load_sequence(
    paths: Mapping[ImageKey, Path], width: int, height: int
) -> Dict[ImageKey, array.array]:
    return {key: load_raw(path, width, height) for key, path in paths.items()}


def image_mse_rgb(a: Sequence[float], b: Sequence[float], sample_step: int) -> float:
    if len(a) != len(b):
        raise ValidationError("cannot compare RAW images with different sizes")
    pixel_count = len(a) // 4
    error = 0.0
    samples = 0
    for pixel in range(0, pixel_count, sample_step):
        base = pixel * 4
        for channel in range(3):
            delta = float(a[base + channel]) - float(b[base + channel])
            error += delta * delta
            samples += 1
    if samples == 0:
        raise ValidationError("MSE received no samples")
    return error / samples


def choose_reference_key(
    key: ImageKey, reference: Mapping[ImageKey, Sequence[float]]
) -> ImageKey:
    if key in reference:
        return key
    same_view_first_frame = (key[0], 0)
    if same_view_first_frame in reference:
        return same_view_first_frame
    same_view = sorted(candidate for candidate in reference if candidate[0] == key[0])
    if len(same_view) == 1:
        return same_view[0]
    raise ValidationError("no unambiguous reference image for view/frame %s" % (key,))


def sequence_reference_mse(
    sequence: Mapping[ImageKey, Sequence[float]],
    reference: Mapping[ImageKey, Sequence[float]],
    sample_step: int,
) -> Mapping[str, object]:
    per_image = {}
    values = []
    for key in sorted(sequence):
        reference_key = choose_reference_key(key, reference)
        mse = image_mse_rgb(sequence[key], reference[reference_key], sample_step)
        per_image["view_%d_frame_%d" % key] = mse
        values.append(mse)
    return {
        "mean": sum(values) / len(values),
        "median": statistics.median(values),
        "max": max(values),
        "per_image": per_image,
    }


def shifted_lr_mse(
    left: Sequence[float],
    right: Sequence[float],
    width: int,
    height: int,
    shift: int,
    sample_step: int,
) -> float:
    # Compare L(x,y) with R(x+shift,y). The overlap is cropped rather than
    # clamped, preventing duplicated edge pixels from biasing the score.
    x_begin = max(0, -shift)
    x_end = min(width, width - shift)
    if x_begin >= x_end:
        return math.inf

    error = 0.0
    samples = 0
    for y in range(0, height, sample_step):
        for x in range(x_begin, x_end, sample_step):
            left_base = (y * width + x) * 4
            right_base = (y * width + x + shift) * 4
            for channel in range(3):
                delta = (
                    float(left[left_base + channel])
                    - float(right[right_base + channel])
                )
                error += delta * delta
                samples += 1
    return error / samples if samples else math.inf


def lr_warp_metrics(
    sequence: Mapping[ImageKey, Sequence[float]],
    width: int,
    height: int,
    expected_frames: int,
    max_warp_pixels: int,
    sample_step: int,
) -> Mapping[str, object]:
    per_frame = {}
    errors = []
    for frame in range(expected_frames):
        left_key = (0, frame)
        right_key = (1, frame)
        if left_key not in sequence or right_key not in sequence:
            continue
        best_shift = 0
        best_error = math.inf
        for shift in range(-max_warp_pixels, max_warp_pixels + 1):
            error = shifted_lr_mse(
                sequence[left_key], sequence[right_key], width, height,
                shift, sample_step,
            )
            if error < best_error:
                best_error = error
                best_shift = shift
        per_frame[str(frame)] = {
            "best_horizontal_shift_pixels": best_shift,
            "mse": best_error,
        }
        errors.append(best_error)
    if not errors:
        return {"frame_count": 0}
    return {
        "frame_count": len(errors),
        "mean_mse": sum(errors) / len(errors),
        "median_mse": statistics.median(errors),
        "max_mse": max(errors),
        "per_frame": per_frame,
    }


def flicker_metrics(
    sequence: Mapping[ImageKey, Sequence[float]],
    expected_views: int,
    expected_frames: int,
    sample_step: int,
) -> Mapping[str, object]:
    per_view = {}
    all_errors = []
    for view in range(expected_views):
        errors = []
        for frame in range(1, expected_frames):
            previous = (view, frame - 1)
            current = (view, frame)
            if previous in sequence and current in sequence:
                errors.append(
                    image_mse_rgb(sequence[previous], sequence[current], sample_step)
                )
        per_view[str(view)] = errors
        all_errors.extend(errors)
    if not all_errors:
        return {"pair_count": 0, "per_view": per_view}
    return {
        "pair_count": len(all_errors),
        "mean_mse": sum(all_errors) / len(all_errors),
        "median_mse": statistics.median(all_errors),
        "max_mse": max(all_errors),
        "per_view": per_view,
    }


def parse_timing(
    path: Path, minimum_frames: int, skip_frames: int = 0
) -> Mapping[str, object]:
    if not path.is_file() or path.stat().st_size == 0:
        raise ValidationError("timing log is missing or empty: %s" % path)

    frame_re = re.compile(r"^FRAME\s+(\d+):\s*$")
    device_re = re.compile(r"^DEVICE\s+(\d+):\s+([0-9eE+.-]+)\s+ms\s*$")
    host_re = re.compile(r"^HOST:\s+([0-9eE+.-]+)\s+ms\s*$")
    stage_re = re.compile(r"^\[(.+)\]\s+([0-9eE+.-]+)\s+ms\s*$")

    frame_order: List[int] = []
    current_frame: Optional[int] = None
    devices: Dict[str, Dict[int, float]] = {}
    hosts: Dict[int, float] = {}
    stage_per_frame: Dict[str, Dict[int, float]] = {}
    host_stage_per_frame: Dict[str, Dict[int, float]] = {}
    section: Optional[str] = None

    with path.open("r", encoding="utf-8", errors="replace") as source:
        for raw_line in source:
            line = raw_line.strip()
            match = frame_re.match(line)
            if match:
                current_frame = int(match.group(1))
                if current_frame in frame_order:
                    raise ValidationError(
                        "%s contains duplicate timing frame %d"
                        % (path, current_frame)
                    )
                frame_order.append(current_frame)
                section = None
                continue
            match = device_re.match(line)
            if match:
                if current_frame is None:
                    raise ValidationError(
                        "DEVICE timing appears before a FRAME in %s" % path
                    )
                device = match.group(1)
                per_frame = devices.setdefault(device, {})
                if current_frame in per_frame:
                    raise ValidationError(
                        "%s contains duplicate DEVICE %s timing for frame %d"
                        % (path, device, current_frame)
                    )
                per_frame[current_frame] = float(match.group(2))
                section = "device"
                continue
            match = host_re.match(line)
            if match:
                if current_frame is None:
                    raise ValidationError(
                        "HOST timing appears before a FRAME in %s" % path
                    )
                if current_frame in hosts:
                    raise ValidationError(
                        "%s contains duplicate HOST timing for frame %d"
                        % (path, current_frame)
                    )
                hosts[current_frame] = float(match.group(1))
                section = "host"
                continue
            match = stage_re.match(line)
            if match and current_frame is not None:
                name = match.group(1)
                value = float(match.group(2))
                target = host_stage_per_frame if section == "host" else stage_per_frame
                per_frame = target.setdefault(name, {})
                # The same stage name can occur once per eye. Sum duplicates
                # within a frame before calculating frame-level percentiles.
                per_frame[current_frame] = per_frame.get(current_frame, 0.0) + value

    if skip_frames < 0:
        raise ValidationError("cannot skip a negative number of timing frames")
    # Tauray numbers timing records across both the renderer warmup and the
    # recorded pass.  Because GPU timestamps are retired a few frames late,
    # the log can start with only the tail of the warmup (for example frames
    # 28 and 29 for a 30-frame warmup) instead of containing every warmup
    # record.  Filter by the absolute frame number rather than dropping the
    # first ``skip_frames`` records, otherwise those missing warmup records
    # incorrectly reduce the measured sample count.
    sampled_frames = [frame for frame in frame_order if frame >= skip_frames]
    skipped_frame_count = len(frame_order) - len(sampled_frames)
    if len(sampled_frames) < minimum_frames:
        raise ValidationError(
            "%s contains %d timing frames at frame index %d or later; "
            "expected at least %d"
            % (path, len(sampled_frames), skip_frames, minimum_frames)
        )
    if not devices or not hosts:
        raise ValidationError("timing log lacks DEVICE or HOST totals: %s" % path)

    sampled_frame_set = set(sampled_frames)
    device_distributions = {}
    for name, per_frame in devices.items():
        missing = [frame for frame in sampled_frames if frame not in per_frame]
        if missing:
            raise ValidationError(
                "%s lacks DEVICE %s timing for sampled frames %s"
                % (path, name, missing)
            )
        device_distributions[name] = distribution(
            [per_frame[frame] for frame in sampled_frames]
        )
    missing_host = [frame for frame in sampled_frames if frame not in hosts]
    if missing_host:
        raise ValidationError(
            "%s lacks HOST timing for sampled frames %s" % (path, missing_host)
        )

    def sampled_stage_distributions(
        stages: Mapping[str, Mapping[int, float]]
    ) -> Mapping[str, Mapping[str, float]]:
        result = {}
        for name, per_frame in sorted(stages.items()):
            values = [
                value for frame, value in per_frame.items()
                if frame in sampled_frame_set
            ]
            if values:
                result[name] = distribution(values)
        return result

    return {
        "frame_count": len(sampled_frames),
        "total_frame_count": len(frame_order),
        "warmup_frame_count": skip_frames,
        "skipped_frame_count": skipped_frame_count,
        "devices": device_distributions,
        "host": distribution([hosts[frame] for frame in sampled_frames]),
        "stages": sampled_stage_distributions(stage_per_frame),
        "host_stages": sampled_stage_distributions(host_stage_per_frame),
    }


def flatten_numeric_fields(value: object, output: Dict[str, float]) -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            if isinstance(child, (int, float)) and not isinstance(child, bool):
                output[str(key).lower()] = float(child)
            else:
                flatten_numeric_fields(child, output)
    elif isinstance(value, list):
        for child in value:
            flatten_numeric_fields(child, output)


def first_field(fields: Mapping[str, float], names: Iterable[str]) -> Optional[float]:
    for name in names:
        if name in fields:
            return fields[name]
    return None


def validate_stats(
    path: Path,
    reference_path: Optional[Path] = None,
    require_fallback_coverage: bool = False,
    require_opposite_fusion_order: bool = False,
    expected_frames: Optional[int] = None,
) -> Mapping[str, object]:
    if not path.is_file() or path.stat().st_size == 0:
        raise ValidationError("v2.1 stats JSONL is missing or empty: %s" % path)

    records = []
    hashes: Dict[str, Mapping[str, str]] = {}
    fused_hashes: Dict[str, Mapping[str, str]] = {}
    dispatch_orders: Dict[str, str] = {}
    direction_statistics: Dict[str, object] = {}
    stereo_reuse_values = set()
    fallback_pixels = 0
    with path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValidationError(
                    "invalid JSONL at %s:%d: %s" % (path, line_number, error)
                )
            if not isinstance(record, dict):
                raise ValidationError("stats record %d is not an object" % line_number)

            counter_groups: List[Mapping[str, object]] = []
            if record.get("schema") == "tauray.stereo-restir-v2.1.stats.v1":
                directions = record.get("directions")
                if not isinstance(directions, list) or len(directions) != 2:
                    raise ValidationError(
                        "stats record %d must contain two directions" % line_number
                    )
                counter_groups.extend(
                    direction for direction in directions if isinstance(direction, dict)
                )
                if len(counter_groups) != 2:
                    raise ValidationError(
                        "stats record %d contains a non-object direction" % line_number
                    )

                frame = record.get("frame")
                stereo_reuse = record.get("stereo_reuse")
                native_hash = record.get("native_reservoir_hash")
                if (
                    not isinstance(frame, int)
                    or not isinstance(stereo_reuse, bool)
                    or not isinstance(native_hash, dict)
                ):
                    raise ValidationError(
                        "stats record %d lacks frame/stereo_reuse/native hash"
                        % line_number
                    )
                stereo_reuse_values.add(stereo_reuse)
                left_hash = native_hash.get("left")
                right_hash = native_hash.get("right")
                if not isinstance(left_hash, str) or not isinstance(right_hash, str):
                    raise ValidationError(
                        "stats record %d has malformed native reservoir hashes"
                        % line_number
                    )
                frame_key = str(frame)
                if frame_key in hashes:
                    raise ValidationError("duplicate stats frame %d" % frame)
                hashes[frame_key] = {"left": left_hash, "right": right_hash}

                fused_hash = record.get("fused_reservoir_hash")
                if stereo_reuse and fused_hash is None:
                    raise ValidationError(
                        "reuse-on stats record %d lacks fused reservoir hash"
                        % line_number
                    )
                if fused_hash is not None:
                    if not isinstance(fused_hash, dict):
                        raise ValidationError(
                            "stats record %d has malformed fused reservoir hash"
                            % line_number
                        )
                    fused_left = fused_hash.get("left")
                    fused_right = fused_hash.get("right")
                    if not isinstance(fused_left, str) or not isinstance(
                        fused_right, str
                    ):
                        raise ValidationError(
                            "stats record %d has malformed fused reservoir hashes"
                            % line_number
                        )
                    fused_hashes[frame_key] = {
                        "left": fused_left,
                        "right": fused_right,
                    }

                dispatch_order = record.get("fusion_dispatch_order")
                if not isinstance(dispatch_order, str):
                    raise ValidationError(
                        "stats record %d lacks fusion_dispatch_order" % line_number
                    )
                dispatch_orders[frame_key] = dispatch_order
                # Preserve only deterministic algorithm diagnostics. Timing is
                # deliberately outside this payload because dispatch order can
                # change scheduling noise without changing the estimator.
                direction_statistics[frame_key] = directions
            else:
                counter_groups.append(record)

            for group in counter_groups:
                fields: Dict[str, float] = {}
                flatten_numeric_fields(group, fields)
                attempted = first_field(
                    fields, ("attempted", "primary_hits", "primary_hit")
                )
                projected = first_field(fields, ("projection_valid", "projected"))
                surfaced = first_field(fields, ("surface_valid", "surface_matches"))
                shifted = first_field(fields, ("shift_success", "shift_valid"))
                fused = first_field(fields, ("fusion_valid", "fusion_success"))
                selected = first_field(
                    fields, ("source_selected", "cross_eye_selected", "cross_selected")
                )

                comparisons = (
                    (projected, attempted, "projection_valid <= attempted"),
                    (surfaced, projected, "surface_valid <= projection_valid"),
                    (shifted, surfaced, "shift_success <= surface_valid"),
                    (selected, fused if fused is not None else shifted,
                     "source_selected <= fusion_valid/shift_success"),
                )
                for lower, upper, label in comparisons:
                    if lower is not None and upper is not None and lower > upper:
                        raise ValidationError(
                            "stats record %d violates %s (%s > %s)"
                            % (line_number, label, lower, upper)
                        )

                rejected = group.get("rejected")
                if (
                    attempted is not None
                    and fused is not None
                    and isinstance(rejected, dict)
                ):
                    rejected_values = list(rejected.values())
                    if not all(
                        isinstance(value, (int, float)) and not isinstance(value, bool)
                        for value in rejected_values
                    ):
                        raise ValidationError(
                            "stats record %d has non-numeric rejection counters"
                            % line_number
                        )
                    if sum(float(value) for value in rejected_values) + fused != attempted:
                        raise ValidationError(
                            "stats record %d rejection counters do not close"
                            % line_number
                        )

                invariants = group.get("invariants")
                if isinstance(invariants, dict):
                    failed = [name for name, value in invariants.items() if value is not True]
                    if failed:
                        raise ValidationError(
                            "stats record %d reports failed invariants: %s"
                            % (line_number, ", ".join(failed))
                        )
                fallback = group.get("fallback_verification")
                if isinstance(fallback, dict):
                    pixels = fallback.get("pixels")
                    reservoir_mismatch = fallback.get("reservoir_mismatch")
                    color_mismatch = fallback.get("color_mismatch")
                    if not all(
                        isinstance(value, int) and not isinstance(value, bool)
                        for value in (pixels, reservoir_mismatch, color_mismatch)
                    ):
                        raise ValidationError(
                            "stats record %d has malformed fallback verification"
                            % line_number
                        )
                    if reservoir_mismatch != 0 or color_mismatch != 0:
                        raise ValidationError(
                            "stats record %d reports a bitwise fallback mismatch"
                            % line_number
                        )
                    fallback_pixels += pixels
            records.append(record)

    if not records:
        raise ValidationError("v2.1 stats JSONL has no records: %s" % path)
    if expected_frames is not None:
        expected_frame_keys = {str(frame) for frame in range(expected_frames)}
        if len(records) != expected_frames or set(hashes) != expected_frame_keys:
            raise ValidationError(
                "%s contains stats frames %s; expected exactly 0..%d"
                % (path, ",".join(sorted(hashes)), expected_frames - 1)
            )
    summary: Dict[str, object] = {
        "record_count": len(records),
        "native_reservoir_hash": hashes,
        "fused_reservoir_hash": fused_hashes,
        "fusion_dispatch_order": dispatch_orders,
        "direction_statistics": direction_statistics,
        "fallback_pixel_count": fallback_pixels,
    }
    if len(stereo_reuse_values) > 1:
        raise ValidationError("stats file mixes reuse-on and reuse-off records")
    summary["stereo_reuse"] = (
        next(iter(stereo_reuse_values)) if stereo_reuse_values else None
    )
    if require_fallback_coverage and fallback_pixels == 0:
        raise ValidationError("stats did not exercise any invalid fallback pixel")
    if require_fallback_coverage:
        summary["fallback_coverage_satisfied"] = True
    if reference_path is not None:
        reference = validate_stats(
            reference_path, expected_frames=expected_frames
        )
        reference_hashes = reference.get("native_reservoir_hash")
        if hashes != reference_hashes:
            raise ValidationError(
                "native reservoir hashes differ between %s and %s"
                % (path, reference_path)
            )
        summary["native_reservoir_hash_matches_reference"] = True
        reference_fused_hashes = reference.get("fused_reservoir_hash")
        if summary["stereo_reuse"] and reference.get("stereo_reuse"):
            if fused_hashes != reference_fused_hashes:
                raise ValidationError(
                    "fused reservoir hashes differ between %s and %s"
                    % (path, reference_path)
                )
            summary["fused_reservoir_hash_matches_reference"] = True
            if direction_statistics != reference.get("direction_statistics"):
                raise ValidationError(
                    "algorithm statistics differ between %s and %s"
                    % (path, reference_path)
                )
            summary["direction_statistics_match_reference"] = True
        if require_opposite_fusion_order:
            reference_orders = reference.get("fusion_dispatch_order")
            if not isinstance(reference_orders, dict) or not dispatch_orders:
                raise ValidationError("fusion dispatch order data is missing")
            if set(dispatch_orders) != set(reference_orders):
                raise ValidationError("fusion dispatch order frame sets differ")
            if any(
                dispatch_orders[frame] == reference_orders[frame]
                for frame in dispatch_orders
            ):
                raise ValidationError(
                    "fusion dispatch orders are not opposite for every frame"
                )
            summary["fusion_dispatch_order_is_opposite"] = True
        summary["reference"] = str(reference_path)
    return summary


def validate_status_masks(
    directory: Path,
    width: int,
    height: int,
    expected_frames: int,
    stats: Optional[Mapping[str, object]] = None,
) -> Mapping[str, object]:
    if not directory.is_dir():
        raise ValidationError("status directory does not exist: %s" % directory)
    filename_re = re.compile(
        r"^status_(?P<eye>left|right)_(?P<frame>\d{6})\.u32$"
    )
    paths: Dict[Tuple[str, int], Path] = {}
    for path in directory.iterdir():
        match = filename_re.match(path.name)
        if match and path.is_file():
            key = (match.group("eye"), int(match.group("frame")))
            if key in paths:
                raise ValidationError("duplicate status mask %s" % (key,))
            paths[key] = path
    expected = {
        (eye, frame)
        for eye in ("left", "right")
        for frame in range(expected_frames)
    }
    if set(paths) != expected:
        raise ValidationError(
            "status mask indices do not match expectation; missing=%s unexpected=%s"
            % (sorted(expected - set(paths)), sorted(set(paths) - expected))
        )

    expected_bytes = width * height * 4
    totals = {
        "attempted": 0,
        "projection_valid": 0,
        "surface_valid": 0,
        "shift_success": 0,
        "fusion_valid": 0,
        "source_selected": 0,
        "reciprocal": 0,
        "fallback": 0,
        "rejected_projection": 0,
        "rejected_surface": 0,
        "rejected_empty_reservoir": 0,
        "rejected_shift": 0,
        "rejected_weight": 0,
    }
    for key, path in sorted(paths.items()):
        if path.stat().st_size != expected_bytes:
            raise ValidationError(
                "%s is %d bytes; expected %d"
                % (path, path.stat().st_size, expected_bytes)
            )
        values = array.array("I")
        with path.open("rb") as source:
            values.fromfile(source, width * height)
        for value in values:
            attempted = bool(value & (1 << 0))
            projection = bool(value & (1 << 1))
            surface = bool(value & (1 << 2))
            shift_success = bool(value & (1 << 3))
            fused = bool(value & (1 << 4))
            selected = bool(value & (1 << 5))
            reciprocal = bool(value & (1 << 6))
            totals["attempted"] += int(attempted)
            totals["projection_valid"] += int(projection)
            totals["surface_valid"] += int(surface)
            totals["shift_success"] += int(shift_success)
            totals["fusion_valid"] += int(fused)
            totals["source_selected"] += int(selected)
            totals["reciprocal"] += int(reciprocal)
            totals["fallback"] += int(attempted and not fused)
            rejection_names = {
                1: "rejected_projection",
                2: "rejected_surface",
                3: "rejected_empty_reservoir",
                4: "rejected_shift",
                5: "rejected_weight",
            }
            rejection = value >> 8
            if rejection not in (0, *rejection_names):
                raise ValidationError(
                    "unknown status rejection code %d in %s"
                    % (rejection, path)
                )
            if rejection:
                totals[rejection_names[rejection]] += 1

    result: Dict[str, object] = {
        "directory": str(directory),
        "file_count": len(paths),
        "counts": totals,
    }
    if stats is not None:
        expected_totals = {name: 0 for name in totals}
        direction_statistics = stats.get("direction_statistics")
        if not isinstance(direction_statistics, dict):
            raise ValidationError("stats summary lacks direction statistics")
        for directions in direction_statistics.values():
            if not isinstance(directions, list):
                raise ValidationError("malformed stats direction statistics")
            for direction in directions:
                if not isinstance(direction, dict):
                    raise ValidationError("malformed stats direction entry")
                attempted = int(direction["attempted"])
                fused = int(direction["fusion_valid"])
                expected_totals["attempted"] += attempted
                expected_totals["projection_valid"] += int(
                    direction["projection_valid"]
                )
                expected_totals["surface_valid"] += int(
                    direction["surface_valid"]
                )
                expected_totals["shift_success"] += int(
                    direction["shift_success"]
                )
                expected_totals["fusion_valid"] += fused
                expected_totals["source_selected"] += int(
                    direction["source_selected"]
                )
                expected_totals["reciprocal"] += int(direction["reciprocal"])
                expected_totals["fallback"] += attempted - fused
                rejected = direction["rejected"]
                expected_totals["rejected_projection"] += int(
                    rejected["projection"]
                )
                expected_totals["rejected_surface"] += int(
                    rejected["surface"]
                )
                expected_totals["rejected_empty_reservoir"] += int(
                    rejected["empty_reservoir"]
                )
                expected_totals["rejected_shift"] += int(rejected["shift"])
                expected_totals["rejected_weight"] += int(rejected["weight"])
        if totals != expected_totals:
            raise ValidationError(
                "status counts differ from stats; status=%s stats=%s"
                % (totals, expected_totals)
            )
        result["matches_stats"] = True
    return result


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequence", type=Path, help="directory containing RAW files")
    parser.add_argument("--reference", type=Path, help="reference RAW sequence directory")
    parser.add_argument("--reference-frames", type=int, default=1)
    parser.add_argument(
        "--require-bitwise-reference",
        action="store_true",
        help="require every RAW file to be byte-identical to its reference",
    )
    parser.add_argument("--width", type=int)
    parser.add_argument("--height", type=int)
    parser.add_argument("--expected-views", type=int, default=2)
    parser.add_argument("--expected-frames", type=int, default=1)
    parser.add_argument("--prefix", default="eye_")
    parser.add_argument("--sample-step", type=int, default=1)
    parser.add_argument("--max-warp-pixels", type=int, default=16)
    parser.add_argument("--max-mse", type=float)
    parser.add_argument("--timing", type=Path)
    parser.add_argument("--minimum-timing-frames", type=int, default=1)
    parser.add_argument("--skip-timing-frames", type=int, default=0)
    parser.add_argument("--stats", type=Path)
    parser.add_argument("--stats-reference", type=Path)
    parser.add_argument("--expected-stats-frames", type=int)
    parser.add_argument("--require-fallback-coverage", action="store_true")
    parser.add_argument("--require-opposite-fusion-order", action="store_true")
    parser.add_argument("--status-directory", type=Path)
    parser.add_argument("--summary", type=Path)
    return parser


def run(args: argparse.Namespace) -> Mapping[str, object]:
    if args.sample_step < 1:
        raise ValidationError("--sample-step must be at least one")
    if args.max_warp_pixels < 0:
        raise ValidationError("--max-warp-pixels cannot be negative")
    if args.skip_timing_frames < 0:
        raise ValidationError("--skip-timing-frames cannot be negative")

    summary: Dict[str, object] = {}
    sequence: Optional[Dict[ImageKey, array.array]] = None
    if args.sequence is not None:
        if not args.width or not args.height:
            raise ValidationError("--width and --height are required with --sequence")
        paths = discover_raw_sequence(
            args.sequence, args.prefix, args.expected_views, args.expected_frames
        )
        sequence = load_sequence(paths, args.width, args.height)
        summary["raw"] = {
            "directory": str(args.sequence),
            "image_count": len(sequence),
            "width": args.width,
            "height": args.height,
            "all_finite": True,
        }
        summary["left_right_warp"] = lr_warp_metrics(
            sequence, args.width, args.height, args.expected_frames,
            args.max_warp_pixels, args.sample_step,
        )
        summary["flicker"] = flicker_metrics(
            sequence, args.expected_views, args.expected_frames, args.sample_step
        )

    if args.reference is not None:
        if sequence is None:
            raise ValidationError("--reference requires --sequence")
        reference_paths = discover_raw_sequence(
            args.reference, args.prefix, args.expected_views, args.reference_frames
        )
        reference = load_sequence(reference_paths, args.width, args.height)
        reference_mse = sequence_reference_mse(
            sequence, reference, args.sample_step
        )
        summary["reference_mse"] = reference_mse
        if args.max_mse is not None and float(reference_mse["mean"]) > args.max_mse:
            raise ValidationError(
                "reference MSE %s exceeds threshold %s"
                % (reference_mse["mean"], args.max_mse)
            )
        if args.require_bitwise_reference:
            if set(paths) != set(reference_paths):
                raise ValidationError(
                    "bitwise reference comparison requires identical view/frame indices"
                )
            for key in sorted(paths):
                if paths[key].read_bytes() != reference_paths[key].read_bytes():
                    raise ValidationError(
                        "RAW image %s is not bitwise identical to its reference"
                        % (key,)
                    )
            summary["reference_bitwise_identical"] = True
    elif args.require_bitwise_reference:
        raise ValidationError("--require-bitwise-reference requires --reference")

    if args.timing is not None:
        summary["timing"] = parse_timing(
            args.timing,
            args.minimum_timing_frames,
            args.skip_timing_frames,
        )
    stats_summary: Optional[Mapping[str, object]] = None
    if args.stats is not None:
        stats_summary = validate_stats(
            args.stats,
            args.stats_reference,
            args.require_fallback_coverage,
            args.require_opposite_fusion_order,
            args.expected_stats_frames,
        )
        summary["stats"] = stats_summary
    elif args.stats_reference is not None:
        raise ValidationError("--stats-reference requires --stats")
    if args.status_directory is not None:
        if not args.width or not args.height:
            raise ValidationError(
                "--width and --height are required with --status-directory"
            )
        summary["status"] = validate_status_masks(
            args.status_directory,
            args.width,
            args.height,
            args.expected_stats_frames or args.expected_frames,
            stats_summary,
        )

    if not summary:
        raise ValidationError("nothing to validate; pass --sequence, --timing, or --stats")
    return summary


def main() -> int:
    parser = make_parser()
    args = parser.parse_args()
    try:
        summary = run(args)
        encoded = json.dumps(summary, indent=2, sort_keys=True)
        print(encoded)
        if args.summary is not None:
            args.summary.parent.mkdir(parents=True, exist_ok=True)
            args.summary.write_text(encoded + "\n", encoding="utf-8")
        return 0
    except (OSError, ValidationError) as error:
        print("validation failed: %s" % error, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
