"""Reproducible headless benchmark driver for Tauray Stable Sample Caching.

The script runs four single-GPU configurations in this order:

1. SSC with adaptive primary tracing and adaptive shading.
2. SSC with multi primary tracing and adaptive shading (trace-only control).
3. A non-accumulating, one-sample-per-pixel path-tracer baseline.
4. A non-accumulating, high-sample path-tracer reference.

SSC acceptance checks require aligned, completed GPU statistics with the full
counter schema. Missing observability is a failure rather than a skipped check.

Captured images are uncompressed float OpenEXR files.  This makes it possible
to scan every output value for NaN/Inf and compute linear-RGB MSE using only
the Python standard library. Both SSC and the 1 spp baseline are compared
against the same high-sample reference. For a fixed camera, adjacent frames
also provide an explicitly identity-reprojected temporal MSE.

Example:

    python test/ssc_benchmark.py \
        --tauray build/tauray.exe \
        --scene data/scene.glb \
        --output-dir benchmark/ssc

Use ``python test/ssc_benchmark.py --self-test`` to run the dependency-free
parser, OpenEXR, MSE, and acceptance-check unit tests.
"""

import argparse
import concurrent.futures
import csv
import datetime
import json
import math
import pathlib
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import unittest


EXR_MAGIC = b"\x76\x2f\x31\x01"
SSC_STATS_MARKER = "SSC_STATS"
NUMBER_PATTERN = (
    r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
)
KEY_VALUE_RE = re.compile(
    r"\b([A-Za-z_][A-Za-z0-9_.-]*)=(" + NUMBER_PATTERN + r")"
)
SSC_STATS_PAYLOAD_RE = re.compile(
    r"(?:[A-Za-z_][A-Za-z0-9_.-]*=[+-]?\d+)"
    r"(?:\s+[A-Za-z_][A-Za-z0-9_.-]*=[+-]?\d+)*"
)
FRAME_RE = re.compile(r"\bFRAME\s+(\d+)\s*:")
DEVICE_RE = re.compile(r"\bDEVICE\s+(\d+)\s*:")
HOST_RE = re.compile(r"\bHOST\s*:")
GPU_EVENT_RE = re.compile(
    r"\[([^\[\]]+)\]\s*(" + NUMBER_PATTERN + r")\s*ms\b"
)
NONFINITE_LOG_RE = re.compile(
    r"\b(?:NaN|Inf(?:inity)?)\s+pixel\s+at\b", re.IGNORECASE
)

REQUIRED_SSC_GPU_KEYS = (
    "frame",
    "view",
    "history_valid",
    "gpu_ready",
    "reprojection_attempts",
    "reprojected",
    "reprojection_dropped",
    "evicted",
    "primary_rays",
    "primary_new_rays",
    "primary_validation_rays",
    "validation_passed",
    "validation_failed",
    "fallback_primary_rays",
    "shade_selected",
    "shade_forced",
    "shade_evaluated",
    "secondary_rays",
    "shadow_rays",
    "occupied_samples",
    "visible_samples",
    "empty_resolve_pixels",
    "nonfinite_radiance",
    "worklist_overflow",
    "invalid_masks",
    "invalid_first_hits",
    "resolve_reference_mismatch",
    "resolve_nearest_unshaded_hits",
)


class BenchmarkError(RuntimeError):
    """An operational error that prevents a meaningful benchmark run."""


def parse_number(value):
    """Parse a finite decimal token as int where possible, otherwise float."""
    if re.fullmatch(r"[+-]?\d+", value):
        return int(value)
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("non-finite numeric token: " + value)
    return result


def normalize_key(key):
    return key.replace("-", "_").replace(".", "_").lower()


def parse_ssc_stats(output):
    """Return one numeric dictionary for each line containing SSC_STATS."""
    records = []
    for line_number, line in enumerate(output.splitlines(), start=1):
        if SSC_STATS_MARKER not in line:
            continue
        if line.count(SSC_STATS_MARKER) != 1:
            raise BenchmarkError(
                "line {} contains multiple SSC_STATS markers".format(
                    line_number
                )
            )
        payload = line.split(SSC_STATS_MARKER, 1)[1].strip()
        if not SSC_STATS_PAYLOAD_RE.fullmatch(payload):
            raise BenchmarkError(
                "line {} has malformed SSC_STATS integer payload: {}"
                .format(line_number, payload)
            )
        values = {}
        for key, value in KEY_VALUE_RE.findall(payload):
            values[normalize_key(key)] = parse_number(value)
        if values:
            records.append(values)
    return records


def merge_stats_by_frame(records):
    """Merge split counter lines that carry the same explicit frame number."""
    merged = []
    frame_to_index = {}
    for record in records:
        frame = record.get("frame")
        if frame is None:
            merged.append(dict(record))
            continue
        if frame not in frame_to_index:
            frame_to_index[frame] = len(merged)
            merged.append(dict(record))
        else:
            merged[frame_to_index[frame]].update(record)
    return merged


def parse_gpu_timings(output):
    """Parse Tauray SIMPLE timing output, retaining device events only."""
    records = []
    current_frame = None
    current_device = None
    for line in output.splitlines():
        frame_match = FRAME_RE.search(line)
        if frame_match:
            current_frame = int(frame_match.group(1))
            current_device = None
            continue

        device_match = DEVICE_RE.search(line)
        if device_match:
            current_device = int(device_match.group(1))
            continue
        if HOST_RE.search(line):
            current_device = None
            continue

        if current_frame is None or current_device is None:
            continue
        event_match = GPU_EVENT_RE.search(line)
        if not event_match:
            continue
        records.append(
            {
                "frame": current_frame,
                "device": current_device,
                "pass": event_match.group(1).strip(),
                "milliseconds": float(event_match.group(2)),
            }
        )
    return records


def select_last_stats_frames(records, frame_count):
    """Select the final measured frames, excluding preceding warmup records."""
    merged = merge_stats_by_frame(records)
    if frame_count <= 0:
        return []
    return merged[-frame_count:]


def select_last_timing_frames(records, frame_count):
    if frame_count <= 0 or not records:
        return []
    frame_order = []
    seen = set()
    for record in records:
        frame = record["frame"]
        if frame not in seen:
            seen.add(frame)
            frame_order.append(frame)
    retained = set(frame_order[-frame_count:])
    return [record for record in records if record["frame"] in retained]


def aggregate(values):
    finite = [float(value) for value in values if math.isfinite(float(value))]
    if not finite:
        return {
            "count": 0,
            "sum": 0.0,
            "mean": None,
            "minimum": None,
            "maximum": None,
            "last": None,
        }
    return {
        "count": len(finite),
        "sum": math.fsum(finite),
        "mean": math.fsum(finite) / len(finite),
        "minimum": min(finite),
        "maximum": max(finite),
        "last": finite[-1],
    }


def aggregate_stats(records):
    keys = sorted(
        {
            key
            for record in records
            for key in record
            if key != "frame"
        }
    )
    return {
        key: aggregate(
            [record[key] for record in records if key in record]
        )
        for key in keys
    }


def aggregate_gpu_timings(records):
    names = sorted({record["pass"] for record in records})
    return {
        name: aggregate(
            [
                record["milliseconds"]
                for record in records
                if record["pass"] == name
            ]
        )
        for name in names
    }


def make_check(status, message, **details):
    result = {"status": status, "message": message}
    result.update(details)
    return result


def completed_gpu_records(records):
    return [
        record
        for record in records
        if int(record.get("gpu_ready", 0)) == 1
    ]


def records_by_frame(records):
    result = {}
    duplicates = []
    for record in records:
        if "frame" not in record:
            continue
        frame = int(record["frame"])
        if frame in result:
            duplicates.append(frame)
        result[frame] = record
    return result, sorted(set(duplicates))


def check_gpu_counter_contract(
    adaptive_records,
    multi_records,
    expected_completed_frames=None,
):
    """Require the expected aligned frames and the full SSC counter schema."""
    runs = {
        "ssc_adaptive": completed_gpu_records(adaptive_records),
        "ssc_multi": completed_gpu_records(multi_records),
    }
    details = {}
    failed = False
    frame_sets = {}
    common_zero_keys = (
        "nonfinite_radiance",
        "worklist_overflow",
        "invalid_masks",
        "invalid_first_hits",
        "resolve_reference_mismatch",
    )

    for name, records in runs.items():
        by_frame, duplicates = records_by_frame(records)
        frame_sets[name] = set(by_frame)
        missing = []
        invariant_errors = []
        if not records:
            invariant_errors.append("no completed gpu_ready=1 records")
        if duplicates:
            invariant_errors.append(
                "duplicate completed frames: " +
                ", ".join(str(frame) for frame in duplicates)
            )
        if (
            expected_completed_frames is not None
            and len(by_frame) != expected_completed_frames
        ):
            invariant_errors.append(
                "expected {} completed gpu_ready=1 frames, got {}".format(
                    expected_completed_frames, len(by_frame)
                )
            )

        for frame, record in sorted(by_frame.items()):
            absent = [
                key for key in REQUIRED_SSC_GPU_KEYS if key not in record
            ]
            if absent:
                missing.append({"frame": frame, "keys": absent})
                continue

            for key in REQUIRED_SSC_GPU_KEYS:
                if float(record[key]) < 0.0:
                    invariant_errors.append(
                        "frame {} has negative {}={}".format(
                            frame, key, record[key]
                        )
                    )
            attempts = int(record["reprojection_attempts"])
            reprojected = int(record["reprojected"])
            dropped = int(record["reprojection_dropped"])
            if reprojected > attempts or dropped != attempts - reprojected:
                invariant_errors.append(
                    "frame {} has inconsistent reprojection counters".format(
                        frame
                    )
                )
            primary = int(record["primary_rays"])
            primary_parts = (
                int(record["primary_new_rays"]) +
                int(record["primary_validation_rays"])
            )
            if primary != primary_parts:
                invariant_errors.append(
                    "frame {} has primary_rays={} but parts sum to {}".format(
                        frame, primary, primary_parts
                    )
                )
            validation_total = (
                int(record["validation_passed"]) +
                int(record["validation_failed"])
            )
            if validation_total > int(record["primary_validation_rays"]):
                invariant_errors.append(
                    "frame {} validates more samples than validation rays"
                    .format(frame)
                )
            occupied = int(record["occupied_samples"])
            visible = int(record["visible_samples"])
            if visible > occupied:
                invariant_errors.append(
                    "frame {} has visible_samples > occupied_samples".format(
                        frame
                    )
                )
            selected = int(record["shade_selected"])
            forced = int(record["shade_forced"])
            evaluated = int(record["shade_evaluated"])
            if forced > selected or evaluated > selected:
                invariant_errors.append(
                    "frame {} has inconsistent shading counters".format(frame)
                )
            # Both SSC benchmark variants use adaptive shading; only their
            # primary-ray tracing modes differ.
            adaptive_shading = name in ("ssc_adaptive", "ssc_multi")
            if adaptive_shading:
                if forced != 0:
                    invariant_errors.append(
                        "frame {} has adaptive shade_forced={}"
                        .format(frame, forced)
                    )
                if int(record["fallback_primary_rays"]) != 0:
                    invariant_errors.append(
                        "frame {} has adaptive fallback_primary_rays={}"
                        .format(frame, record["fallback_primary_rays"])
                    )
                if evaluated != selected:
                    invariant_errors.append(
                        "frame {} selected {} samples but evaluated {}"
                        .format(frame, selected, evaluated)
                    )
            elif int(record["empty_resolve_pixels"]) != 0:
                invariant_errors.append(
                    "frame {} has empty_resolve_pixels={}"
                    .format(frame, record["empty_resolve_pixels"])
                )
            for key in common_zero_keys:
                if int(record[key]) != 0:
                    invariant_errors.append(
                        "frame {} has {}={}".format(
                            frame, key, record[key]
                        )
                    )

        details[name] = {
            "completed_frames": sorted(by_frame),
            "completed_frame_count": len(by_frame),
            "missing_keys": missing,
            "invariant_errors": invariant_errors,
        }
        if missing or invariant_errors:
            failed = True

    adaptive_frames = frame_sets["ssc_adaptive"]
    multi_frames = frame_sets["ssc_multi"]
    if adaptive_frames != multi_frames:
        failed = True
    alignment = {
        "aligned": adaptive_frames == multi_frames,
        "common_frames": sorted(adaptive_frames & multi_frames),
        "adaptive_only": sorted(adaptive_frames - multi_frames),
        "multi_only": sorted(multi_frames - adaptive_frames),
    }
    if not alignment["common_frames"]:
        failed = True

    return make_check(
        "fail" if failed else "pass",
        (
            "SSC completed GPU records are missing, misaligned, or invalid."
            if failed
            else "SSC completed GPU records are aligned and complete."
        ),
        required_keys=list(REQUIRED_SSC_GPU_KEYS),
        expected_completed_frame_count=expected_completed_frames,
        frame_alignment=alignment,
        runs=details,
    )


def check_primary_reduction(adaptive_records, multi_records):
    adaptive, adaptive_duplicates = records_by_frame(
        completed_gpu_records(adaptive_records)
    )
    multi, multi_duplicates = records_by_frame(
        completed_gpu_records(multi_records)
    )
    adaptive_frames = set(adaptive)
    multi_frames = set(multi)
    common_frames = sorted(adaptive_frames & multi_frames)
    errors = []
    if adaptive_duplicates or multi_duplicates:
        errors.append("duplicate completed GPU frame records")
    if adaptive_frames != multi_frames:
        errors.append("completed GPU frame sets are not aligned")
    if not common_frames:
        errors.append("no common completed GPU frames")
    for frame in common_frames:
        if "primary_rays" not in adaptive[frame] or \
           "primary_rays" not in multi[frame]:
            errors.append("frame {} lacks primary_rays".format(frame))

    if errors:
        return make_check(
            "fail",
            "Primary-ray comparison lacks aligned complete GPU records.",
            errors=errors,
            common_frames=common_frames,
        )

    adaptive_total = math.fsum(
        float(adaptive[frame]["primary_rays"]) for frame in common_frames
    )
    multi_total = math.fsum(
        float(multi[frame]["primary_rays"]) for frame in common_frames
    )
    passed = adaptive_total < multi_total
    return make_check(
        "pass" if passed else "fail",
        (
            "Adaptive primary tracing used fewer rays than multi."
            if passed
            else "Adaptive primary tracing did not use fewer rays than multi."
        ),
        counter="primary_rays",
        compared_frames=common_frames,
        compared_frame_count=len(common_frames),
        adaptive_total=adaptive_total,
        multi_total=multi_total,
    )


def check_shading_budget(
    adaptive_records,
    width,
    height,
    shading_rate,
    tolerance=0.02,
):
    usable = completed_gpu_records(adaptive_records)
    if not usable:
        return make_check(
            "fail",
            "No completed adaptive GPU records were available for shading.",
        )

    # The total budget uses positive round-half-up, matching the shader and
    # C++ oracle. Baseline, unshaded, and ordinary importance candidates all
    # participate in the same probabilistic threshold.
    expected = float(math.floor(
        float(width * height) * max(shading_rate, 0.0) + 0.5
    ))
    frames = []
    outlier_frames = []
    accounting_errors = []
    selected_values = []
    evaluated_values = []
    forced_total = 0.0

    def relative_error(value):
        if expected == 0.0:
            return 0.0 if value == 0.0 else None
        return abs(value - expected) / expected

    for record in usable:
        frame = int(record.get("frame", -1))
        missing = [
            key
            for key in (
                "shade_selected", "shade_evaluated", "shade_forced",
                "fallback_primary_rays", "worklist_overflow",
            )
            if key not in record
        ]
        if missing:
            error = {
                "frame": frame,
                "error": "missing " + ", ".join(missing),
            }
            accounting_errors.append(error)
            frames.append({
                "frame": frame,
                "accounting_valid": False,
                "error": error["error"],
            })
            continue
        selected = float(record["shade_selected"])
        evaluated = float(record["shade_evaluated"])
        forced = float(record["shade_forced"])
        fallback = float(record["fallback_primary_rays"])
        overflow = float(record["worklist_overflow"])
        accounting_valid = (
            all(math.isfinite(value) for value in (
                selected, evaluated, forced, fallback, overflow
            )) and
            selected >= 0.0 and
            evaluated == selected and
            forced == 0.0 and
            fallback == 0.0 and
            overflow == 0.0
        )
        selected_relative_error = (
            relative_error(selected)
            if accounting_valid else None
        )
        evaluated_relative_error = (
            relative_error(evaluated)
            if accounting_valid else None
        )
        within_frame_tolerance = (
            accounting_valid and
            selected_relative_error is not None and
            evaluated_relative_error is not None and
            selected_relative_error <= tolerance and
            evaluated_relative_error <= tolerance
        )
        item = {
            "frame": frame,
            "selected_total": selected,
            "evaluated_total": evaluated,
            "forced": forced,
            "fallback_primary_rays": fallback,
            "expected_total": expected,
            "selected_relative_error": selected_relative_error,
            "evaluated_relative_error": evaluated_relative_error,
            "accounting_valid": accounting_valid,
            "within_frame_tolerance": within_frame_tolerance,
        }
        frames.append(item)
        if not accounting_valid:
            accounting_errors.append({
                "frame": frame,
                "error": (
                    "requires finite selected=evaluated, shade_forced=0, "
                    "fallback_primary_rays=0, and worklist_overflow=0"
                ),
                "selected": selected,
                "evaluated": evaluated,
                "forced": forced,
                "fallback_primary_rays": fallback,
                "worklist_overflow": overflow,
            })
            continue

        forced_total += forced
        selected_values.append(selected)
        evaluated_values.append(evaluated)
        if not within_frame_tolerance:
            outlier_frames.append(item)

    valid_frame_count = len(selected_values)
    selected_mean = (
        math.fsum(selected_values) / valid_frame_count
        if valid_frame_count else None
    )
    evaluated_mean = (
        math.fsum(evaluated_values) / valid_frame_count
        if valid_frame_count else None
    )
    selected_mean_relative_error = (
        relative_error(selected_mean) if selected_mean is not None else None
    )
    evaluated_mean_relative_error = (
        relative_error(evaluated_mean) if evaluated_mean is not None else None
    )
    aggregate_within_tolerance = (
        selected_mean_relative_error is not None and
        evaluated_mean_relative_error is not None and
        selected_mean_relative_error <= tolerance and
        evaluated_mean_relative_error <= tolerance
    )
    selected_frame_errors = [
        item["selected_relative_error"]
        for item in frames
        if item.get("selected_relative_error") is not None
    ]
    evaluated_frame_errors = [
        item["evaluated_relative_error"]
        for item in frames
        if item.get("evaluated_relative_error") is not None
    ]
    passed = (
        not accounting_errors and
        valid_frame_count == len(usable) and
        aggregate_within_tolerance
    )
    return make_check(
        "pass" if passed else "fail",
        (
            "Adaptive mean selected/evaluated shading stayed within budget."
            if passed
            else (
                "Adaptive mean shading exceeded the ±2% budget band or "
                "counter accounting was invalid."
            )
        ),
        accounting=(
            "shade_selected and shade_evaluated are the complete adaptive "
            "shading budget"
        ),
        selected_key="shade_selected",
        semantics=(
            "baseline, c_s=0, and ordinary importance work share one budget; "
            "adaptive fallback is disabled"
        ),
        rounding="positive round-half-up of shading_rate * pixel_count",
        acceptance_scope=(
            "aggregate mean across completed GPU frames; per-frame crossing-"
            "bin deviations are diagnostic"
        ),
        total_key="shade_evaluated",
        forced_key="shade_forced",
        forced_total=forced_total,
        expected_total_per_frame=expected,
        selected_mean=selected_mean,
        evaluated_mean=evaluated_mean,
        selected_mean_relative_error=selected_mean_relative_error,
        evaluated_mean_relative_error=evaluated_mean_relative_error,
        aggregate_within_tolerance=aggregate_within_tolerance,
        tolerance=tolerance,
        counter_frames=len(usable),
        valid_counter_frames=valid_frame_count,
        accounting_errors=accounting_errors,
        outlier_frame_count=len(outlier_frames),
        outlier_frames=outlier_frames,
        max_selected_frame_relative_error=(
            max(selected_frame_errors) if selected_frame_errors else None
        ),
        max_evaluated_frame_relative_error=(
            max(evaluated_frame_errors) if evaluated_frame_errors else None
        ),
        frames=frames,
    )


def check_history_reuse(records):
    completed = completed_gpu_records(records)
    if not completed or any("reprojected" not in record for record in completed):
        return make_check(
            "fail",
            "Completed GPU records with reprojected counters are required.",
            completed_frames=[
                int(record["frame"])
                for record in completed
                if "frame" in record
            ],
        )
    reused = math.fsum(float(record["reprojected"]) for record in completed)
    passed = reused > 0.0
    return make_check(
        "pass" if passed else "fail",
        (
            "SSC reported non-zero reprojected samples."
            if passed
            else "Completed SSC GPU records reported zero reprojection reuse."
        ),
        counter="reprojected",
        reused_total=reused,
        completed_frame_count=len(completed),
        evidence_strength="completed-gpu-counter",
    )


def _read_c_string(stream, maximum=4096):
    data = bytearray()
    while len(data) <= maximum:
        value = stream.read(1)
        if not value:
            raise BenchmarkError("unexpected EOF while reading EXR string")
        if value == b"\x00":
            return data.decode("ascii", errors="strict")
        data.extend(value)
    raise BenchmarkError("unreasonably long string in EXR header")


def _parse_exr_channels(data):
    channels = []
    offset = 0
    while offset < len(data):
        end = data.find(b"\x00", offset)
        if end < 0:
            raise BenchmarkError("unterminated EXR channel name")
        if end == offset:
            offset += 1
            break
        try:
            name = data[offset:end].decode("ascii", errors="strict")
        except UnicodeDecodeError as error:
            raise BenchmarkError("non-ASCII EXR channel name") from error
        offset = end + 1
        if offset + 16 > len(data):
            raise BenchmarkError("truncated EXR channel description")
        pixel_type, linear, x_sampling, y_sampling = struct.unpack_from(
            "<iB3xii", data, offset
        )
        offset += 16
        if pixel_type not in (0, 1, 2):
            raise BenchmarkError(
                "unsupported EXR channel pixel type {}".format(pixel_type)
            )
        if x_sampling <= 0 or y_sampling <= 0:
            raise BenchmarkError("invalid EXR channel sampling rate")
        channels.append(
            {
                "name": name,
                "pixel_type": pixel_type,
                "linear": bool(linear),
                "x_sampling": x_sampling,
                "y_sampling": y_sampling,
            }
        )
    if not channels:
        raise BenchmarkError("EXR contains no channels")
    return channels


def _sample_count(minimum, maximum, sampling):
    first = -((-minimum) // sampling)
    last = maximum // sampling
    return max(0, last - first + 1)


def scan_uncompressed_exr(path, include_channel_data=False):
    """Validate and scan a non-tiled, uncompressed OpenEXR scanline image.

    When ``include_channel_data`` is true, channel samples are returned in
    increasing scanline order. This intentionally supports only the simple
    uncompressed output requested by this benchmark.
    """
    path = pathlib.Path(path)
    file_size = path.stat().st_size
    with path.open("rb") as stream:
        if stream.read(4) != EXR_MAGIC:
            raise BenchmarkError("not an OpenEXR file: " + str(path))
        version_field_data = stream.read(4)
        if len(version_field_data) != 4:
            raise BenchmarkError("truncated EXR version field: " + str(path))
        version_field = struct.unpack("<I", version_field_data)[0]
        # Tiled, deep-data and multipart files use layouts not needed here.
        if version_field & (0x00000200 | 0x00000800 | 0x00001000):
            raise BenchmarkError(
                "only ordinary scanline EXR output is supported: " + str(path)
            )

        attributes = {}
        while True:
            name = _read_c_string(stream)
            if not name:
                break
            attribute_type = _read_c_string(stream)
            size_data = stream.read(4)
            if len(size_data) != 4:
                raise BenchmarkError("truncated EXR attribute size")
            size = struct.unpack("<I", size_data)[0]
            if size > 64 * 1024 * 1024:
                raise BenchmarkError("unreasonably large EXR attribute")
            value = stream.read(size)
            if len(value) != size:
                raise BenchmarkError("truncated EXR attribute value")
            attributes[name] = (attribute_type, value)

        for required in ("channels", "compression", "dataWindow"):
            if required not in attributes:
                raise BenchmarkError(
                    "EXR is missing required attribute: " + required
                )

        channels = _parse_exr_channels(attributes["channels"][1])
        compression_value = attributes["compression"][1]
        if len(compression_value) != 1 or compression_value[0] != 0:
            raise BenchmarkError(
                "EXR must use compression=none for stdlib finite scanning"
            )
        data_window = attributes["dataWindow"][1]
        if len(data_window) != 16:
            raise BenchmarkError("invalid EXR dataWindow")
        min_x, min_y, max_x, max_y = struct.unpack("<iiii", data_window)
        width = max_x - min_x + 1
        height = max_y - min_y + 1
        if width <= 0 or height <= 0:
            raise BenchmarkError("invalid EXR dataWindow dimensions")

        offsets_data = stream.read(height * 8)
        if len(offsets_data) != height * 8:
            raise BenchmarkError("truncated EXR scanline offset table")
        offsets = struct.unpack("<{}Q".format(height), offsets_data)

        finite_minimum = None
        finite_maximum = None
        values_checked = 0
        non_finite_values = 0
        seen_scanlines = set()
        bytes_per_type = {0: 4, 1: 2, 2: 4}
        unpack_format = {0: "<I", 1: "<e", 2: "<f"}
        channel_rows = None
        if include_channel_data:
            names = [channel["name"] for channel in channels]
            if len(names) != len(set(names)):
                raise BenchmarkError("EXR contains duplicate channel names")
            channel_rows = {name: {} for name in names}

        for chunk_offset in offsets:
            if chunk_offset + 8 > file_size:
                raise BenchmarkError("EXR scanline offset is outside the file")
            stream.seek(chunk_offset)
            chunk_header = stream.read(8)
            if len(chunk_header) != 8:
                raise BenchmarkError("truncated EXR scanline chunk")
            y, packed_size = struct.unpack("<iI", chunk_header)
            if y < min_y or y > max_y or y in seen_scanlines:
                raise BenchmarkError("invalid or duplicate EXR scanline")
            seen_scanlines.add(y)
            packed = stream.read(packed_size)
            if len(packed) != packed_size:
                raise BenchmarkError("truncated EXR scanline payload")

            cursor = 0
            for channel in channels:
                if y % channel["y_sampling"] != 0:
                    sample_count = 0
                else:
                    sample_count = _sample_count(
                        min_x, max_x, channel["x_sampling"]
                    )
                byte_count = (
                    sample_count * bytes_per_type[channel["pixel_type"]]
                )
                end = cursor + byte_count
                if end > len(packed):
                    raise BenchmarkError("truncated EXR channel scanline")
                segment = packed[cursor:end]
                fmt = unpack_format[channel["pixel_type"]]
                row_values = [
                    value for (value,) in struct.iter_unpack(fmt, segment)
                ]
                for value in row_values:
                    values_checked += 1
                    if not math.isfinite(value):
                        non_finite_values += 1
                        continue
                    finite_minimum = (
                        value
                        if finite_minimum is None
                        else min(finite_minimum, value)
                    )
                    finite_maximum = (
                        value
                        if finite_maximum is None
                        else max(finite_maximum, value)
                    )
                if channel_rows is not None:
                    channel_rows[channel["name"]][y] = row_values
                cursor = end
            if cursor != len(packed):
                raise BenchmarkError("unexpected bytes in EXR scanline payload")

        if len(seen_scanlines) != height:
            raise BenchmarkError("EXR does not contain every scanline")

    channel_data = None
    if channel_rows is not None:
        channel_data = {}
        for channel in channels:
            name = channel["name"]
            values = []
            for y in range(min_y, max_y + 1):
                if y % channel["y_sampling"] == 0:
                    if y not in channel_rows[name]:
                        raise BenchmarkError(
                            "EXR channel {} is missing scanline {}".format(
                                name, y
                            )
                        )
                    values.extend(channel_rows[name][y])
            channel_data[name] = values

    return {
        "width": width,
        "height": height,
        "channels": [channel["name"] for channel in channels],
        "channel_metadata": channels,
        "channel_data": channel_data,
        "values_checked": values_checked,
        "non_finite_values": non_finite_values,
        "minimum": finite_minimum,
        "maximum": finite_maximum,
    }


def read_linear_rgb_exr(path):
    """Return canonical R/G/B arrays from a finite, full-resolution EXR."""
    result = scan_uncompressed_exr(path, include_channel_data=True)
    if result["non_finite_values"] != 0:
        raise BenchmarkError(
            "{} contains {} non-finite value(s)".format(
                path, result["non_finite_values"]
            )
        )
    metadata = {
        channel["name"].upper(): channel
        for channel in result["channel_metadata"]
    }
    data = {
        name.upper(): values
        for name, values in result["channel_data"].items()
    }
    for name in ("R", "G", "B"):
        if name not in data:
            raise BenchmarkError(
                "{} is missing linear-RGB channel {}".format(path, name)
            )
        channel = metadata[name]
        if channel["x_sampling"] != 1 or channel["y_sampling"] != 1:
            raise BenchmarkError(
                "{} channel {} is not full resolution".format(path, name)
            )
        expected = result["width"] * result["height"]
        if len(data[name]) != expected:
            raise BenchmarkError(
                "{} channel {} contains {} samples, expected {}".format(
                    path, name, len(data[name]), expected
                )
            )
    return {
        "width": result["width"],
        "height": result["height"],
        "R": data["R"],
        "G": data["G"],
        "B": data["B"],
    }


def natural_path_key(path):
    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", pathlib.Path(path).name)
    ]


def find_outputs(prefix):
    return sorted(
        prefix.parent.glob(prefix.name + "*.exr"),
        key=natural_path_key,
    )


def validate_output_images(paths, expected_width, expected_height):
    errors = []
    non_finite_values = 0
    values_checked = 0
    minimum = None
    maximum = None
    for path in paths:
        try:
            result = scan_uncompressed_exr(path)
            if (
                result["width"] != expected_width
                or result["height"] != expected_height
            ):
                errors.append(
                    "{} has size {}x{}, expected {}x{}".format(
                        path,
                        result["width"],
                        result["height"],
                        expected_width,
                        expected_height,
                    )
                )
            non_finite_values += result["non_finite_values"]
            values_checked += result["values_checked"]
            if result["minimum"] is not None:
                minimum = (
                    result["minimum"]
                    if minimum is None
                    else min(minimum, result["minimum"])
                )
            if result["maximum"] is not None:
                maximum = (
                    result["maximum"]
                    if maximum is None
                    else max(maximum, result["maximum"])
                )
        except (OSError, BenchmarkError, struct.error) as error:
            errors.append("{}: {}".format(path, error))
    return {
        "files_scanned": len(paths),
        "values_checked": values_checked,
        "non_finite_values": non_finite_values,
        "minimum": minimum,
        "maximum": maximum,
        "errors": errors,
    }


def compare_one_linear_rgb_mse(source, reference):
    source_data = read_linear_rgb_exr(source)
    reference_data = read_linear_rgb_exr(reference)
    source_size = (source_data["width"], source_data["height"])
    reference_size = (reference_data["width"], reference_data["height"])
    if source_size != reference_size:
        raise BenchmarkError(
            "MSE input sizes differ: {} is {}x{}, {} is {}x{}".format(
                source,
                source_size[0],
                source_size[1],
                reference,
                reference_size[0],
                reference_size[1],
            )
        )

    squared_error = math.fsum(
        (float(source_value) - float(reference_value)) ** 2
        for channel in ("R", "G", "B")
        for source_value, reference_value in zip(
            source_data[channel], reference_data[channel]
        )
    )
    sample_count = source_size[0] * source_size[1] * 3
    if sample_count <= 0:
        raise BenchmarkError("MSE inputs contain no RGB samples")
    value = squared_error / float(sample_count)
    if not math.isfinite(value):
        raise BenchmarkError("linear-RGB MSE is non-finite")
    return value


def compare_indexed_linear_rgb_mse(index, source, reference):
    """Process-pool entry point for one independently reproducible frame."""
    return index, compare_one_linear_rgb_mse(source, reference)


def compare_mse_series(
    name,
    sources,
    references,
    jobs,
    frame_offset=0,
    metric_kind="linear_rgb_mse",
):
    pair_count = min(len(sources), len(references))
    if pair_count == 0:
        return {
            "name": name,
            "status": "error",
            "reason": "no corresponding output frames",
            "expected_pairs": max(len(sources), len(references)),
            "completed_pairs": 0,
            "mean_mse": None,
            "frames": [],
            "errors": [],
        }

    frame_results = [None] * pair_count
    errors = []

    executor_type = (
        concurrent.futures.ProcessPoolExecutor
        if jobs > 1
        else concurrent.futures.ThreadPoolExecutor
    )
    with executor_type(max_workers=jobs) as executor:
        futures = {
            executor.submit(
                compare_indexed_linear_rgb_mse,
                index,
                sources[index],
                references[index],
            ): index
            for index in range(pair_count)
        }
        for future in concurrent.futures.as_completed(futures):
            index = futures[future]
            try:
                _, value = future.result()
                frame_results[index] = {
                    "frame": index + frame_offset,
                    "mse": value,
                    "source": sources[index].name,
                    "reference": references[index].name,
                }
            except (BenchmarkError, OSError, ValueError, struct.error) as error:
                errors.append(
                    {"frame": index + frame_offset, "error": str(error)}
                )

    completed = [item for item in frame_results if item is not None]
    if completed and not errors and len(sources) == len(references):
        status = "computed"
    elif completed:
        status = "partial"
    else:
        status = "error"
    return {
        "name": name,
        "metric_kind": metric_kind,
        "color_space": "linear_rgb",
        "status": status,
        "reason": None,
        "expected_pairs": max(len(sources), len(references)),
        "completed_pairs": len(completed),
        "mean_mse": (
            math.fsum(item["mse"] for item in completed) / len(completed)
            if completed
            else None
        ),
        "frames": completed,
        "errors": sorted(errors, key=lambda item: item["frame"]),
    }


def check_mse_not_worse(
    adaptive,
    baseline,
    label,
    success_message,
    failure_message,
):
    errors = []
    for name, comparison in (
        ("adaptive", adaptive),
        ("baseline", baseline),
    ):
        if comparison.get("status") != "computed":
            errors.append(
                "{} comparison status is {}".format(
                    name, comparison.get("status")
                )
            )
        if comparison.get("completed_pairs") != \
           comparison.get("expected_pairs"):
            errors.append(
                "{} comparison is incomplete".format(name)
            )
        if comparison.get("mean_mse") is None:
            errors.append("{} comparison has no mean MSE".format(name))

    adaptive_mean = adaptive.get("mean_mse")
    baseline_mean = baseline.get("mean_mse")
    passed = (
        not errors and
        adaptive_mean is not None and
        baseline_mean is not None and
        adaptive_mean <= baseline_mean
    )
    return make_check(
        "pass" if passed else "fail",
        success_message if passed else failure_message,
        metric=label,
        adaptive_mean_mse=adaptive_mean,
        baseline_mean_mse=baseline_mean,
        errors=errors,
    )


def check_comparison_completeness(comparisons):
    incomplete = {}
    for name, comparison in comparisons.items():
        if (
            comparison.get("status") != "computed" or
            comparison.get("completed_pairs") !=
                comparison.get("expected_pairs")
        ):
            incomplete[name] = {
                "status": comparison.get("status"),
                "expected_pairs": comparison.get("expected_pairs"),
                "completed_pairs": comparison.get("completed_pairs"),
                "errors": comparison.get("errors", []),
            }
    passed = not incomplete
    return make_check(
        "pass" if passed else "fail",
        (
            "Every linear-RGB MSE series was computed completely."
            if passed
            else "One or more linear-RGB MSE series are incomplete."
        ),
        incomplete=incomplete,
    )


def display_command(command):
    return subprocess.list2cmdline([str(item) for item in command])


def resolve_executable(value):
    candidate = pathlib.Path(value).expanduser()
    if candidate.is_file():
        return candidate.resolve()
    found = shutil.which(str(value))
    if found:
        return pathlib.Path(found).resolve()
    raise BenchmarkError("Tauray executable was not found: " + str(value))


def check_managed_output_paths(output_dir, run_names):
    collisions = []
    for name in run_names:
        path = output_dir / name
        if path.exists():
            collisions.append(path)
    for name in ("summary.json", "summary.csv", "checks.csv", "mse.csv"):
        path = output_dir / name
        if path.exists():
            collisions.append(path)
    if collisions:
        raise BenchmarkError(
            "output paths already exist; choose a fresh --output-dir: " +
            ", ".join(str(path) for path in collisions)
        )


def run_tauray(command, cwd, log_path, timeout):
    started = time.monotonic()
    try:
        result = subprocess.run(
            [str(item) for item in command],
            cwd=str(cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=None if timeout == 0 else timeout,
            check=False,
        )
        output = result.stdout
    except subprocess.TimeoutExpired as error:
        output = error.stdout or ""
        if isinstance(output, bytes):
            output = output.decode("utf-8", errors="replace")
        log_path.write_text(output, encoding="utf-8")
        raise BenchmarkError(
            "Tauray timed out after {} seconds\ncommand: {}\nlog: {}".format(
                timeout, display_command(command), log_path
            )
        ) from error
    except OSError as error:
        raise BenchmarkError(
            "failed to launch Tauray: {}\ncommand: {}".format(
                error, display_command(command)
            )
        ) from error

    elapsed = time.monotonic() - started
    log_path.write_text(output, encoding="utf-8")
    if result.returncode != 0:
        tail = "\n".join(output.splitlines()[-40:])
        raise BenchmarkError(
            "Tauray returned {}\ncommand: {}\nlog: {}\nlast output:\n{}"
            .format(
                result.returncode,
                display_command(command),
                log_path,
                tail,
            )
        )
    return output, elapsed, result.returncode


def build_command(
    args,
    executable,
    scene,
    run_dir,
    mode_args,
    samples_per_pixel=1,
):
    prefix = (run_dir / "frame").resolve()
    command = [str(executable)]
    command.extend(args.extra_arg)
    command.extend(
        [
            "--headless=" + str(prefix),
            "--width=" + str(args.width),
            "--height=" + str(args.height),
            "--frames=" + str(args.frames),
            "--warmup-frames=" + str(args.warmup),
            "--devices=" + str(args.device),
            "--filetype=exr",
            "--format=rgb32",
            "--compression=none",
            "--tonemap=linear",
            "--samples-per-pixel=" + str(samples_per_pixel),
            "--max-ray-depth=" + str(args.max_ray_depth),
            "--rng-seed=" + str(args.rng_seed),
            "--accumulation=off",
            "--denoiser=none",
            "--progress=off",
            "--silent=off",
            "--validation=off",
            "--timing=on",
            "--replay",
        ]
    )
    command.extend(mode_args)
    command.append(str(scene))
    return command, prefix


def collect_run(
    args,
    executable,
    scene,
    output_dir,
    specification,
    ordinal,
    run_count,
):
    run_name = specification["name"]
    run_dir = output_dir / run_name
    run_dir.mkdir(parents=True)
    command, prefix = build_command(
        args,
        executable,
        scene,
        run_dir,
        specification["arguments"],
        specification.get("samples_per_pixel", 1),
    )
    print(
        "[{}/{}] Running {}...".format(ordinal, run_count, run_name),
        flush=True,
    )
    output, elapsed, return_code = run_tauray(
        command,
        args.working_directory,
        run_dir / "tauray.log",
        args.timeout,
    )
    outputs = find_outputs(prefix)
    image_validation = validate_output_images(
        outputs, args.width, args.height
    )
    all_stats = merge_stats_by_frame(parse_ssc_stats(output))
    measured_stats = select_last_stats_frames(all_stats, args.frames)
    all_timings = parse_gpu_timings(output)
    measured_timings = select_last_timing_frames(
        all_timings, args.frames
    )
    print(
        "    {:.2f}s, {} frame(s), {} SSC_STATS record(s), "
        "{} GPU timing event(s)".format(
            elapsed,
            len(outputs),
            len(measured_stats),
            len(measured_timings),
        ),
        flush=True,
    )
    return {
        "name": run_name,
        "renderer": specification["renderer"],
        "trace_mode": specification.get("trace_mode"),
        "shade_mode": specification.get("shade_mode"),
        "samples_per_pixel": specification.get("samples_per_pixel", 1),
        "command": [str(item) for item in command],
        "command_display": display_command(command),
        "return_code": return_code,
        "elapsed_seconds": elapsed,
        "log": str((run_dir / "tauray.log").relative_to(output_dir)),
        "outputs": [str(path.relative_to(output_dir)) for path in outputs],
        "_output_paths": outputs,
        "output_count": len(outputs),
        "image_validation": image_validation,
        "nonfinite_log_lines": len(NONFINITE_LOG_RE.findall(output)),
        "stats": {
            "total_record_count": len(all_stats),
            "measured_record_count": len(measured_stats),
            "warmup_records_discarded": max(
                0, len(all_stats) - len(measured_stats)
            ),
            "available_keys": sorted(
                {
                    key
                    for record in measured_stats
                    for key in record
                    if key != "frame"
                }
            ),
            "aggregates": aggregate_stats(measured_stats),
            "records": measured_stats,
        },
        "_stats_records": measured_stats,
        "gpu_timing_ms": {
            "event_count": len(measured_timings),
            "aggregates": aggregate_gpu_timings(measured_timings),
            "records": measured_timings,
        },
    }


def output_completeness_check(runs, expected_frames):
    counts = {name: run["output_count"] for name, run in runs.items()}
    passed = all(count == expected_frames for count in counts.values())
    return make_check(
        "pass" if passed else "fail",
        (
            "Every run produced the requested number of frames."
            if passed
            else "One or more runs did not produce the requested frame count."
        ),
        expected_frames=expected_frames,
        actual_frames=counts,
    )


def nonfinite_check(runs):
    details = {}
    failed = False
    for name, run in runs.items():
        validation = run["image_validation"]
        cache_non_finite = math.fsum(
            float(record["nonfinite_radiance"])
            for record in run["_stats_records"]
            if "nonfinite_radiance" in record
        )
        details[name] = {
            "files_scanned": validation["files_scanned"],
            "values_checked": validation["values_checked"],
            "non_finite_values": validation["non_finite_values"],
            "scan_errors": validation["errors"],
            "nonfinite_log_lines": run["nonfinite_log_lines"],
            "ssc_nonfinite_radiance": cache_non_finite,
        }
        if (
            validation["non_finite_values"] != 0
            or validation["errors"]
            or run["nonfinite_log_lines"] != 0
            or cache_non_finite != 0.0
        ):
            failed = True
    return make_check(
        "fail" if failed else "pass",
        (
            "Non-finite output or EXR scan errors were found."
            if failed
            else "All captured floating-point output values were finite."
        ),
        runs=details,
    )


def remove_private_fields(value):
    if isinstance(value, dict):
        return {
            key: remove_private_fields(item)
            for key, item in value.items()
            if not key.startswith("_")
        }
    if isinstance(value, list):
        return [remove_private_fields(item) for item in value]
    return value


def csv_slug(value):
    return re.sub(r"[^A-Za-z0-9]+", "_", value).strip("_").lower()


def write_run_summary_csv(path, runs, comparisons):
    rows = []
    for name, run in runs.items():
        row = {
            "run": name,
            "renderer": run["renderer"],
            "trace_mode": run["trace_mode"],
            "shade_mode": run["shade_mode"],
            "samples_per_pixel": run["samples_per_pixel"],
            "elapsed_seconds": run["elapsed_seconds"],
            "output_frames": run["output_count"],
            "ssc_stats_records": run["stats"]["measured_record_count"],
            "gpu_timing_events": run["gpu_timing_ms"]["event_count"],
            "non_finite_values": run["image_validation"][
                "non_finite_values"
            ],
            "image_scan_errors": len(run["image_validation"]["errors"]),
        }
        for key, values in run["stats"]["aggregates"].items():
            row["stats.{}.sum".format(key)] = values["sum"]
            row["stats.{}.mean".format(key)] = values["mean"]
        for timer_name, values in run["gpu_timing_ms"][
            "aggregates"
        ].items():
            slug = csv_slug(timer_name)
            row["gpu_ms.{}.sum".format(slug)] = values["sum"]
            row["gpu_ms.{}.mean".format(slug)] = values["mean"]

        run_comparisons = {
            "ssc_adaptive": (
                "adaptive_vs_reference",
                "adaptive_temporal_identity",
            ),
            "ssc_multi": ("multi_vs_reference",),
            "path_tracer_1spp": (
                "baseline_vs_reference",
                "baseline_temporal_identity",
            ),
        }.get(name, ())
        for comparison_name in run_comparisons:
            comparison = comparisons[comparison_name]
            row["{}.status".format(comparison_name)] = comparison["status"]
            row["{}.mean_mse".format(comparison_name)] = \
                comparison["mean_mse"]
        rows.append(row)

    fieldnames = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_checks_csv(path, checks):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["check", "status", "message"]
        )
        writer.writeheader()
        for name, result in checks.items():
            writer.writerow(
                {
                    "check": name,
                    "status": result["status"],
                    "message": result["message"],
                }
            )


def write_mse_csv(path, comparisons):
    lookup = {}
    frame_indices = set()
    for name, comparison in comparisons.items():
        lookup[name] = {
            item["frame"]: item["mse"]
            for item in comparison.get("frames", [])
        }
        frame_indices.update(lookup[name])
    with path.open("w", newline="", encoding="utf-8") as stream:
        fieldnames = ["frame"] + list(comparisons)
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for frame in sorted(frame_indices):
            row = {"frame": frame}
            for name in comparisons:
                row[name] = lookup[name].get(frame)
            writer.writerow(row)


def validate_arguments(args):
    if args.tauray is None:
        raise BenchmarkError("--tauray is required")
    if args.scene is None:
        raise BenchmarkError("--scene is required")
    if args.output_dir is None:
        raise BenchmarkError("--output-dir is required")
    if args.width <= 0 or args.height <= 0:
        raise BenchmarkError("--width and --height must be positive")
    if args.frames < 3:
        raise BenchmarkError(
            "--frames must be at least 3 for temporal MSE and delayed "
            "GPU counter readback"
        )
    if args.warmup < 0:
        raise BenchmarkError("--warmup must not be negative")
    if args.timeout < 0:
        raise BenchmarkError("--timeout must not be negative")
    if args.max_ray_depth < 1:
        raise BenchmarkError("--max-ray-depth must be at least 1 for SSC")
    if not 0.0 <= args.shading_rate <= 1.0:
        raise BenchmarkError("--shading-rate must be in [0, 1]")
    if args.mse_jobs <= 0:
        raise BenchmarkError("--mse-jobs must be positive")
    if args.reference_spp <= 1:
        raise BenchmarkError("--reference-spp must be greater than 1")


def benchmark(args):
    validate_arguments(args)
    executable = resolve_executable(args.tauray)
    scene = args.scene.expanduser().resolve()
    if not scene.is_file():
        raise BenchmarkError("scene file was not found: " + str(scene))
    working_directory = args.working_directory.expanduser().resolve()
    if not working_directory.is_dir():
        raise BenchmarkError(
            "working directory was not found: " + str(working_directory)
        )
    args.working_directory = working_directory

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    specifications = [
        {
            "name": "ssc_adaptive",
            "renderer": "ssc",
            "trace_mode": "adaptive",
            "shade_mode": "adaptive",
            "arguments": [
                "--renderer=ssc",
                "--ssc.trace-mode=adaptive",
                "--ssc.shade-mode=adaptive",
                "--ssc.shading-rate=" + str(args.shading_rate),
                "--ssc.reprojection-mode=two-pass",
                "--ssc.stereo-mode=off",
                "--ssc.debug-stats=on",
            ],
        },
        {
            "name": "ssc_multi",
            "renderer": "ssc",
            "trace_mode": "multi",
            # Keep shading identical so the primary-ray comparison changes
            # only trace mode.
            "shade_mode": "adaptive",
            "arguments": [
                "--renderer=ssc",
                "--ssc.trace-mode=multi",
                "--ssc.shade-mode=adaptive",
                "--ssc.shading-rate=" + str(args.shading_rate),
                "--ssc.reprojection-mode=two-pass",
                "--ssc.stereo-mode=off",
                "--ssc.debug-stats=on",
            ],
        },
        {
            "name": "path_tracer_1spp",
            "renderer": "path-tracer",
            "trace_mode": None,
            "shade_mode": None,
            "arguments": ["--renderer=path-tracer"],
        },
        {
            "name": "path_tracer_reference",
            "renderer": "path-tracer",
            "trace_mode": None,
            "shade_mode": None,
            "samples_per_pixel": args.reference_spp,
            "arguments": ["--renderer=path-tracer"],
        },
    ]
    check_managed_output_paths(
        output_dir, [specification["name"] for specification in specifications]
    )

    runs = {}
    for ordinal, specification in enumerate(specifications, start=1):
        runs[specification["name"]] = collect_run(
            args,
            executable,
            scene,
            output_dir,
            specification,
            ordinal,
            len(specifications),
        )

    print(
        "Computing stdlib linear-RGB MSE ({} worker(s))..."
        .format(args.mse_jobs),
        flush=True,
    )
    adaptive_paths = runs["ssc_adaptive"]["_output_paths"]
    multi_paths = runs["ssc_multi"]["_output_paths"]
    baseline_paths = runs["path_tracer_1spp"]["_output_paths"]
    reference_paths = runs["path_tracer_reference"]["_output_paths"]
    comparisons = {
        "adaptive_vs_reference": compare_mse_series(
            "adaptive_vs_reference",
            adaptive_paths,
            reference_paths,
            args.mse_jobs,
        ),
        "multi_vs_reference": compare_mse_series(
            "multi_vs_reference",
            multi_paths,
            reference_paths,
            args.mse_jobs,
        ),
        "baseline_vs_reference": compare_mse_series(
            "baseline_vs_reference",
            baseline_paths,
            reference_paths,
            args.mse_jobs,
        ),
        # The benchmark uses one fixed camera. Identity pixel correspondence
        # is therefore the exact reprojection used for this temporal metric.
        "adaptive_temporal_identity": compare_mse_series(
            "adaptive_temporal_identity",
            adaptive_paths[1:],
            adaptive_paths[:-1],
            args.mse_jobs,
            frame_offset=1,
            metric_kind="identity_reprojected_temporal_mse",
        ),
        "baseline_temporal_identity": compare_mse_series(
            "baseline_temporal_identity",
            baseline_paths[1:],
            baseline_paths[:-1],
            args.mse_jobs,
            frame_offset=1,
            metric_kind="identity_reprojected_temporal_mse",
        ),
    }

    checks = {
        "output_completeness": output_completeness_check(
            runs, args.frames
        ),
        "finite_output": nonfinite_check(runs),
        "gpu_counter_contract": check_gpu_counter_contract(
            runs["ssc_adaptive"]["_stats_records"],
            runs["ssc_multi"]["_stats_records"],
            expected_completed_frames=args.frames - 2,
        ),
        "history_reuse": check_history_reuse(
            runs["ssc_adaptive"]["_stats_records"]
        ),
        "adaptive_primary_less_than_multi": check_primary_reduction(
            runs["ssc_adaptive"]["_stats_records"],
            runs["ssc_multi"]["_stats_records"],
        ),
        "adaptive_shading_budget": check_shading_budget(
            runs["ssc_adaptive"]["_stats_records"],
            args.width,
            args.height,
            args.shading_rate,
        ),
        "mse_series_completeness": check_comparison_completeness(
            comparisons
        ),
        "adaptive_mse_not_worse_than_1spp": check_mse_not_worse(
            comparisons["adaptive_vs_reference"],
            comparisons["baseline_vs_reference"],
            "mean_linear_rgb_mse_vs_common_reference",
            (
                "Warm SSC linear-RGB MSE is no worse than the no-history "
                "1 spp baseline."
            ),
            (
                "Warm SSC linear-RGB MSE is worse than the no-history "
                "1 spp baseline or could not be computed."
            ),
        ),
        "adaptive_temporal_not_worse_than_1spp": check_mse_not_worse(
            comparisons["adaptive_temporal_identity"],
            comparisons["baseline_temporal_identity"],
            "mean_identity_reprojected_temporal_mse",
            (
                "Warm SSC fixed-camera temporal MSE is no worse than the "
                "no-history 1 spp baseline."
            ),
            (
                "Warm SSC fixed-camera temporal MSE is worse than the "
                "no-history 1 spp baseline or could not be computed."
            ),
        ),
    }
    failed_checks = sorted(
        name
        for name, result in checks.items()
        if result["status"] == "fail"
    )
    skipped_checks = sorted(
        name
        for name, result in checks.items()
        if result["status"] == "skipped"
    )

    summary = {
        "schema_version": 3,
        "generated_utc": (
            datetime.datetime.now(datetime.timezone.utc)
            .replace(microsecond=0)
            .isoformat()
        ),
        "configuration": {
            "tauray": str(executable),
            "scene": str(scene),
            "working_directory": str(working_directory),
            "output_directory": str(output_dir),
            "width": args.width,
            "height": args.height,
            "frames": args.frames,
            "warmup_frames": args.warmup,
            "device": args.device,
            "baseline_samples_per_pixel": 1,
            "reference_samples_per_pixel": args.reference_spp,
            "max_ray_depth": args.max_ray_depth,
            "rng_seed": args.rng_seed,
            "tonemap": "linear",
            "accumulation": "off",
            "temporal_reprojection": "fixed-camera identity",
            "primary_comparison_scene_assumption": "edge-rich fixed scene",
            "shading_rate": args.shading_rate,
            "assertions_enabled": not args.no_assert,
            "extra_arguments": args.extra_arg,
        },
        "metric_definitions": {
            "linear_rgb_mse": (
                "Arithmetic mean of squared error over untonemapped linear "
                "R, G, and B samples, relative to the common high-sample "
                "path-tracer reference."
            ),
            "identity_reprojected_temporal_mse": (
                "Arithmetic mean of squared linear-RGB differences between "
                "adjacent warm frames at identical pixel coordinates. This "
                "is valid only for this benchmark's fixed camera, where the "
                "reprojection is identity."
            ),
            "adaptive_shading_budget": (
                "Across completed frames, mean total selected and evaluated "
                "work must be within ±2% of positive round-half-up of "
                "shading-rate times pixel count. Per-frame deviations remain "
                "diagnostics because crossing-bin selection is probabilistic. "
                "Baseline, c_s=0, and ordinary importance work all consume "
                "the same total adaptive budget."
            ),
        },
        "runs": remove_private_fields(runs),
        "comparisons": comparisons,
        "checks": checks,
        "failed_checks": failed_checks,
        "skipped_checks": skipped_checks,
        "passed": not failed_checks,
    }

    summary_json = output_dir / "summary.json"
    with summary_json.open("w", encoding="utf-8") as stream:
        json.dump(
            summary,
            stream,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        stream.write("\n")
    write_run_summary_csv(output_dir / "summary.csv", runs, comparisons)
    write_checks_csv(output_dir / "checks.csv", checks)
    write_mse_csv(output_dir / "mse.csv", comparisons)

    for name, result in checks.items():
        print(
            "  {:7s} {}: {}".format(
                result["status"].upper(), name, result["message"]
            )
        )
    print("Summary: " + str(summary_json))
    if failed_checks and not args.no_assert:
        print(
            "SSC benchmark assertions failed: " +
            ", ".join(failed_checks),
            file=sys.stderr,
        )
        return 1
    if failed_checks:
        print(
            "Assertions disabled; recorded failures: " +
            ", ".join(failed_checks)
        )
    if skipped_checks:
        print(
            "Skipped checks (missing optional observability): " +
            ", ".join(skipped_checks)
        )
    return 0


def _make_test_exr_channels(path, channel_values):
    """Write a one-scanline float EXR needed by the stdlib self-tests."""
    if not channel_values:
        raise ValueError("at least one test EXR channel is required")
    widths = {len(values) for values in channel_values.values()}
    if len(widths) != 1:
        raise ValueError("test EXR channels must have equal widths")
    width = widths.pop()
    channel = b"".join(
        name.encode("ascii") + b"\x00" +
        struct.pack("<iB3xii", 2, 0, 1, 1)
        for name in channel_values
    ) + b"\x00"

    def attribute(name, kind, value):
        return (
            name.encode("ascii") + b"\x00" +
            kind.encode("ascii") + b"\x00" +
            struct.pack("<I", len(value)) +
            value
        )

    header = (
        EXR_MAGIC +
        struct.pack("<I", 2) +
        attribute("channels", "chlist", channel) +
        attribute("compression", "compression", b"\x00") +
        attribute(
            "dataWindow",
            "box2i",
            struct.pack("<iiii", 0, 0, width - 1, 0),
        ) +
        b"\x00"
    )
    payload = b"".join(
        struct.pack("<{}f".format(width), *values)
        for values in channel_values.values()
    )
    chunk = struct.pack("<iI", 0, len(payload)) + payload
    offset = len(header) + 8
    path.write_bytes(header + struct.pack("<Q", offset) + chunk)


def _make_test_exr(path, values):
    _make_test_exr_channels(path, {"R": values})


def _make_completed_stats(frame, primary_rays, shade_evaluated=70):
    primary_validation = primary_rays // 2
    primary_new = primary_rays - primary_validation
    return {
        "frame": frame,
        "view": 0,
        "history_valid": 1,
        "gpu_ready": 1,
        "reprojection_attempts": 10,
        "reprojected": 5,
        "reprojection_dropped": 5,
        "evicted": 1,
        "primary_rays": primary_rays,
        "primary_new_rays": primary_new,
        "primary_validation_rays": primary_validation,
        "validation_passed": primary_validation,
        "validation_failed": 0,
        "fallback_primary_rays": 0,
        "shade_selected": shade_evaluated,
        "shade_forced": 0,
        "shade_evaluated": shade_evaluated,
        "secondary_rays": 12,
        "shadow_rays": 8,
        "occupied_samples": 100,
        "visible_samples": 80,
        "empty_resolve_pixels": 0,
        "nonfinite_radiance": 0,
        "worklist_overflow": 0,
        "invalid_masks": 0,
        "invalid_first_hits": 0,
        "resolve_reference_mismatch": 0,
        "resolve_nearest_unshaded_hits": 1,
    }


class ParserSelfTests(unittest.TestCase):
    def test_stats_parser_and_frame_merge(self):
        log = (
            "noise\n"
            "SSC_STATS frame=1 history-valid=0 primary_rays=10\n"
            "SSC_STATS frame=1 shading=7 forced=0\n"
            "SSC_STATS frame=2 history_valid=1 primary_rays=40\n"
        )
        records = merge_stats_by_frame(parse_ssc_stats(log))
        self.assertEqual(len(records), 2)
        self.assertEqual(records[0]["primary_rays"], 10)
        self.assertEqual(records[0]["shading"], 7)
        self.assertEqual(records[1]["primary_rays"], 40)
        self.assertEqual(records[1]["history_valid"], 1)

    def test_gpu_timing_parser_excludes_host(self):
        log = (
            "FRAME 7:\n"
            "\tDEVICE 0: 3.0 ms\n"
            "\t\t[ssc primary analysis] 1.25 ms\n"
            "\t\t[ssc shading] 0.75 ms\n"
            "\tHOST: 5.0 ms\n"
            "\t\t[scene update] 4.0 ms\n"
        )
        records = parse_gpu_timings(log)
        self.assertEqual(len(records), 2)
        self.assertEqual(records[0]["frame"], 7)
        self.assertEqual(records[0]["pass"], "ssc primary analysis")
        self.assertAlmostEqual(records[1]["milliseconds"], 0.75)

    def test_acceptance_counter_checks(self):
        adaptive = [_make_completed_stats(17, 10)]
        multi = [_make_completed_stats(17, 20)]
        self.assertEqual(
            check_gpu_counter_contract(
                adaptive, multi, expected_completed_frames=1
            )["status"],
            "pass",
        )
        self.assertEqual(
            check_primary_reduction(adaptive, multi)["status"], "pass"
        )
        self.assertEqual(
            check_shading_budget(adaptive, 10, 10, 0.70)["status"],
            "pass",
        )
        self.assertEqual(check_history_reuse(adaptive)["status"], "pass")

    def test_counter_contract_rejects_misaligned_frames(self):
        adaptive = [_make_completed_stats(17, 10)]
        multi = [_make_completed_stats(18, 20)]
        self.assertEqual(
            check_gpu_counter_contract(adaptive, multi)["status"], "fail"
        )
        self.assertEqual(
            check_primary_reduction(adaptive, multi)["status"], "fail"
        )

    def test_counter_contract_requires_expected_completed_frame_count(self):
        adaptive = [_make_completed_stats(17, 10)]
        multi = [_make_completed_stats(17, 20)]
        result = check_gpu_counter_contract(
            adaptive, multi, expected_completed_frames=2
        )
        self.assertEqual(result["status"], "fail")
        self.assertEqual(result["expected_completed_frame_count"], 2)
        self.assertEqual(
            result["runs"]["ssc_adaptive"]["completed_frame_count"], 1
        )
        self.assertTrue(
            any(
                "expected 2 completed" in error
                for error in result["runs"]["ssc_adaptive"][
                    "invariant_errors"
                ]
            )
        )

    def test_counter_contract_requires_zero_invalid_cache_counters(self):
        missing = _make_completed_stats(17, 10)
        missing.pop("invalid_masks")
        valid = _make_completed_stats(17, 20)
        self.assertEqual(
            check_gpu_counter_contract([missing], [valid])["status"], "fail"
        )

        invalid = _make_completed_stats(17, 10)
        invalid["invalid_first_hits"] = 1
        self.assertEqual(
            check_gpu_counter_contract([invalid], [valid])["status"], "fail"
        )

    def test_shading_budget_rounding_and_total_semantics(self):
        # 9 * 0.5 rounds half-up to five total invocations.
        record = _make_completed_stats(17, 10, shade_evaluated=5)
        self.assertEqual(record["shade_forced"], 0)
        result = check_shading_budget([record], 3, 3, 0.5)
        self.assertEqual(result["status"], "pass")
        self.assertEqual(result["expected_total_per_frame"], 5.0)

        old_behavior = _make_completed_stats(18, 10, shade_evaluated=170)
        old_behavior["shade_forced"] = 100
        self.assertEqual(
            check_shading_budget(
                [old_behavior], 10, 10, 0.70
            )["status"],
            "fail",
        )

    def test_shading_budget_two_percent_boundary(self):
        at_limit = _make_completed_stats(17, 10, shade_evaluated=102)
        above_limit = _make_completed_stats(18, 10, shade_evaluated=103)
        self.assertEqual(
            check_shading_budget([at_limit], 10, 10, 1.0)["status"],
            "pass",
        )
        self.assertEqual(
            check_shading_budget([above_limit], 10, 10, 1.0)["status"],
            "fail",
        )

    def test_shading_budget_checks_selected_and_evaluated(self):
        record = _make_completed_stats(17, 10, shade_evaluated=70)
        record["shade_selected"] = 80
        # Selected work and evaluated work must describe the same total budget.
        self.assertEqual(
            check_shading_budget([record], 10, 10, 0.70)["status"],
            "fail",
        )

    def test_shading_budget_uses_mean_and_reports_frame_outliers(self):
        high = _make_completed_stats(17, 10, shade_evaluated=77)
        low = _make_completed_stats(18, 10, shade_evaluated=63)
        # The aggregate is exactly the requested 140. Both individual frames
        # are diagnostics outside the ±2% band,
        # while the probabilistic-selection acceptance mean must pass.
        result = check_shading_budget([high, low], 10, 10, 0.70)
        self.assertEqual(result["status"], "pass")
        self.assertEqual(result["outlier_frame_count"], 2)
        self.assertAlmostEqual(
            result["max_evaluated_frame_relative_error"], 0.1
        )

    def test_shading_budget_rejects_invalid_accounting(self):
        record = _make_completed_stats(17, 10, shade_evaluated=70)
        record["shade_forced"] = 1
        result = check_shading_budget([record], 10, 10, 0.70)
        self.assertEqual(result["status"], "fail")
        self.assertEqual(len(result["accounting_errors"]), 1)

    def test_stats_parser_rejects_interleaved_log_lines(self):
        with self.assertRaises(BenchmarkError):
            parse_ssc_stats(
                "SSC_STATS frame=1 gpu_ready=1 invalid_first_hits=012.201 ms"
            )
        with self.assertRaises(BenchmarkError):
            parse_ssc_stats(
                "SSC_STATS frame=1 gpu_ready=1 SSC_STATS frame=2 gpu_ready=1"
            )

    def test_uncompressed_exr_finite_scan(self):
        with tempfile.TemporaryDirectory(prefix="ssc-benchmark-test-") as tmp:
            finite_path = pathlib.Path(tmp) / "finite.exr"
            bad_path = pathlib.Path(tmp) / "bad.exr"
            _make_test_exr(finite_path, [0.0, 1.0, -2.0])
            _make_test_exr(bad_path, [0.0, float("inf")])
            finite = scan_uncompressed_exr(finite_path)
            bad = scan_uncompressed_exr(bad_path)
            self.assertEqual(finite["values_checked"], 3)
            self.assertEqual(finite["non_finite_values"], 0)
            self.assertEqual(bad["non_finite_values"], 1)

    def test_stdlib_linear_rgb_mse(self):
        with tempfile.TemporaryDirectory(prefix="ssc-benchmark-test-") as tmp:
            source = pathlib.Path(tmp) / "source.exr"
            reference = pathlib.Path(tmp) / "reference.exr"
            _make_test_exr_channels(
                source,
                {
                    "B": [0.0, 0.0],
                    "G": [0.0, 0.0],
                    "R": [1.0, 0.0],
                },
            )
            _make_test_exr_channels(
                reference,
                {
                    "B": [0.0, 0.0],
                    "G": [0.0, 0.0],
                    "R": [0.0, 0.0],
                },
            )
            decoded = read_linear_rgb_exr(source)
            self.assertEqual(decoded["R"], [1.0, 0.0])
            self.assertAlmostEqual(
                compare_one_linear_rgb_mse(source, reference),
                1.0 / 6.0,
            )
            series = compare_mse_series(
                "test_series",
                [source],
                [reference],
                jobs=1,
                frame_offset=4,
            )
            self.assertEqual(series["status"], "computed")
            self.assertEqual(series["frames"][0]["frame"], 4)
            self.assertAlmostEqual(series["mean_mse"], 1.0 / 6.0)

    def test_quality_gate_uses_common_reference_mse(self):
        adaptive = {
            "status": "computed",
            "completed_pairs": 2,
            "expected_pairs": 2,
            "mean_mse": 0.25,
        }
        baseline = {
            "status": "computed",
            "completed_pairs": 2,
            "expected_pairs": 2,
            "mean_mse": 0.5,
        }
        self.assertEqual(
            check_mse_not_worse(
                adaptive, baseline, "test", "pass", "fail"
            )["status"],
            "pass",
        )

    def test_reference_command_is_fixed_linear_and_non_accumulating(self):
        args = make_parser().parse_args(
            [
                "--tauray=tauray",
                "--scene=scene.glb",
                "--output-dir=out",
            ]
        )
        command, _ = build_command(
            args,
            pathlib.Path("tauray"),
            pathlib.Path("scene.glb"),
            pathlib.Path("reference"),
            ["--renderer=path-tracer"],
            args.reference_spp,
        )
        self.assertIn("--samples-per-pixel=64", command)
        self.assertIn("--rng-seed=0", command)
        self.assertIn("--tonemap=linear", command)
        self.assertIn("--accumulation=off", command)


def run_self_tests():
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(ParserSelfTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


def make_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Run fixed-camera SSC adaptive/primary-multi, a no-history "
            "1 spp path-tracer baseline, and a shared high-sample reference; "
            "write strict JSON/CSV acceptance metrics."
        )
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run built-in parser, EXR, MSE, and acceptance tests and exit.",
    )
    parser.add_argument(
        "--tauray",
        "--executable",
        dest="tauray",
        help="Path to the Tauray executable (or a command on PATH).",
    )
    parser.add_argument(
        "--scene",
        type=pathlib.Path,
        help=(
            "Fixed-camera benchmark scene. Use an edge-rich scene for the "
            "adaptive-primary acceptance comparison."
        ),
    )
    parser.add_argument("--output-dir", type=pathlib.Path)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--height", type=int, default=64)
    parser.add_argument(
        "--frames",
        type=int,
        default=500,
        help="Number of measured/output frames per configuration.",
    )
    parser.add_argument(
        "--warmup",
        "--warmup-frames",
        dest="warmup",
        type=int,
        default=16,
        help="Unrecorded static warmup frames before each run.",
    )
    parser.add_argument(
        "--device",
        type=int,
        default=0,
        help="Single Vulkan device index passed through --devices.",
    )
    parser.add_argument("--max-ray-depth", type=int, default=2)
    parser.add_argument(
        "--rng-seed",
        type=int,
        default=0,
        help="Fixed RNG seed shared by all four runs.",
    )
    parser.add_argument(
        "--reference-spp",
        type=int,
        default=64,
        help=(
            "Samples per pixel for the common non-accumulating path-tracer "
            "ground truth (default: 64)."
        ),
    )
    parser.add_argument(
        "--shading-rate",
        type=float,
        default=0.70,
        help=(
            "Mean total adaptive shading budget across completed frames "
            "(±2% acceptance), including baseline and c_s=0 work. Per-frame "
            "probabilistic deviations are reported as diagnostics."
        ),
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=3600.0,
        help="Per-Tauray-run timeout in seconds; 0 disables it.",
    )
    parser.add_argument(
        "--working-directory",
        type=pathlib.Path,
        default=pathlib.Path.cwd(),
        help="Tauray working directory (defaults to the current directory).",
    )
    parser.add_argument(
        "--extra-arg",
        action="append",
        default=[],
        help=(
            "Additional common Tauray option; repeat as needed. For values "
            "beginning with '--', use --extra-arg=--option=value. Core "
            "benchmark options are appended later and cannot be overridden."
        ),
    )
    parser.add_argument(
        "--mse-jobs",
        type=int,
        default=4,
        help="Concurrent standard-library EXR/MSE comparisons.",
    )
    parser.add_argument(
        "--no-assert",
        action="store_true",
        help=(
            "Collect and report failed acceptance checks without returning "
            "a failing exit status."
        ),
    )
    return parser


def main(argv=None):
    args = make_parser().parse_args(argv)
    if args.self_test:
        return run_self_tests()
    try:
        return benchmark(args)
    except (BenchmarkError, OSError, ValueError, struct.error) as error:
        print("SSC benchmark failed: " + str(error), file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("SSC benchmark interrupted.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
