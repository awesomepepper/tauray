"""Small, dependency-free headless smoke test for Stable Sample Caching.

The test deliberately does not compare pixels against a golden image.  Its
purpose is to exercise several consecutive frames (including Tauray's
per-frame reset_accumulation call), verify that every requested EXR was
written, and consume SSC debug counters when the build provides them.
"""

import argparse
import json
import pathlib
import re
import struct
import subprocess
import sys
import tempfile

from ssc_benchmark import BenchmarkError, parse_ssc_stats, scan_uncompressed_exr


EXR_MAGIC = b"\x76\x2f\x31\x01"
STATS_MARKER = "SSC_STATS"
STEREO_STATS_MARKER = "SSC_STEREO_STATS"
KEY_VALUE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_-]*)=(-?\d+(?:\.\d+)?)")
INTEGER_PAYLOAD = re.compile(
    r"(?:[A-Za-z_][A-Za-z0-9_-]*=-?\d+)"
    r"(?:\s+[A-Za-z_][A-Za-z0-9_-]*=-?\d+)*"
)
VALIDATION_ERROR = re.compile(
    r"(?:Validation Error|VUID-[A-Za-z0-9_-]+)",
    re.IGNORECASE,
)


def write_animated_scene(directory):
    """Write a tiny animated glTF used by the dynamic SSC smoke test.

    The fixture contains a translating fractional-alpha foreground surface
    that exercises Tauray's material-alpha any-hit path, an opaque background,
    a glossy surface, a point light, and a camera with a STEP rotation.  The
    short animation crosses both continuous motion and a sudden view change
    within a four-frame 60 Hz smoke run.
    """
    buffer_uri = (
        "data:application/octet-stream;base64,"
        "AACAvwAAgL8AAAAAAACAPwAAgL8AAAAAAACAPwAAgD8AAAAAAACAvwAAgD8A"
        "AAAAAAAAAAAAAAAAAIA/AAAAAAAAAAAAAIA/AAAAAAAAAAAAAIA/AAAAAAAA"
        "AAAAAIA/AAAAAAAAAAAAAIA/AAAAAAAAgD8AAIA/AAAAAAAAgD8AAAEAAgAA"
        "AAIAAwAAAAAACtcjPArXozzNzEw9zcxMvwAAAAAAAADAzczMvgAAAAAAAADA"
        "zczMPgAAAAAAAADAzcxMPwAAAAAAAADAAAAAAAAAAAAAAAAAAACAPwAAAAAA"
        "AAAAAAAAAAAAgD8AAAAAWaJdPgAAAACJ7nk/AAAAAFmiXT4AAAAAie55Pw=="
    )
    scene = {
        "asset": {"version": "2.0", "generator": "Tauray SSC tests"},
        "extensionsUsed": ["KHR_lights_punctual", "TR_data"],
        "extensions": {
            "KHR_lights_punctual": {
                "lights": [
                    {
                        "name": "Animated test point light",
                        "type": "point",
                        "color": [1.0, 0.9, 0.7],
                        "intensity": 80.0,
                    }
                ]
            }
        },
        "buffers": [{"byteLength": 268, "uri": buffer_uri}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": 48},
            {"buffer": 0, "byteOffset": 48, "byteLength": 48},
            {"buffer": 0, "byteOffset": 96, "byteLength": 32},
            {
                "buffer": 0,
                "byteOffset": 128,
                "byteLength": 12,
                "target": 34963,
            },
            {"buffer": 0, "byteOffset": 140, "byteLength": 16},
            {"buffer": 0, "byteOffset": 156, "byteLength": 48},
            {"buffer": 0, "byteOffset": 204, "byteLength": 64},
        ],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": 4,
                "type": "VEC3",
                "min": [-1.0, -1.0, 0.0],
                "max": [1.0, 1.0, 0.0],
            },
            {
                "bufferView": 1,
                "componentType": 5126,
                "count": 4,
                "type": "VEC3",
            },
            {
                "bufferView": 2,
                "componentType": 5126,
                "count": 4,
                "type": "VEC2",
            },
            {
                "bufferView": 3,
                "componentType": 5123,
                "count": 6,
                "type": "SCALAR",
            },
            {
                "bufferView": 4,
                "componentType": 5126,
                "count": 4,
                "type": "SCALAR",
                "min": [0.0],
                "max": [0.05],
            },
            {
                "bufferView": 5,
                "componentType": 5126,
                "count": 4,
                "type": "VEC3",
            },
            {
                "bufferView": 6,
                "componentType": 5126,
                "count": 4,
                "type": "VEC4",
            },
        ],
        "materials": [
            {
                "name": "Diffuse background",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [0.15, 0.2, 0.8, 1.0],
                    "metallicFactor": 0.0,
                    "roughnessFactor": 0.85,
                },
                "emissiveFactor": [0.02, 0.03, 0.15],
                "doubleSided": True,
            },
            {
                "name": "Fractional-alpha foreground",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [0.9, 0.1, 0.08, 0.7],
                    "metallicFactor": 0.0,
                    "roughnessFactor": 0.35,
                },
                "doubleSided": True,
            },
            {
                "name": "Glossy foreground",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [0.8, 0.8, 0.8, 1.0],
                    "metallicFactor": 1.0,
                    "roughnessFactor": 0.0,
                },
                "doubleSided": True,
            },
        ],
        "meshes": [
            {
                "primitives": [
                    {
                        "attributes": {
                            "POSITION": 0,
                            "NORMAL": 1,
                            "TEXCOORD_0": 2,
                        },
                        "indices": 3,
                        "material": material,
                    }
                ]
            }
            for material in range(3)
        ],
        "cameras": [
            {
                "type": "perspective",
                "perspective": {
                    "yfov": 0.8,
                    "aspectRatio": 1.0,
                    "znear": 0.1,
                    "zfar": 100.0,
                },
            }
        ],
        "nodes": [
            {
                "name": "Background",
                "mesh": 0,
                "translation": [0.0, 0.0, -4.0],
                "scale": [2.2, 2.2, 1.0],
            },
            {
                "name": "Moving fractional-alpha occluder",
                "mesh": 1,
                "translation": [-0.8, 0.0, -2.0],
                "scale": [0.65, 0.65, 1.0],
            },
            {
                "name": "Glossy surface",
                "mesh": 2,
                "translation": [0.75, -0.6, -3.0],
                "scale": [0.35, 0.35, 1.0],
            },
            {"name": "Animated camera", "camera": 0},
            {
                "name": "Point light",
                "translation": [0.0, 1.5, -1.0],
                "extensions": {
                    "KHR_lights_punctual": {"light": 0},
                    "TR_data": {"light": {"radius": 0.1, "angle": 0.0}},
                },
            },
        ],
        "animations": [
            {
                "name": "ssc_dynamic",
                "samplers": [
                    {"input": 4, "output": 5, "interpolation": "LINEAR"},
                    {"input": 4, "output": 6, "interpolation": "STEP"},
                ],
                "channels": [
                    {
                        "sampler": 0,
                        "target": {"node": 1, "path": "translation"},
                    },
                    {
                        "sampler": 1,
                        "target": {"node": 3, "path": "rotation"},
                    },
                ],
            }
        ],
        "scenes": [{"nodes": [0, 1, 2, 3, 4]}],
        "scene": 0,
    }
    json_chunk = json.dumps(
        scene, separators=(",", ":")
    ).encode("utf-8")
    json_chunk += b" " * ((-len(json_chunk)) % 4)
    glb = (
        struct.pack("<4sII", b"glTF", 2, 20 + len(json_chunk))
        + struct.pack("<II", len(json_chunk), 0x4E4F534A)
        + json_chunk
    )
    path = pathlib.Path(directory) / "ssc_animated.glb"
    path.write_bytes(glb)
    return path


def write_point_light_scene(directory):
    """Write a camera-facing finite-radius point light for ray-mask tests."""
    buffer_uri = (
        "data:application/octet-stream;base64,"
        "AACAvwAAgL8AAAAAAACAPwAAgL8AAAAAAACAPwAAgD8AAAAAAACAvwAAgD8A"
        "AAAAAAAAAAAAAAAAAIA/AAAAAAAAAAAAAIA/AAAAAAAAAAAAAIA/AAAAAAAA"
        "AAAAAIA/AAAAAAAAAAAAAIA/AAAAAAAAgD8AAIA/AAAAAAAAgD8AAAEAAgAA"
        "AAIAAwAAAAAACtcjPArXozzNzEw9zcxMvwAAAAAAAADAzczMvgAAAAAAAADA"
        "zczMPgAAAAAAAADAzcxMPwAAAAAAAADAAAAAAAAAAAAAAAAAAACAPwAAAAAA"
        "AAAAAAAAAAAAgD8AAAAAWaJdPgAAAACJ7nk/AAAAAFmiXT4AAAAAie55Pw=="
    )
    scene = {
        "asset": {"version": "2.0", "generator": "Tauray SSC tests"},
        "extensionsUsed": ["KHR_lights_punctual", "TR_data"],
        "extensions": {
            "KHR_lights_punctual": {
                "lights": [
                    {
                        "name": "Visible point light",
                        "type": "point",
                        "color": [1.0, 0.25, 0.05],
                        "intensity": 40.0,
                    }
                ]
            }
        },
        "buffers": [{"byteLength": 268, "uri": buffer_uri}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": 48},
            {"buffer": 0, "byteOffset": 48, "byteLength": 48},
            {"buffer": 0, "byteOffset": 96, "byteLength": 32},
            {
                "buffer": 0,
                "byteOffset": 128,
                "byteLength": 12,
                "target": 34963,
            },
        ],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": 4,
                "type": "VEC3",
                "min": [-1.0, -1.0, 0.0],
                "max": [1.0, 1.0, 0.0],
            },
            {
                "bufferView": 1,
                "componentType": 5126,
                "count": 4,
                "type": "VEC3",
            },
            {
                "bufferView": 2,
                "componentType": 5126,
                "count": 4,
                "type": "VEC2",
            },
            {
                "bufferView": 3,
                "componentType": 5123,
                "count": 6,
                "type": "SCALAR",
            },
        ],
        "materials": [
            {
                "name": "Black background",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [0.0, 0.0, 0.0, 1.0],
                    "metallicFactor": 0.0,
                    "roughnessFactor": 1.0,
                },
                "doubleSided": True,
            }
        ],
        "meshes": [
            {
                "primitives": [
                    {
                        "attributes": {
                            "POSITION": 0,
                            "NORMAL": 1,
                            "TEXCOORD_0": 2,
                        },
                        "indices": 3,
                        "material": 0,
                    }
                ]
            }
        ],
        "cameras": [
            {
                "type": "perspective",
                "perspective": {
                    "yfov": 0.8,
                    "aspectRatio": 1.0,
                    "znear": 0.1,
                    "zfar": 100.0,
                },
            }
        ],
        "nodes": [
            {
                "name": "Black background",
                "mesh": 0,
                "translation": [0.0, 0.0, -4.0],
                "scale": [3.0, 3.0, 1.0],
            },
            {"name": "Camera", "camera": 0},
            {
                "name": "Visible point light",
                "translation": [0.0, 0.0, -2.0],
                "extensions": {
                    "KHR_lights_punctual": {"light": 0},
                    "TR_data": {
                        "light": {"radius": 0.45, "angle": 0.0}
                    },
                },
            },
            {
                "name": "Opposite-facing black background",
                "mesh": 0,
                "translation": [0.0, 0.0, 4.0],
                "scale": [3.0, 3.0, 1.0],
            },
            {
                "name": "Opposite-facing visible point light",
                "translation": [0.0, 0.0, 2.0],
                "extensions": {
                    "KHR_lights_punctual": {"light": 0},
                    "TR_data": {
                        "light": {"radius": 0.45, "angle": 0.0}
                    },
                },
            },
        ],
        "scenes": [{"nodes": [0, 1, 2, 3, 4]}],
        "scene": 0,
    }
    json_chunk = json.dumps(
        scene, separators=(",", ":")
    ).encode("utf-8")
    json_chunk += b" " * ((-len(json_chunk)) % 4)
    glb = (
        struct.pack("<4sII", b"glTF", 2, 20 + len(json_chunk))
        + struct.pack("<II", len(json_chunk), 0x4E4F534A)
        + json_chunk
    )
    path = pathlib.Path(directory) / "ssc_point_light.glb"
    path.write_bytes(glb)
    return path


def parse_stats(output):
    """Return numeric key/value dictionaries for every SSC_STATS log line."""
    return parse_ssc_stats(output)


def parse_stereo_stats(output):
    """Return numeric records emitted by debug-only stereo validation."""
    records = []
    for line_number, line in enumerate(output.splitlines(), start=1):
        if STEREO_STATS_MARKER not in line:
            continue
        if line.count(STEREO_STATS_MARKER) != 1:
            raise RuntimeError(
                "line {} contains multiple {} markers".format(
                    line_number, STEREO_STATS_MARKER
                )
            )
        payload = line.split(STEREO_STATS_MARKER, 1)[1].strip()
        if not INTEGER_PAYLOAD.fullmatch(payload):
            raise RuntimeError(
                "line {} has malformed {} integer payload: {}".format(
                    line_number, STEREO_STATS_MARKER, payload
                )
            )
        values = {}
        for key, value in KEY_VALUE.findall(payload):
            values[key.replace("-", "_")] = int(value)
        if values:
            records.append(values)
    return records


def check_exr(path, width, height):
    if not path.is_file():
        raise RuntimeError("missing output file: " + str(path))
    if path.stat().st_size <= len(EXR_MAGIC):
        raise RuntimeError("empty or truncated output file: " + str(path))
    with path.open("rb") as stream:
        if stream.read(len(EXR_MAGIC)) != EXR_MAGIC:
            raise RuntimeError("output is not an OpenEXR file: " + str(path))
    try:
        result = scan_uncompressed_exr(path)
    except (BenchmarkError, OSError) as error:
        raise RuntimeError(
            "failed to validate OpenEXR output {}: {}".format(path, error)
        ) from error
    if result["width"] != width or result["height"] != height:
        raise RuntimeError(
            "{} has size {}x{}, expected {}x{}".format(
                path,
                result["width"],
                result["height"],
                width,
                height,
            )
        )
    if result["non_finite_values"] != 0:
        raise RuntimeError(
            "{} contains {} NaN/Inf values".format(
                path, result["non_finite_values"]
            )
        )


def check_gpu_invariants(
    stats,
    strict,
    frames,
    adaptive,
    width,
    height,
    shading_rate,
):
    gpu_records = [
        record for record in stats
        if record.get("gpu_ready", 0) == 1
    ]
    views = {
        record["view"] for record in stats if "view" in record
    }
    expected_completed = max(frames - 2, 0) * max(len(views), 1)
    if strict and len(gpu_records) < expected_completed:
        raise RuntimeError(
            "--strict-stats expected at least {} completed GPU records, "
            "but found {}".format(expected_completed, len(gpu_records))
        )

    required_counters = {
        "frame",
        "view",
        "gpu_ready",
        "history_valid",
        "reprojection_attempts",
        "reprojected",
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
    }

    zero_counters = (
        "nonfinite_radiance",
        "worklist_overflow",
        "invalid_masks",
        "invalid_first_hits",
        "resolve_reference_mismatch",
    )
    observed_nearest_unshaded_hit = False
    for record in gpu_records:
        if strict:
            missing = sorted(required_counters.difference(record))
            if missing:
                raise RuntimeError(
                    "completed SSC GPU statistics record is missing: " +
                    ", ".join(missing)
                )
        frame = record.get("frame", "?")
        view = record.get("view", "?")
        for counter in zero_counters:
            if record.get(counter, 0) != 0:
                raise RuntimeError(
                    "SSC GPU invariant failed at frame {}, view {}: {}={}"
                    .format(frame, view, counter, record[counter])
                )

        occupied = record.get("occupied_samples")
        visible = record.get("visible_samples")
        if (
            occupied is not None
            and visible is not None
            and (visible < 0 or visible > occupied)
        ):
            raise RuntimeError(
                "SSC GPU invariant failed at frame {}, view {}: "
                "visible_samples={} is outside [0, occupied_samples={}]"
                .format(frame, view, visible, occupied)
            )

        attempts = record.get("reprojection_attempts")
        reprojected = record.get("reprojected")
        if (
            attempts is not None
            and reprojected is not None
            and (reprojected < 0 or reprojected > attempts)
        ):
            raise RuntimeError(
                "SSC GPU invariant failed at frame {}, view {}: "
                "reprojected={} is outside [0, attempts={}]"
                .format(frame, view, reprojected, attempts)
            )

        selected = record.get("shade_selected")
        evaluated = record.get("shade_evaluated")
        if (
            selected is not None
            and evaluated is not None
            and (evaluated < 0 or evaluated > selected)
        ):
            raise RuntimeError(
                "SSC GPU invariant failed at frame {}, view {}: "
                "shade_evaluated={} is outside [0, shade_selected={}]"
                .format(frame, view, evaluated, selected)
            )
        if adaptive:
            observed_nearest_unshaded_hit |= \
                record.get("resolve_nearest_unshaded_hits", 0) > 0
            for counter in ("shade_forced", "fallback_primary_rays"):
                if record.get(counter, 0) != 0:
                    raise RuntimeError(
                        "adaptive SSC exceeded the total shading budget at "
                        "frame {}, view {}: {}={}".format(
                            frame, view, counter, record.get(counter)
                        )
                    )
            if selected is not None and evaluated is not None and \
                    evaluated != selected:
                raise RuntimeError(
                    "adaptive SSC selected {} but evaluated {} samples at "
                    "frame {}, view {}".format(
                        selected, evaluated, frame, view
                    )
                )
            requested = int(width * height * max(shading_rate, 0.0) + 0.5)
            upper = int(requested * 1.02 + 0.999999)
            if selected is not None and selected > upper:
                raise RuntimeError(
                    "adaptive SSC selected {} samples at frame {}, view {}; "
                    "total budget is {} with 2% allowance ({})".format(
                        selected, frame, view, requested, upper
                    )
                )
        elif record.get("empty_resolve_pixels", 0) != 0:
            raise RuntimeError(
                "SSC GPU invariant failed at frame {}, view {}: "
                "empty_resolve_pixels={}".format(
                    frame, view, record.get("empty_resolve_pixels")
                )
            )
    if strict and adaptive and shading_rate < 1.0 and gpu_records and \
            not observed_nearest_unshaded_hit:
        raise RuntimeError(
            "--strict-stats adaptive cold-start did not exercise the "
            "nearest visible hit without radiance"
        )
    return bool(gpu_records)


def check_history_reuse(stats):
    """Check reuse when a compatible counter is present.

    Returns False when this build emitted no usable history counter, allowing
    the smoke test to remain useful while asynchronous statistics are disabled.
    """
    gpu_records = [
        record for record in stats
        if record.get("gpu_ready", 0) == 1 and
        "reprojected" in record
    ]
    if any(record.get("reprojected", 0) > 0 for record in gpu_records):
        return True
    if len(gpu_records) >= 2:
        raise RuntimeError(
            "SSC emitted multiple completed GPU statistics records, but no "
            "reprojected samples were observed"
        )

    reuse_records = [
        record for record in stats
        if "reprojected" in record or "history_valid" in record
    ]
    if not reuse_records:
        return False

    reused = any(
        record.get("reprojected", 0) > 0 or
        record.get("history_valid", 0) == 1
        for record in reuse_records
    )
    if reused:
        return True

    # A single zero-valued record can be the first asynchronous readback.
    # Two or more records demonstrate that later frames were observed and make
    # absence of reuse a real regression.
    if len(reuse_records) >= 2:
        raise RuntimeError(
            "SSC emitted history statistics for multiple frames, but no "
            "reprojected samples or valid history were observed"
        )
    return False


def check_stereo_invariants(stats, strict, frames, expected_pixels):
    gpu_records = [
        record for record in stats
        if record.get("gpu_ready", 0) == 1
    ]
    if strict and len(gpu_records) < max(frames - 2, 0):
        raise RuntimeError(
            "--strict-stats expected at least {} completed stereo GPU "
            "records, but found {}".format(
                max(frames - 2, 0), len(gpu_records)
            )
        )

    hash_keys = [
        "{}_hash_{}_{}".format(eye, phase, lane)
        for eye in ("left", "right")
        for phase in ("before", "after")
        for lane in range(4)
    ]
    required = {
        "frame",
        "gpu_ready",
        "native_cache_unchanged",
        "left_cache_unchanged",
        "right_cache_unchanged",
        "correspondence_failed",
        "correspondence_accepted",
        "failure_output_mismatch",
        "symmetry_checked",
        "symmetry_expected",
        "symmetry_mismatch",
        "left_correspondence_failed",
        "right_correspondence_failed",
        "left_correspondence_accepted",
        "right_correspondence_accepted",
        "left_failure_output_mismatch",
        "right_failure_output_mismatch",
        "left_symmetry_checked",
        "right_symmetry_checked",
        "left_symmetry_mismatch",
        "right_symmetry_mismatch",
        "neighborhood_changed",
        "left_neighborhood_changed",
        "right_neighborhood_changed",
    }.union(hash_keys)

    observed_failure = False
    for record in gpu_records:
        if strict:
            missing = sorted(required.difference(record))
            if missing:
                raise RuntimeError(
                    "completed SSC stereo statistics record is missing: " +
                    ", ".join(missing)
                )
        frame = record.get("frame", "?")
        for key in (
            "native_cache_unchanged",
            "left_cache_unchanged",
            "right_cache_unchanged",
        ):
            if record.get(key) != 1:
                raise RuntimeError(
                    "SSC stereo cache integrity failed at frame {}: {}={}"
                    .format(frame, key, record.get(key))
                )
        for eye in ("left", "right"):
            for lane in range(4):
                before = record.get(
                    "{}_hash_before_{}".format(eye, lane)
                )
                after = record.get(
                    "{}_hash_after_{}".format(eye, lane)
                )
                if before is None or after is None:
                    if strict:
                        raise RuntimeError(
                            "SSC stereo cache hash is incomplete at frame {}"
                            .format(frame)
                        )
                elif before != after:
                    raise RuntimeError(
                        "SSC stereo modified the {} native cache at frame "
                        "{} (hash lane {}: {} != {})".format(
                            eye, frame, lane, before, after
                        )
                    )

        if record.get("failure_output_mismatch", 0) != 0:
            raise RuntimeError(
                "SSC stereo correspondence fallback was not bitwise equal "
                "to the target at frame {} ({} mismatches)".format(
                    frame, record["failure_output_mismatch"]
                )
            )
        if record.get("symmetry_mismatch", 0) != 0:
            raise RuntimeError(
                "SSC stereo swapped-eye validation failed at frame {} "
                "({} mismatches)".format(
                    frame, record["symmetry_mismatch"]
                )
            )

        for eye in ("left", "right"):
            accepted = record.get(
                "{}_correspondence_accepted".format(eye), 0
            )
            changed = record.get(
                "{}_neighborhood_changed".format(eye), 0
            )
            if accepted <= 0:
                raise RuntimeError(
                    "SSC stereo exercised no accepted {}-eye "
                    "correspondence at frame {}".format(eye, frame)
                )
            if changed <= 0:
                raise RuntimeError(
                    "SSC stereo target 3x3 neighborhood changed no {}-eye "
                    "pixels at frame {}".format(eye, frame)
                )
        if record.get("neighborhood_changed") != (
            record.get("left_neighborhood_changed", 0) +
            record.get("right_neighborhood_changed", 0)
        ):
            raise RuntimeError(
                "SSC stereo neighborhood counter total is inconsistent at "
                "frame {}".format(frame)
            )

        per_eye_expected = expected_pixels
        total_expected = 2 * per_eye_expected
        if (
            record.get("left_symmetry_checked") != per_eye_expected or
            record.get("right_symmetry_checked") != per_eye_expected or
            record.get("symmetry_checked") != total_expected or
            record.get("symmetry_expected") != total_expected
        ):
            raise RuntimeError(
                "SSC stereo symmetry validation did not cover every pixel "
                "at frame {}: left={}, right={}, total={}/{}".format(
                    frame,
                    record.get("left_symmetry_checked"),
                    record.get("right_symmetry_checked"),
                    record.get("symmetry_checked"),
                    total_expected,
                )
            )
        observed_failure |= record.get("correspondence_failed", 0) > 0

    if strict and not observed_failure:
        raise RuntimeError(
            "--strict-stats stereo validation observed no failed "
            "correspondence, so the exact target-eye fallback was not "
            "exercised"
        )
    return bool(gpu_records)


def option_value(arguments, name, default):
    prefix = name + "="
    value = default
    for argument in arguments:
        if argument.startswith(prefix):
            value = argument[len(prefix):]
    return value


def validate_ssc(
    executable,
    scene,
    frames,
    width,
    height,
    timeout,
    extra_args,
    strict_stats,
    generated_scene,
):
    if frames < 3:
        raise ValueError("--frames must be at least 3 for a temporal smoke test")
    if width <= 0 or height <= 0:
        raise ValueError("image dimensions must be positive")

    with tempfile.TemporaryDirectory(prefix="tauray-ssc-test-") as tmpdir:
        if generated_scene == "animated":
            scene = write_animated_scene(tmpdir)
        output_prefix = pathlib.Path(tmpdir) / "frame"
        command = [
            str(executable),
            "--renderer=ssc",
            "--width=" + str(width),
            "--height=" + str(height),
            "--headless=" + str(output_prefix),
            "--filetype=exr",
            "--format=rgb32",
            "--compression=none",
            "--replay",
            "--frames=" + str(frames),
            "--ssc.debug-stats=on",
        ]
        command.extend(extra_args)
        command.append(str(scene))

        try:
            render = subprocess.run(
                command,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as error:
            raise RuntimeError(
                "Tauray SSC smoke test timed out after {} seconds\ncommand: {}"
                .format(timeout, " ".join(command))
            ) from error

        combined_log = render.stdout + "\n" + render.stderr
        if render.returncode != 0:
            raise RuntimeError(
                "Tauray returned {}\ncommand: {}\nstdout:\n{}\nstderr:\n{}"
                .format(
                    render.returncode,
                    " ".join(command),
                    render.stdout,
                    render.stderr,
                )
            )
        validation_matches = VALIDATION_ERROR.findall(combined_log)
        if validation_matches:
            raise RuntimeError(
                "Vulkan validation reported {} error marker(s)\ncommand: {}\n{}"
                .format(
                    len(validation_matches),
                    " ".join(command),
                    combined_log,
                )
            )

        outputs = sorted(
            output_prefix.parent.glob(output_prefix.name + "*.exr")
        )
        if len(outputs) < frames:
            raise RuntimeError(
                "expected at least {} EXR frames, found {}: {}"
                .format(frames, len(outputs), ", ".join(map(str, outputs)))
            )
        for output in outputs:
            check_exr(output, width, height)

        stats = parse_stats(combined_log)
        shade_mode = option_value(
            extra_args, "--ssc.shade-mode", "adaptive"
        )
        shading_rate = float(option_value(
            extra_args, "--ssc.shading-rate", "0.70"
        ))
        check_gpu_invariants(
            stats,
            strict_stats,
            frames,
            shade_mode == "adaptive",
            width,
            height,
            shading_rate,
        )
        reuse_checked = check_history_reuse(stats)
        expect_stereo = (
            any(
                arg.startswith("--camera-grid=2,")
                for arg in extra_args
            )
            and "--ssc.stereo-mode=off" not in extra_args
        )
        stereo_checked = False
        if expect_stereo:
            stereo_stats = parse_stereo_stats(combined_log)
            stereo_checked = check_stereo_invariants(
                stereo_stats,
                strict_stats,
                frames,
                width * height,
            )
        if strict_stats and not any(
            record.get("gpu_ready", 0) == 1
            and record.get("reprojected", 0) > 0
            for record in stats
        ):
            raise RuntimeError(
                "--strict-stats requested, but completed GPU counters show "
                "no non-zero reprojection/history reuse"
            )
        if strict_stats and not reuse_checked:
            raise RuntimeError(
                "--strict-stats requested, but no conclusive SSC history "
                "reuse counter was emitted"
            )
        if strict_stats and expect_stereo and not stereo_checked:
            raise RuntimeError(
                "--strict-stats requested for stereo, but no completed "
                "SSC stereo validation record was emitted"
            )

        print(
            "SSC headless smoke passed: {} frame(s), {}x{}, {}, {}"
            .format(
                len(outputs),
                width,
                height,
                "history reuse confirmed" if reuse_checked
                else "history statistics check skipped",
                "stereo invariants confirmed" if stereo_checked
                else "stereo validation not requested",
            )
        )


def main():
    parser = argparse.ArgumentParser(
        description="Run a multi-frame Tauray SSC headless smoke test."
    )
    parser.add_argument("--executable", required=True, type=pathlib.Path)
    parser.add_argument("--scene", required=True, type=pathlib.Path)
    parser.add_argument(
        "--generated-scene",
        choices=("animated",),
        help="Replace --scene with a generated SSC stress fixture.",
    )
    parser.add_argument("--frames", type=int, default=3)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--height", type=int, default=64)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument(
        "--extra-arg",
        action="append",
        default=[],
        help="Additional Tauray argument; may be specified repeatedly.",
    )
    parser.add_argument(
        "--strict-stats",
        action="store_true",
        help="Fail instead of skipping when history reuse cannot be confirmed.",
    )
    args = parser.parse_args()

    try:
        validate_ssc(
            executable=args.executable,
            scene=args.scene,
            frames=args.frames,
            width=args.width,
            height=args.height,
            timeout=args.timeout,
            extra_args=args.extra_arg,
            strict_stats=args.strict_stats,
            generated_scene=args.generated_scene,
        )
    except (OSError, RuntimeError, ValueError) as error:
        print("SSC validation failed: " + str(error), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
