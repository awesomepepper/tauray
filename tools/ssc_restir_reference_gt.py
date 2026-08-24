"""Render selected camera poses with Tauray's bundled reference preset.

The existing nine-method SSC-ReSTIR V1 image and timing batches are treated as
immutable inputs.  This tool adds one independent reference batch, audits it,
and regenerates only the four comparison sheets, report, and provenance.

Only the comparison poses F0/F30/F59 are rendered.  Every pose is a separate
Tauray process so its path-tracer sample counter starts at zero and no state is
shared across camera poses.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Sequence

import ssc_restir_dynamic_benchmark as benchmark


REFERENCE_PRESET = benchmark.REPO_ROOT / "data" / "presets" / "reference.cfg"
DEFAULT_GT_ROOT = benchmark.DEFAULT_OUTPUT_ROOT / benchmark.REFERENCE_GT_DIRECTORY
SEED_DERIVATION_LABEL = (
    "tauray-ssc-v1/reference-selected-poses/2026-08-24/v2"
)
SEED_DERIVATION_SHA256 = hashlib.sha256(
    SEED_DERIVATION_LABEL.encode("utf-8")
).hexdigest()
REFERENCE_SEED = (
    int.from_bytes(bytes.fromhex(SEED_DERIVATION_SHA256)[:4], "little")
    & 0x7FFFFFFF
)
REFERENCE_SAMPLES_PER_PASS = 64
REFERENCE_FRAMES = tuple(benchmark.SELECTED_FRAMES)
REFERENCE_FRAME_COUNT = len(REFERENCE_FRAMES)
REFERENCE_TOTAL_FRAME_COUNT = len(benchmark.SCENES) * REFERENCE_FRAME_COUNT
PRE_INTEGRATION_PROVENANCE_NAME = (
    "nine-method-provenance-before-reference-gt.json"
)
EXPECTED_NINE_METHOD_PROVENANCE_SHA256 = (
    "c1061f7a717cc60001e407f8341a01f6b6779b11f150ea0a114cae1e95ecd880"
)
PILOT_SIZES = {
    "cornell-box": (128, 128),
    "modern-hall": (128, 128),
    "kitchen": (160, 90),
    "bathroom2": (160, 90),
}
PRESET_AUTHORITATIVE_PARAMETERS = frozenset(
    (
        "film",
        "max-ray-depth",
        "samples-per-pixel",
        "sampler",
        "tri-light-mode",
        "renderer",
        "tonemap",
        "filetype",
    )
)
LOG_DANGER_PATTERN = re.compile(
    r"(?i)(?:"
    r"VUID-[A-Za-z0-9_-]+|"
    r"validation\s+error|"
    r"VK_ERROR_[A-Za-z0-9_]+|"
    r"device\s+los(?:t|s)|"
    r"\bfatal\b|"
    r"\bassert(?:ion)?(?:\s+failed)?\b|"
    r"out\s+of\s+(?:device\s+|host\s+)?memory|"
    r"\bOOM\b|"
    r"\bWARN(?:ING)?\b|"
    r"\bERROR\b"
    r")"
)


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def parse_preset(path: Path) -> dict[str, str]:
    parameters: dict[str, str] = {}
    for line_number, source in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = source.split("#", 1)[0].strip()
        if not line:
            continue
        parts = line.split(maxsplit=1)
        if len(parts) != 2:
            raise RuntimeError(
                f"Malformed preset entry at {path}:{line_number}: {source!r}"
            )
        name, value = parts
        if name in parameters:
            raise RuntimeError(
                f"Duplicate preset parameter at {path}:{line_number}: {name}"
            )
        parameters[name] = value
    missing = PRESET_AUTHORITATIVE_PARAMETERS - parameters.keys()
    if missing:
        raise RuntimeError(
            "Reference preset is missing authoritative parameters: "
            + ", ".join(sorted(missing))
        )
    return parameters


def validate_seed() -> None:
    if REFERENCE_SEED != benchmark.REFERENCE_GT_SEED:
        raise RuntimeError(
            "Reference seed constant does not match its documented derivation"
        )
    overlap = set(benchmark.IMAGE_SEEDS) & {REFERENCE_SEED}
    if overlap:
        raise RuntimeError(f"Reference seed overlaps test seeds: {overlap}")


def option_name(argument: str) -> str | None:
    if not argument.startswith("--"):
        return None
    return argument[2:].split("=", 1)[0]


def reference_arguments(
    scene: benchmark.SceneSpec,
    scene_root: Path,
    run_root: Path,
    width: int,
    height: int,
    frame: int,
    *,
    pilot: bool,
) -> list[str]:
    frames_root = scene_root / "frames"
    if frame not in REFERENCE_FRAMES:
        raise RuntimeError(f"Frame F{frame} is not in the frozen GT pose set")
    arguments = [
        "--preset=reference",
        "--devices=0",
        "--validation=on",
        "--display=headless",
        "--replay=on",
        f"--animation={benchmark.ANIMATION_NAME}",
        "--camera=Camera",
        "--camera-clip-range=0.01,100",
        f"--width={width}",
        f"--height={height}",
        f"--frames={frame + 1}",
        f"--skip-frames={frame}",
        "--warmup-frames=0",
        f"--framerate={benchmark.FRAMERATE}",
        f"--samples-per-pass={REFERENCE_SAMPLES_PER_PASS}",
        "--film-radius=0.5",
        "--bounce-mode=material",
        "--multiple-importance-sampling=power",
        "--sample-point-lights=1",
        "--sample-directional-lights=1",
        "--sample-emissive-triangles=1",
        "--sample-envmap=1",
        "--indirect-clamping=0",
        "--regularization=0",
        "--force-double-sided=on",
        "--accumulation=off",
        "--denoiser=none",
        "--temporal-reprojection=0",
        "--progress=on",
        f"--rng-seed={REFERENCE_SEED}",
        "--exposure=1",
        "--format=rgb32",
        "--compression=piz",
        f"--camera-log={run_root / 'camera'}",
        f"--headless={frames_root / 'frame_'}",
    ]
    if pilot:
        arguments.extend(
            (
                "--timing=on",
                f"--timing-output={run_root / 'timing.log'}",
            )
        )
    arguments.append(str(scene.scene_path))
    collisions = PRESET_AUTHORITATIVE_PARAMETERS & {
        name for name in map(option_name, arguments[1:]) if name is not None
    }
    if collisions:
        raise RuntimeError(
            "GT command overrides reference-authoritative parameters: "
            + ", ".join(sorted(collisions))
        )
    if arguments[0] != "--preset=reference":
        raise RuntimeError("Reference preset must be parsed before all overrides")
    return arguments


def renderer_identity(
    tauray: Path,
    scene: benchmark.SceneSpec,
    arguments: Sequence[str],
) -> dict:
    executable = tauray.resolve()
    buffers = benchmark.local_scene_buffers(scene.scene_path)
    renderer_inputs = {
        "argv": [str(executable), *arguments],
        "tauray": {
            "path": str(executable),
            "sha256": benchmark.cached_sha256(str(executable)),
        },
        "reference_preset": {
            "path": str(REFERENCE_PRESET.resolve()),
            "sha256": benchmark.cached_sha256(str(REFERENCE_PRESET.resolve())),
            "parameters": parse_preset(REFERENCE_PRESET),
        },
        "scene": {
            "path": str(scene.scene_path.resolve()),
            "sha256": benchmark.cached_sha256(str(scene.scene_path.resolve())),
        },
        "buffers": [
            {
                "path": str(path),
                "sha256": benchmark.cached_sha256(str(path)),
            }
            for path in buffers
        ],
        "shader_tree": {
            "path": str((benchmark.REPO_ROOT / "shader").resolve()),
            "algorithm": "sha256(sorted POSIX relative path + NUL + file bytes)",
            "sha256": benchmark.tree_sha256(
                str((benchmark.REPO_ROOT / "shader").resolve())
            ),
        },
        "camera_manifest": {
            "path": str(benchmark.CAMERA_MANIFEST.resolve()),
            "sha256": benchmark.sha256(benchmark.CAMERA_MANIFEST),
        },
    }
    generator = {
        "path": str(Path(__file__).resolve()),
        "sha256": benchmark.sha256(Path(__file__).resolve()),
        "comparison_generator_path": str(
            (benchmark.REPO_ROOT / "tools" / "ssc_restir_dynamic_benchmark.py").resolve()
        ),
        "comparison_generator_sha256": benchmark.sha256(
            benchmark.REPO_ROOT / "tools" / "ssc_restir_dynamic_benchmark.py"
        ),
    }
    # Only inputs that can change renderer output participate in the
    # completion fingerprint.  Generator hashes remain marker metadata so a
    # report-only edit cannot invalidate an expensive 16,384-spp sequence.
    encoded = json.dumps(
        renderer_inputs, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return {
        "fingerprint": hashlib.sha256(encoded).hexdigest(),
        "renderer_inputs": renderer_inputs,
        "generator": generator,
    }


def sequence_paths(root: Path) -> list[Path]:
    return [
        root / "frames" / f"frame_{frame}.exr"
        for frame in REFERENCE_FRAMES
    ]


def frame_run_root(scene_root: Path, frame: int) -> Path:
    return scene_root / "runs" / f"frame-{frame}"


def assert_scoped_root(root: Path, gt_root: Path) -> None:
    resolved = root.resolve()
    allowed = gt_root.resolve()
    if not resolved.is_relative_to(allowed) or resolved == allowed:
        raise RuntimeError(f"Refusing to mutate unscoped GT path: {resolved}")


def clear_generated_frame(
    run_root: Path, scene_root: Path, gt_root: Path, frame: int
) -> None:
    assert_scoped_root(run_root, gt_root)
    assert_scoped_root(scene_root, gt_root)
    (scene_root / "frames" / f"frame_{frame}.exr").unlink(missing_ok=True)
    for path in (
        run_root / "camera.json",
        run_root / "timing.log",
        run_root / "render.log",
        run_root / "command.txt",
        run_root / "audit.json",
        run_root / ".complete.json",
    ):
        path.unlink(missing_ok=True)


def frame_complete(
    run_root: Path, scene_root: Path, frame: int, identity: dict
) -> bool:
    """Verify one resumable selected-pose run without trusting its marker.

    The compressed EXR and all run metadata are hashed directly.  A stale or
    partially copied marker can therefore never suppress a required rerender.
    """
    marker_path = run_root / ".complete.json"
    audit_path = run_root / "audit.json"
    command_path = run_root / "command.txt"
    camera_path = run_root / "camera.json"
    log_path = run_root / "render.log"
    output_path = scene_root / "frames" / f"frame_{frame}.exr"
    timing_expected = any(
        argument == "--timing=on"
        for argument in identity["renderer_inputs"]["argv"]
    )
    timing_path = run_root / "timing.log"
    required = (marker_path, audit_path, command_path, camera_path, log_path)
    if timing_expected:
        required = (*required, timing_path)
    if any(not path.is_file() for path in required):
        return False
    try:
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        if (
            marker.get("fingerprint") != identity["fingerprint"]
            or marker.get("renderer_inputs") != identity["renderer_inputs"]
            or marker.get("artifact_kind")
            != "tauray-reference-preset-selected-pose"
            or marker.get("frame") != frame
            or marker.get("audit_sha256") != benchmark.sha256(audit_path)
            or audit.get("status") != "passed"
            or audit.get("frame") != frame
            or audit.get("errors") != []
            or audit.get("camera", {}).get("passed") is not True
            or audit.get("log", {}).get("passed") is not True
            or (timing_expected and audit.get("timing", {}).get("passed") is not True)
        ):
            return False

        expected_command = subprocess.list2cmdline(
            identity["renderer_inputs"]["argv"]
        )
        if command_path.read_text(encoding="utf-8").strip() != expected_command:
            return False
        if audit.get("camera", {}).get("sha256") != benchmark.sha256(camera_path):
            return False
        if audit.get("log", {}).get("sha256") != benchmark.sha256(log_path):
            return False
        if timing_expected and (
            audit.get("timing", {}).get("sha256")
            != benchmark.sha256(timing_path)
            or marker.get("timing_sha256") != benchmark.sha256(timing_path)
        ):
            return False

        exr_audit = audit.get("exr", {})
        if (
            exr_audit.get("passed") is not True
            or exr_audit.get("finite") is not True
            or exr_audit.get("frame") != frame
            or not output_path.is_file()
            or output_path.resolve() != Path(exr_audit.get("path", "")).resolve()
            or output_path.stat().st_size != exr_audit.get("bytes")
        ):
            return False
        output_digest = benchmark.sha256(output_path)
        return (
            output_digest == exr_audit.get("sha256")
            and output_digest == marker.get("output_sha256")
        )
    except (KeyError, OSError, TypeError, ValueError):
        return False


def invoke(
    tauray: Path,
    arguments: Sequence[str],
    root: Path,
    label: str,
    heartbeat_seconds: float,
) -> float:
    command = [str(tauray), *map(str, arguments)]
    rendered = subprocess.list2cmdline(command)
    atomic_write_text(root / "command.txt", rendered + "\n")
    root.mkdir(parents=True, exist_ok=True)
    log_path = root / "render.log"
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {label}", flush=True)
    started = time.perf_counter()
    with log_path.open("w", encoding="utf-8", errors="replace") as log:
        process = None
        try:
            process = subprocess.Popen(
                command,
                cwd=benchmark.REPO_ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            while process.poll() is None:
                time.sleep(heartbeat_seconds)
                if process.poll() is None:
                    elapsed = time.perf_counter() - started
                    print(
                        f"  {label}: still rendering "
                        f"({elapsed / 60:.1f} min)",
                        flush=True,
                    )
            return_code = process.returncode
        except BaseException:
            if process is not None and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=10)
            raise
    elapsed = time.perf_counter() - started
    if return_code:
        tail = log_path.read_text(
            encoding="utf-8", errors="replace"
        ).splitlines()[-120:]
        raise RuntimeError(
            f"{label} failed with exit code {return_code}\n"
            + "\n".join(tail)
        )
    print(f"  completed in {elapsed / 60:.2f} min", flush=True)
    return elapsed


def audit_log(path: Path) -> dict:
    text = path.read_text(encoding="utf-8", errors="replace")
    matches = sorted(
        set(match.group(0) for match in LOG_DANGER_PATTERN.finditer(text))
    )
    matching_lines = sorted(
        set(
            line.strip()
            for line in text.splitlines()
            if LOG_DANGER_PATTERN.search(line)
        )
    )
    return {
        "path": str(path.resolve()),
        "sha256": benchmark.sha256(path),
        "danger_matches": matches,
        "danger_lines": matching_lines,
        # Retain the original field for consumers of the first audit schema.
        "vuid_or_error_matches": matches,
        "passed": not matches,
    }


def audit_timing(path: Path, frame: int) -> dict:
    records = benchmark.parse_timing(path)
    errors = []
    positive_gpu_ms = [
        record.gpu_ms
        for record in records
        if record.gpu_ms is not None
        and math.isfinite(record.gpu_ms)
        and record.gpu_ms > 0
    ]
    if not positive_gpu_ms:
        errors.append("timing log has no positive finite DEVICE 0 duration")
    if (
        len(records) != 1
        or [record.frame for record in records] != [0]
        or len(positive_gpu_ms) != 1
    ):
        errors.append(
            "selected-pose pilot must contain exactly one DEVICE 0 trace at "
            "the fresh renderer's internal frame 0"
        )
    gpu_ms = math.fsum(positive_gpu_ms) if positive_gpu_ms else None
    return {
        "path": str(path.resolve()),
        "sha256": benchmark.sha256(path),
        "frame": frame,
        "record_count": len(records),
        "recorded_trace_frames": [record.frame for record in records],
        "positive_device_span_count": len(positive_gpu_ms),
        "gpu_ms": gpu_ms,
        "errors": errors,
        "passed": not errors,
    }


def audit_camera(
    path: Path, frame: int, np, pilot_path: Path | None = None
) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    frames = payload.get("frames", [])
    errors = []
    expected_log_frames = frame + 1
    if len(frames) != expected_log_frames:
        errors.append(
            f"camera log has {len(frames)} frames, expected {expected_log_frames}"
        )
    views = [entry.get("view", []) for entry in frames]
    if any(len(view) != 16 for view in views):
        errors.append("camera log contains a non-4x4 view matrix")
    finite_views = all(
        len(view) == 16
        and bool(np.all(np.isfinite(np.asarray(view, dtype=np.float64))))
        for view in views
    )
    if not finite_views:
        errors.append("camera log contains a non-finite view matrix")
    target_view = views[frame] if len(views) > frame else []
    if len(target_view) != 16:
        errors.append(f"camera log does not contain a valid target view for F{frame}")
    pilot_match = None
    if pilot_path is not None:
        pilot = json.loads(pilot_path.read_text(encoding="utf-8"))
        pilot_frames = pilot.get("frames", [])
        pilot_target = (
            pilot_frames[frame].get("view", [])
            if len(pilot_frames) > frame
            else []
        )
        pilot_match = (
            target_view == pilot_target
            and payload.get("projection") == pilot.get("projection")
        )
        if not pilot_match:
            errors.append(
                f"formal target camera for F{frame} differs from the pilot"
            )
    return {
        "path": str(path.resolve()),
        "sha256": benchmark.sha256(path),
        "frame_count": len(frames),
        "all_views_finite": finite_views,
        "target_frame": frame,
        "target_view": target_view,
        "projection": payload.get("projection"),
        "matches_pilot_target_view_exactly": pilot_match,
        "errors": errors,
        "passed": not errors,
    }


def audit_exr(
    path: Path, frame: int, width: int, height: int, np, pyexr
) -> dict:
    errors = []
    if not path.is_file():
        errors.append(f"missing selected-pose output {path.name}")
        return {
            "frame": frame,
            "path": str(path.resolve()),
            "finite": False,
            "errors": errors,
            "passed": False,
        }
    try:
        with pyexr.open(str(path)) as reader:
            channels = list(reader.channels)
            precisions = {
                channel: str(reader.channel_precision[channel])
                for channel in channels
            }
            image = reader.get()
            decoded_width, decoded_height = reader.width, reader.height
    except Exception as error:  # pyexr exposes backend-specific exceptions
        errors.append(f"unable to read {path.name}: {error}")
        return {
            "frame": frame,
            "path": str(path.resolve()),
            "finite": False,
            "errors": errors,
            "passed": False,
        }
    if (decoded_width, decoded_height) != (width, height):
        errors.append(
            f"{path.name} is {decoded_width}x{decoded_height}, expected {width}x{height}"
        )
    if channels != ["R", "G", "B"]:
        errors.append(f"{path.name} channels are {channels}, expected RGB")
    if any(value != "FLOAT" for value in precisions.values()):
        errors.append(f"{path.name} is not RGB32: {precisions}")
    if image.shape != (height, width, 3):
        errors.append(
            f"{path.name} array shape is {image.shape}, expected {(height, width, 3)}"
        )
    finite = bool(np.all(np.isfinite(image)))
    if not finite:
        errors.append(f"{path.name} contains non-finite RGB values")
    digest = benchmark.sha256(path)
    return {
        "frame": frame,
        "path": str(path.resolve()),
        "bytes": path.stat().st_size,
        "sha256": digest,
        "resolution": [width, height],
        "width": decoded_width,
        "height": decoded_height,
        "channels": channels,
        "channel_precision": precisions,
        "finite": finite,
        "minimum": float(np.min(image)),
        "maximum": float(np.max(image)),
        "mean": float(np.mean(image, dtype=np.float64)),
        "errors": errors,
        "passed": not errors,
    }


def audit_frame(
    run_root: Path,
    scene_root: Path,
    scene: benchmark.SceneSpec,
    frame: int,
    width: int,
    height: int,
    np,
    pyexr,
    *,
    pilot_camera: Path | None = None,
    pilot: bool,
) -> dict:
    exr = audit_exr(
        scene_root / "frames" / f"frame_{frame}.exr",
        frame,
        width,
        height,
        np,
        pyexr,
    )
    camera = audit_camera(run_root / "camera.json", frame, np, pilot_camera)
    log = audit_log(run_root / "render.log")
    timing = audit_timing(run_root / "timing.log", frame) if pilot else None
    errors = [
        *exr["errors"],
        *camera["errors"],
        *(
            ["render log contains a validation/runtime danger pattern"]
            if not log["passed"]
            else []
        ),
        *([] if timing is None else timing["errors"]),
    ]
    audit = {
        "scene": scene.key,
        "label": scene.label,
        "frame": frame,
        "status": "passed" if not errors else "failed",
        "resolution": [width, height],
        "exr": exr,
        "camera": camera,
        "log": log,
        "timing": timing,
        "errors": errors,
    }
    benchmark.atomic_write_json(run_root / "audit.json", audit)
    if errors:
        raise RuntimeError(
            f"Audit failed for {scene.key}:\n" + "\n".join(errors)
        )
    return audit


def publish_marker(
    run_root: Path,
    identity: dict,
    frame: int,
    elapsed_seconds: float,
    audit: dict,
) -> None:
    marker = {
        **identity,
        "artifact_kind": "tauray-reference-preset-selected-pose",
        "frame": frame,
        "completed_at": datetime.now().astimezone().isoformat(),
        "elapsed_seconds": elapsed_seconds,
        "audit_sha256": benchmark.sha256(run_root / "audit.json"),
        "output_sha256": audit["exr"]["sha256"],
    }
    if audit.get("timing") is not None:
        marker["timing_sha256"] = audit["timing"]["sha256"]
    benchmark.atomic_write_json(
        run_root / ".complete.json",
        marker,
    )


def assemble_scene_audit(
    scene_root: Path,
    scene: benchmark.SceneSpec,
    width: int,
    height: int,
    run_audits: Sequence[dict],
) -> dict:
    errors = []
    if [audit.get("frame") for audit in run_audits] != list(REFERENCE_FRAMES):
        errors.append("run audits do not match the frozen selected-frame order")
    expected_names = {f"frame_{frame}.exr" for frame in REFERENCE_FRAMES}
    actual_names = {
        path.name for path in (scene_root / "frames").glob("frame_*.exr")
    }
    if actual_names != expected_names:
        errors.append(
            "selected-frame set mismatch: missing={} extra={}".format(
                sorted(expected_names - actual_names),
                sorted(actual_names - expected_names),
            )
        )
    exr_entries = [audit["exr"] for audit in run_audits]
    camera_entries = [audit["camera"] for audit in run_audits]
    log_entries = [audit["log"] for audit in run_audits]
    target_views = [entry.get("target_view", []) for entry in camera_entries]
    unique_target_view_count = len(
        {tuple(view) for view in target_views if len(view) == 16}
    )
    if unique_target_view_count != REFERENCE_FRAME_COUNT:
        errors.append(
            f"selected camera set has {unique_target_view_count} unique poses, "
            f"expected {REFERENCE_FRAME_COUNT}"
        )
    aggregate = hashlib.sha256()
    for entry in exr_entries:
        digest = entry.get("sha256", "")
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            errors.append(f"invalid EXR digest for F{entry.get('frame')}")
            continue
        aggregate.update(Path(entry["path"]).name.encode("utf-8"))
        aggregate.update(b"\0")
        aggregate.update(bytes.fromhex(digest))
    errors.extend(
        f"F{audit.get('frame')}: {error}"
        for audit in run_audits
        for error in audit.get("errors", [])
    )
    pilot_matches = [
        entry.get("matches_pilot_target_view_exactly")
        for entry in camera_entries
    ]
    payload = {
        "scene": scene.key,
        "label": scene.label,
        "status": "passed" if not errors else "failed",
        "resolution": [width, height],
        "selected_frames": list(REFERENCE_FRAMES),
        "run_count": len(run_audits),
        "runs": list(run_audits),
        "exr": {
            "expected_frame_numbers": list(REFERENCE_FRAMES),
            "frame_count": len(exr_entries),
            "resolution": [width, height],
            "required_channels": ["R", "G", "B"],
            "required_pixel_type": "FLOAT (32-bit)",
            "all_finite": all(entry.get("finite") is True for entry in exr_entries),
            "total_bytes": sum(entry.get("bytes", 0) for entry in exr_entries),
            "sequence_sha256": aggregate.hexdigest(),
            "minimum": min((entry["minimum"] for entry in exr_entries), default=None),
            "maximum": max((entry["maximum"] for entry in exr_entries), default=None),
            "frames": exr_entries,
            "passed": all(entry.get("passed") is True for entry in exr_entries),
        },
        "camera": {
            "selected_frames": list(REFERENCE_FRAMES),
            "target_views": target_views,
            "unique_target_view_count": unique_target_view_count,
            "all_views_finite": all(
                entry.get("all_views_finite") is True for entry in camera_entries
            ),
            "matches_pilot_target_views_exactly": (
                None if all(value is None for value in pilot_matches)
                else all(value is True for value in pilot_matches)
            ),
            "runs": camera_entries,
            "passed": all(entry.get("passed") is True for entry in camera_entries),
        },
        "log": {
            "runs": log_entries,
            "passed": all(entry.get("passed") is True for entry in log_entries),
        },
        "errors": errors,
    }
    benchmark.atomic_write_json(scene_root / "audit.json", payload)
    if errors:
        raise RuntimeError(
            f"Aggregate audit failed for {scene.key}:\n" + "\n".join(errors)
        )
    return payload


def rebuild_command_log(gt_root: Path, scenes, *, pilot: bool) -> Path:
    if pilot:
        path = gt_root / "pilot" / "commands-pilot.txt"
    else:
        path = benchmark.DEFAULT_OUTPUT_ROOT / "commands-reference-gt.txt"
    roots = [
        frame_run_root(
            gt_root / ("pilot" if pilot else "scenes") / scene.key,
            frame,
        )
        for scene in scenes
        for frame in REFERENCE_FRAMES
    ]
    commands = [
        (root / "command.txt").read_text(encoding="utf-8").strip()
        for root in roots
        if (root / "command.txt").is_file()
    ]
    atomic_write_text(path, "\n".join(commands) + "\n")
    return path


def selected_frame_exposure(scene, gt_root: Path, np, pyexr) -> float:
    luminances = []
    paths = []
    for method in benchmark.METHODS:
        for frame in benchmark.SELECTED_FRAMES:
            paths.append(
                benchmark.DEFAULT_OUTPUT_ROOT
                / "scenes"
                / scene.key
                / "images"
                / method.key
                / f"seed-{benchmark.PRIMARY_SEED}"
                / f"frame_{frame}.exr"
            )
    for frame in benchmark.SELECTED_FRAMES:
        paths.append(gt_root / "pilot" / scene.key / "frames" / f"frame_{frame}.exr")
    for path in paths:
        rgb = benchmark.read_rgb(path, np, pyexr)
        luminance = sum(
            rgb[..., channel] * benchmark.LUMINANCE[channel]
            for channel in range(3)
        )
        finite = luminance[(luminance > 1e-6) & np.isfinite(luminance)]
        if finite.size:
            luminances.append(finite[:: max(1, finite.size // 100000)])
    pooled = np.concatenate(luminances)
    return float(
        np.clip(0.18 / max(float(np.median(pooled)), 1e-6), 0.05, 20.0)
    )


def make_pilot_sheet(gt_root: Path, scenes, exposures, np, pyexr, Image, ImageDraw, ImageFont) -> Path:
    tile_width = 320
    label_width = 170
    title_height = 58
    row_label_height = 36
    tile_heights = {
        scene.key: round(scene.height * tile_width / scene.width)
        for scene in scenes
    }
    canvas_height = title_height + sum(
        row_label_height + tile_heights[scene.key] for scene in scenes
    )
    canvas = Image.new(
        "RGB",
        (label_width + tile_width * len(benchmark.SELECTED_FRAMES), canvas_height),
        (20, 23, 29),
    )
    draw = ImageDraw.Draw(canvas)
    title_font = benchmark.font(ImageFont, 23)
    label_font = benchmark.font(ImageFont, 16)
    draw.text(
        (14, 14),
        "Tauray reference preset GT pilot · F0/F30/F59 · per-scene shared exposure",
        font=title_font,
        fill=(242, 244, 248),
    )
    y = title_height
    for scene in scenes:
        height = tile_heights[scene.key]
        draw.text(
            (10, y + 8),
            f"{scene.label} · exp {exposures[scene.key]:.6g}",
            font=label_font,
            fill=(235, 238, 244),
        )
        for column, frame in enumerate(benchmark.SELECTED_FRAMES):
            x = label_width + column * tile_width
            draw.text(
                (x + 8, y + 8),
                f"F{frame}",
                font=label_font,
                fill=(235, 238, 244),
            )
            rgb = benchmark.read_rgb(
                gt_root / "pilot" / scene.key / "frames" / f"frame_{frame}.exr",
                np,
                pyexr,
            )
            tile = Image.fromarray(
                benchmark.display_map(rgb, exposures[scene.key], np), "RGB"
            ).resize((tile_width, height), Image.Resampling.LANCZOS)
            canvas.paste(tile, (x, y + row_label_height))
        y += row_label_height + height
    path = gt_root / "pilot" / "reference-contact-sheet.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)
    return path


def pilot_estimate(gt_root: Path, scenes, audits) -> dict:
    rows = []
    for scene, audit in zip(scenes, audits):
        run_audits = audit.get("runs", [])
        if [entry.get("frame") for entry in run_audits] != list(REFERENCE_FRAMES):
            raise RuntimeError(f"Pilot run set is incomplete for {scene.key}")
        gpu_ms = [entry["timing"]["gpu_ms"] for entry in run_audits]
        wall_seconds = [entry["elapsed_seconds"] for entry in run_audits]
        if any(
            value is None or not math.isfinite(value) or value <= 0
            for value in gpu_ms
        ):
            raise RuntimeError(f"Pilot timing is invalid for {scene.key}")
        pilot_width, pilot_height = PILOT_SIZES[scene.key]
        pixel_scale = (scene.width * scene.height) / (pilot_width * pilot_height)
        gpu_sum_ms = math.fsum(gpu_ms)
        gpu_mean_ms = statistics.fmean(gpu_ms)
        pilot_wall_seconds = math.fsum(wall_seconds)
        estimated_gpu_seconds = gpu_sum_ms * pixel_scale / 1000.0
        # Keep measured process/scene-loading overhead fixed and scale only the
        # measured GPU render work by pixel count.
        estimated_wall_seconds = (
            pilot_wall_seconds + (gpu_sum_ms / 1000.0) * (pixel_scale - 1.0)
        )
        estimated_bytes = round(audit["exr"]["total_bytes"] * pixel_scale)
        rows.append(
            {
                "scene": scene.key,
                "selected_frames": list(REFERENCE_FRAMES),
                "independent_process_count": REFERENCE_FRAME_COUNT,
                "pilot_resolution": [pilot_width, pilot_height],
                "formal_resolution": [scene.width, scene.height],
                "pilot_gpu_median_ms": statistics.median(gpu_ms),
                "pilot_gpu_mean_ms": gpu_mean_ms,
                "pilot_gpu_sum_ms": gpu_sum_ms,
                "pilot_wall_seconds": pilot_wall_seconds,
                "pixel_scale": pixel_scale,
                "estimated_formal_gpu_seconds_linear_pixel_scaling": estimated_gpu_seconds,
                "estimated_formal_render_seconds": estimated_wall_seconds,
                "pilot_total_bytes": audit["exr"]["total_bytes"],
                "estimated_formal_bytes_linear_pixel_scaling": estimated_bytes,
            }
        )
    return {
        "status": "passed",
        "method": (
            "three independent low-resolution processes per scene for only "
            "F0/F30/F59. Formal wall time keeps measured process/loading "
            "overhead fixed and scales the three DEVICE 0 spans by pixel "
            "count; storage scales the three PIZ files by pixel count. These "
            "are planning estimates, not nine-method benchmark measurements"
        ),
        "selected_frames": list(REFERENCE_FRAMES),
        "total_independent_processes": REFERENCE_TOTAL_FRAME_COUNT,
        "scenes": rows,
        "estimated_total_render_seconds": sum(
            row["estimated_formal_render_seconds"]
            for row in rows
        ),
        "estimated_total_gpu_seconds_linear_pixel_scaling": sum(
            row["estimated_formal_gpu_seconds_linear_pixel_scaling"]
            for row in rows
        ),
        "estimated_total_bytes": sum(
            row["estimated_formal_bytes_linear_pixel_scaling"] for row in rows
        ),
    }


def protocol_payload() -> dict:
    return {
        "preset": "reference",
        "preset_path": str(REFERENCE_PRESET.resolve()),
        "preset_sha256": benchmark.sha256(REFERENCE_PRESET),
        "preset_parameters": parse_preset(REFERENCE_PRESET),
        "preset_merge_order": (
            "--preset=reference is argv[1]. Later arguments freeze the shared "
            "experiment, scene, material/light-sampling, camera, validation, "
            "batching, and output controls used by this comparison. The "
            "authoritative preset renderer, spp, depth, film, sampler, "
            "triangle-light mode, tonemap, and filetype are never overridden."
        ),
        "shared_experiment_overrides": {
            "samples-per-pass": REFERENCE_SAMPLES_PER_PASS,
            "film-radius": 0.5,
            "bounce-mode": "material",
            "multiple-importance-sampling": "power",
            "sample-point-lights": 1,
            "sample-directional-lights": 1,
            "sample-emissive-triangles": 1,
            "sample-envmap": 1,
            "indirect-clamping": 0,
            "regularization": 0,
            "force-double-sided": "on",
        },
        "selected_frames": list(REFERENCE_FRAMES),
        "animation_frame_count": benchmark.FRAME_COUNT,
        "rendered_frame_count_per_scene": REFERENCE_FRAME_COUNT,
        "total_output_frame_count": REFERENCE_TOTAL_FRAME_COUNT,
        "independent_process_count": REFERENCE_TOTAL_FRAME_COUNT,
        "pose_process_arguments": {
            "frames": "f+1",
            "skip-frames": "f",
            "rendered_outputs_per_process": 1,
        },
        "framerate": benchmark.FRAMERATE,
        "animation": benchmark.ANIMATION_NAME,
        "camera": "Camera",
        "warmup_frames": 0,
        "accumulation": "off",
        "samples_per_pass_override": REFERENCE_SAMPLES_PER_PASS,
        "per_frame_independence": (
            "Each selected pose launches a fresh Tauray process with "
            "--frames=f+1 and --skip-frames=f. Frames before f advance only "
            "the scene/camera animation and never call render(). The sole "
            "target render therefore starts with a newly constructed path "
            "tracer and sample counter zero. No radiance or renderer state is "
            "shared between poses; the fixed seed and [0, S) sample-index "
            "range are deliberately reused at all three camera poses."
        ),
        "sample_counter": {
            "new_renderer_process_per_selected_pose": True,
            "starts_at_zero_per_selected_pose": True,
            "samples_per_pose": int(
                parse_preset(REFERENCE_PRESET)["samples-per-pixel"]
            ),
            "sample_range_per_selected_pose": "[0, S)",
            "same_seed_and_sample_index_pattern_reused_across_poses": True,
            "cross_pose_radiance_accumulation": False,
        },
        "rng_seed": REFERENCE_SEED,
        "seed_derivation": {
            "label": SEED_DERIVATION_LABEL,
            "sha256": SEED_DERIVATION_SHA256,
            "rule": "little-endian first uint32 AND 0x7fffffff",
            "nonoverlapping_test_seeds": list(benchmark.IMAGE_SEEDS),
            "superseded_seed": 1299151325,
            "selection_note": (
                "The initial frozen seed 1299151325 deterministically produced "
                "one RGB NaN pixel in the full-resolution Bathroom2 F0 "
                "reference render. Before publishing any reference batch, a "
                "new seed was derived from the versioned v2 label and verified "
                "finite on that exact pose. Pilot and all 12 formal images are "
                "then rerendered uniformly with the v2 seed; no pixel repair, "
                "clamping, or mixed-seed output is used."
            ),
        },
        "format": "linear RGB32 EXR",
        "compression": "PIZ lossless",
        "validation": "on",
        "test_timing_inclusion": False,
        "cross_seed_variance_inclusion": False,
    }


def render_batch(
    tauray: Path,
    gt_root: Path,
    scenes,
    np,
    pyexr,
    *,
    pilot: bool,
    force: bool,
    heartbeat_seconds: float,
) -> list[dict]:
    audits = []
    for scene in scenes:
        width, height = PILOT_SIZES[scene.key] if pilot else (scene.width, scene.height)
        scene_root = (
            gt_root / "pilot" / scene.key
            if pilot
            else gt_root / "scenes" / scene.key
        )
        scene_root.mkdir(parents=True, exist_ok=True)
        (scene_root / "frames").mkdir(parents=True, exist_ok=True)
        assert_scoped_root(scene_root, gt_root)
        # Remove outputs from the superseded 60-frame protocol, but never
        # touch the three selected outputs unless their own run is rerendered.
        for path in (scene_root / "frames").glob("frame_*.exr"):
            match = re.fullmatch(r"frame_(\d+)\.exr", path.name)
            if match and int(match.group(1)) not in REFERENCE_FRAMES:
                path.unlink()
        for obsolete in (
            scene_root / "camera.json",
            scene_root / "timing.log",
            scene_root / "render.log",
            scene_root / "command.txt",
            scene_root / ".complete.json",
        ):
            obsolete.unlink(missing_ok=True)

        run_audits = []
        for frame in REFERENCE_FRAMES:
            run_root = frame_run_root(scene_root, frame)
            arguments = reference_arguments(
                scene,
                scene_root,
                run_root,
                width,
                height,
                frame,
                pilot=pilot,
            )
            identity = renderer_identity(tauray, scene, arguments)
            if not force and frame_complete(
                run_root, scene_root, frame, identity
            ):
                print(
                    f"[skip] {'pilot' if pilot else 'formal'} reference "
                    f"{scene.key} / F{frame}",
                    flush=True,
                )
                run_audits.append(
                    json.loads(
                        (run_root / "audit.json").read_text(encoding="utf-8")
                    )
                )
                continue
            run_root.mkdir(parents=True, exist_ok=True)
            clear_generated_frame(run_root, scene_root, gt_root, frame)
            elapsed = invoke(
                tauray,
                arguments,
                run_root,
                f"{'pilot' if pilot else 'formal'} reference / "
                f"{scene.key} / F{frame}",
                heartbeat_seconds,
            )
            pilot_camera = (
                None
                if pilot
                else frame_run_root(gt_root / "pilot" / scene.key, frame)
                / "camera.json"
            )
            audit = audit_frame(
                run_root,
                scene_root,
                scene,
                frame,
                width,
                height,
                np,
                pyexr,
                pilot_camera=pilot_camera,
                pilot=pilot,
            )
            audit["elapsed_seconds"] = elapsed
            benchmark.atomic_write_json(run_root / "audit.json", audit)
            publish_marker(run_root, identity, frame, elapsed, audit)
            run_audits.append(audit)
        audits.append(
            assemble_scene_audit(
                scene_root, scene, width, height, run_audits
            )
        )
    rebuild_command_log(gt_root, scenes, pilot=pilot)
    return audits


def require_frozen_scenes(scenes, phase: str) -> None:
    if tuple(scenes) != benchmark.SCENES:
        raise RuntimeError(
            f"Reference GT {phase} requires the frozen four-scene set"
        )


def validate_pilot_aggregate(
    tauray: Path, gt_root: Path, scenes
) -> dict:
    require_frozen_scenes(scenes, "formal render")
    aggregate_path = gt_root / "pilot" / "audit.json"
    estimate_path = gt_root / "pilot" / "estimate.json"
    if not aggregate_path.is_file() or not estimate_path.is_file():
        raise RuntimeError("Formal GT requires a completed low-resolution pilot")
    try:
        aggregate = json.loads(aggregate_path.read_text(encoding="utf-8"))
        estimate = json.loads(estimate_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise RuntimeError("Unable to decode the pilot aggregate") from error
    expected_order = [scene.key for scene in scenes]
    entries = aggregate.get("scenes", [])
    summary = aggregate.get("summary", {})
    if (
        aggregate.get("status") != "passed"
        or aggregate.get("scene_order") != expected_order
        or aggregate.get("protocol") != protocol_payload()
        or aggregate.get("estimate_sha256") != benchmark.sha256(estimate_path)
        or estimate.get("status") != "passed"
        or summary.get("frame_count") != REFERENCE_TOTAL_FRAME_COUNT
        or summary.get("independent_process_count")
        != REFERENCE_TOTAL_FRAME_COUNT
        or len(entries) != len(scenes)
        or [entry.get("scene") for entry in entries] != expected_order
    ):
        raise RuntimeError("Pilot aggregate does not match the frozen GT protocol")
    for scene, aggregate_entry in zip(scenes, entries):
        scene_root = gt_root / "pilot" / scene.key
        width, height = PILOT_SIZES[scene.key]
        current_runs = []
        for frame in REFERENCE_FRAMES:
            run_root = frame_run_root(scene_root, frame)
            arguments = reference_arguments(
                scene,
                scene_root,
                run_root,
                width,
                height,
                frame,
                pilot=True,
            )
            identity = renderer_identity(tauray, scene, arguments)
            if not frame_complete(run_root, scene_root, frame, identity):
                raise RuntimeError(
                    "Pilot selected-pose run failed marker/audit/hash "
                    f"validation: {scene.key}/F{frame}"
                )
            current_runs.append(
                json.loads(
                    (run_root / "audit.json").read_text(encoding="utf-8")
                )
            )
        scene_audit = json.loads(
            (scene_root / "audit.json").read_text(encoding="utf-8")
        )
        if (
            aggregate_entry != scene_audit
            or scene_audit.get("runs") != current_runs
        ):
            raise RuntimeError(
                f"Pilot aggregate embeds stale scene audit: {scene.key}"
            )
    return aggregate


def run_pilot(tauray, gt_root, scenes, dependencies, force, heartbeat_seconds) -> None:
    require_frozen_scenes(scenes, "pilot")
    np, pyexr, Image, ImageDraw, ImageFont = dependencies
    audits = render_batch(
        tauray,
        gt_root,
        scenes,
        np,
        pyexr,
        pilot=True,
        force=force,
        heartbeat_seconds=heartbeat_seconds,
    )
    exposures = {
        scene.key: selected_frame_exposure(scene, gt_root, np, pyexr)
        for scene in scenes
    }
    sheet = make_pilot_sheet(
        gt_root,
        scenes,
        exposures,
        np,
        pyexr,
        Image,
        ImageDraw,
        ImageFont,
    )
    estimate = pilot_estimate(gt_root, scenes, audits)
    estimate["shared_display_exposure_with_nine_methods_and_pilot_gt"] = exposures
    estimate["contact_sheet"] = {
        "path": str(sheet.resolve()),
        "sha256": benchmark.sha256(sheet),
    }
    benchmark.atomic_write_json(gt_root / "pilot" / "estimate.json", estimate)
    benchmark.atomic_write_json(
        gt_root / "pilot" / "audit.json",
        {
            "status": "passed",
            "generated_at": datetime.now().astimezone().isoformat(),
            "protocol": protocol_payload(),
            "scene_order": [scene.key for scene in scenes],
            "scenes": audits,
            "summary": {
                "scene_count": len(audits),
                "selected_frame_count_per_scene": REFERENCE_FRAME_COUNT,
                "independent_process_count": REFERENCE_TOTAL_FRAME_COUNT,
                "frame_count": sum(
                    audit["exr"]["frame_count"] for audit in audits
                ),
                "all_rgb32": all(audit["exr"]["passed"] for audit in audits),
                "all_finite": all(
                    audit["exr"]["all_finite"] for audit in audits
                ),
                "all_logs_without_danger_matches": all(
                    audit["log"]["passed"] for audit in audits
                ),
            },
            "estimate_sha256": benchmark.sha256(gt_root / "pilot" / "estimate.json"),
        },
    )
    print(
        "Pilot estimate: {:.2f} h, {:.2f} GiB".format(
            estimate["estimated_total_render_seconds"] / 3600.0,
            estimate["estimated_total_bytes"] / (1024**3),
        ),
        flush=True,
    )


def assemble_formal_audit(tauray: Path, gt_root: Path, scenes) -> dict:
    require_frozen_scenes(scenes, "formal audit")
    audits = []
    for scene in scenes:
        scene_root = gt_root / "scenes" / scene.key
        run_audits = []
        for frame in REFERENCE_FRAMES:
            run_root = frame_run_root(scene_root, frame)
            arguments = reference_arguments(
                scene,
                scene_root,
                run_root,
                scene.width,
                scene.height,
                frame,
                pilot=False,
            )
            if not frame_complete(
                run_root,
                scene_root,
                frame,
                renderer_identity(tauray, scene, arguments),
            ):
                raise RuntimeError(
                    "Formal selected-pose run failed marker/audit/hash "
                    f"validation: {scene.key}/F{frame}"
                )
            run_audits.append(
                json.loads(
                    (run_root / "audit.json").read_text(encoding="utf-8")
                )
            )
        audits.append(
            assemble_scene_audit(
                scene_root,
                scene,
                scene.width,
                scene.height,
                run_audits,
            )
        )
    if any(audit.get("status") != "passed" for audit in audits):
        raise RuntimeError("At least one formal reference scene audit failed")
    payload = {
        "status": "passed",
        "generated_at": datetime.now().astimezone().isoformat(),
        "protocol": protocol_payload(),
        "scene_order": [scene.key for scene in scenes],
        "scenes": audits,
        "summary": {
            "scene_count": len(audits),
            "selected_frame_count_per_scene": REFERENCE_FRAME_COUNT,
            "independent_process_count": REFERENCE_TOTAL_FRAME_COUNT,
            "frame_count": sum(audit["exr"]["frame_count"] for audit in audits),
            "total_bytes": sum(audit["exr"]["total_bytes"] for audit in audits),
            "all_rgb32": all(audit["exr"]["passed"] for audit in audits),
            "all_finite": all(audit["exr"]["all_finite"] for audit in audits),
            "all_selected_camera_poses_different": all(
                audit["camera"]["unique_target_view_count"]
                == REFERENCE_FRAME_COUNT
                for audit in audits
            ),
            "all_camera_target_views_match_pilot": all(
                audit["camera"]["matches_pilot_target_views_exactly"]
                for audit in audits
            ),
            "all_logs_without_vuid_or_error": all(
                audit["log"]["passed"] for audit in audits
            ),
            "all_logs_without_danger_matches": all(
                audit["log"]["passed"] for audit in audits
            ),
        },
    }
    benchmark.atomic_write_json(gt_root / "audit.json", payload)
    return payload


def run_formal(tauray, gt_root, scenes, dependencies, force, heartbeat_seconds) -> dict:
    require_frozen_scenes(scenes, "formal render")
    validate_pilot_aggregate(tauray, gt_root, scenes)
    np, pyexr, _, _, _ = dependencies
    render_batch(
        tauray,
        gt_root,
        scenes,
        np,
        pyexr,
        pilot=False,
        force=force,
        heartbeat_seconds=heartbeat_seconds,
    )
    return assemble_formal_audit(tauray, gt_root, scenes)


def git_ancestor(commit: str) -> bool:
    return (
        subprocess.run(
            [
                "git",
                "-c",
                f"safe.directory={benchmark.REPO_ROOT.as_posix()}",
                "merge-base",
                "--is-ancestor",
                commit,
                "HEAD",
            ],
            cwd=benchmark.REPO_ROOT,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ).returncode
        == 0
    )


def pre_integration_provenance_path(gt_root: Path) -> Path:
    return gt_root / PRE_INTEGRATION_PROVENANCE_NAME


def is_display_artifact(path: Path) -> bool:
    root = benchmark.DEFAULT_OUTPUT_ROOT.resolve()
    resolved = path.resolve()
    if resolved == (root / "REPORT.zh-CN.md").resolve():
        return True
    analysis = (root / "analysis").resolve()
    return (
        resolved.parent == analysis
        and (
            resolved.name == "comparison-manifest.json"
            or (
                resolved.name.startswith("comparison-")
                and resolved.suffix.lower() == ".png"
            )
        )
    )


def validate_nine_method_provenance(
    payload: dict, *, check_display_artifacts: bool
) -> None:
    expected_methods = [method.key for method in benchmark.METHODS]
    methods = payload.get("methods", [])
    if [entry.get("key") for entry in methods] != expected_methods:
        raise RuntimeError("Pre-integration provenance method order mismatch")
    expected_arguments = {
        method.key: list(method.arguments) for method in benchmark.METHODS
    }
    if any(
        entry.get("arguments") != expected_arguments[entry["key"]]
        for entry in methods
    ):
        raise RuntimeError("Pre-integration provenance method arguments mismatch")
    protocol = payload.get("protocol", {})
    if protocol.get("image_seeds") != list(benchmark.IMAGE_SEEDS):
        raise RuntimeError("Pre-integration provenance seed set mismatch")
    tauray = payload.get("tauray", {})
    if (
        tauray.get("sha256") != benchmark.sha256(benchmark.DEFAULT_TAURAY)
        or tauray.get("base_commit")
        != "345175adb4985e000817335241c5292875f7bb4e"
    ):
        raise RuntimeError("Pre-integration provenance renderer/base mismatch")
    if (
        payload.get("reference_gt") is not None
        or payload.get("reference_estimate") is not None
    ):
        raise RuntimeError("Baseline provenance already contains reference GT")
    marker_counts = payload.get("completion_markers", {})
    count = marker_counts.get(
        "count", marker_counts.get("nine_method_count")
    )
    expected_count = marker_counts.get(
        "expected", marker_counts.get("nine_method_expected")
    )
    if count != 436 or expected_count != 436:
        raise RuntimeError("Pre-integration provenance marker count mismatch")
    if payload.get("source", {}).get("shader_tree_sha256") != benchmark.tree_sha256(
        str((benchmark.REPO_ROOT / "shader").resolve())
    ):
        raise RuntimeError("Pre-integration provenance shader tree mismatch")

    expected_scenes = {scene.key: scene for scene in benchmark.SCENES}
    source_scenes = payload.get("scenes", [])
    if [entry.get("key") for entry in source_scenes] != list(expected_scenes):
        raise RuntimeError("Pre-integration provenance scene order mismatch")
    for entry in source_scenes:
        scene = expected_scenes[entry["key"]]
        if (
            entry.get("sha256") != benchmark.sha256(scene.scene_path)
            or entry.get("buffer_sha256")
            != benchmark.sha256(scene.scene_path.with_name("scene.bin"))
        ):
            raise RuntimeError(
                f"Pre-integration scene hash mismatch: {scene.key}"
            )

    command_entries = payload.get("command_logs", [])
    expected_command_paths = {
        (benchmark.DEFAULT_OUTPUT_ROOT / name).resolve()
        for name in (
            "commands-smoke.txt",
            "commands-geometry.txt",
            "commands-images.txt",
            "commands-timing.txt",
        )
    }
    if {Path(entry["path"]).resolve() for entry in command_entries} != (
        expected_command_paths
    ):
        raise RuntimeError(
            "Pre-integration provenance command-log path set mismatch"
        )
    for entry in command_entries:
        path = Path(entry["path"])
        if not path.is_file() or benchmark.sha256(path) != entry.get("sha256"):
            raise RuntimeError(
                f"Pre-integration command-log hash mismatch: {path}"
            )
    artifacts = payload.get("result_artifacts", [])
    expected_artifact_paths = {
        path.resolve()
        for path in (
            benchmark.DEFAULT_OUTPUT_ROOT / "REPORT.zh-CN.md",
            benchmark.DEFAULT_OUTPUT_ROOT / "gpu-timing-summary.csv",
            benchmark.DEFAULT_OUTPUT_ROOT / "gpu-timing-per-repeat.csv",
            benchmark.DEFAULT_OUTPUT_ROOT / "gpu-timing-samples.csv",
            benchmark.DEFAULT_OUTPUT_ROOT / "variance-summary.csv",
            benchmark.DEFAULT_OUTPUT_ROOT / "variance-per-frame.csv",
            benchmark.DEFAULT_OUTPUT_ROOT / "direct-explicit-difference.csv",
            *(
                benchmark.DEFAULT_OUTPUT_ROOT
                / "analysis"
                / f"comparison-{scene.key}.png"
                for scene in benchmark.SCENES
            ),
            *(
                benchmark.DEFAULT_OUTPUT_ROOT
                / "analysis"
                / f"variance-{scene.key}.png"
                for scene in benchmark.SCENES
            ),
        )
    }
    if {Path(entry["path"]).resolve() for entry in artifacts} != (
        expected_artifact_paths
    ):
        raise RuntimeError(
            "Pre-integration provenance result-artifact path set mismatch"
        )
    for entry in artifacts:
        path = Path(entry["path"])
        if not check_display_artifacts and is_display_artifact(path):
            continue
        if not path.is_file() or benchmark.sha256(path) != entry.get("sha256"):
            raise RuntimeError(
                f"Pre-integration result-artifact hash mismatch: {path}"
            )


def ensure_pre_integration_provenance_snapshot(gt_root: Path) -> dict:
    source_path = benchmark.DEFAULT_OUTPUT_ROOT / "provenance.json"
    snapshot_path = pre_integration_provenance_path(gt_root)
    if snapshot_path.is_file():
        payload = json.loads(snapshot_path.read_text(encoding="utf-8"))
        validate_nine_method_provenance(
            payload, check_display_artifacts=False
        )
        snapshot_hash = benchmark.sha256(snapshot_path)
        if snapshot_hash != EXPECTED_NINE_METHOD_PROVENANCE_SHA256:
            raise RuntimeError(
                "Pre-integration provenance snapshot hash differs from the "
                "frozen nine-method baseline"
            )
        current_reference_path = gt_root / "provenance.json"
        if current_reference_path.is_file():
            current_reference = json.loads(
                current_reference_path.read_text(encoding="utf-8")
            )
            recorded = current_reference.get("nine_method_baseline", {})
            if recorded.get("sha256") != snapshot_hash:
                raise RuntimeError(
                    "Existing GT provenance does not bind the baseline snapshot"
                )
            if not source_path.is_file():
                raise RuntimeError("Missing root provenance after GT integration")
            current_root = json.loads(source_path.read_text(encoding="utf-8"))
            if benchmark.sha256(source_path) != snapshot_hash:
                root_reference = current_root.get("reference_estimate", {})
                root_baseline = root_reference.get(
                    "pre_integration_nine_method_provenance", {}
                )
                root_reference_provenance = root_reference.get(
                    "provenance", {}
                )
                if (
                    root_baseline.get("sha256") != snapshot_hash
                    or root_reference_provenance.get("sha256")
                    != benchmark.sha256(current_reference_path)
                ):
                    raise RuntimeError(
                        "Integrated root provenance does not bind the GT and "
                        "nine-method baseline provenances"
                    )
        elif source_path.is_file():
            current_root = json.loads(source_path.read_text(encoding="utf-8"))
            if (
                current_root.get("reference_gt") is not None
                or current_root.get("reference_estimate") is not None
            ):
                raise RuntimeError(
                    "Root provenance claims GT integration without matching "
                    "reference provenance"
                )
    else:
        if not source_path.is_file():
            raise RuntimeError(
                f"Missing nine-method provenance before GT integration: {source_path}"
            )
        source_text = source_path.read_text(encoding="utf-8")
        if benchmark.sha256(source_path) != (
            EXPECTED_NINE_METHOD_PROVENANCE_SHA256
        ):
            raise RuntimeError(
                "Root provenance differs from the frozen nine-method "
                "pre-integration baseline"
            )
        payload = json.loads(source_text)
        validate_nine_method_provenance(payload, check_display_artifacts=True)
        atomic_write_text(snapshot_path, source_text)
        if benchmark.sha256(snapshot_path) != benchmark.sha256(source_path):
            raise RuntimeError("Pre-integration provenance snapshot copy mismatch")
        snapshot_hash = benchmark.sha256(snapshot_path)
    return {
        "path": str(snapshot_path.resolve()),
        "sha256": snapshot_hash,
        "generated_at": payload.get("generated_at"),
        "head": payload.get("tauray", {}).get("head"),
        "result_artifact_count": len(payload.get("result_artifacts", [])),
        "completion_markers": payload.get("completion_markers"),
    }


def write_reference_provenance(
    tauray: Path,
    gt_root: Path,
    scenes,
    audit: dict,
    nine_method_baseline: dict,
) -> None:
    dirty_diff = benchmark.run_text(["git", "diff", "--binary", "HEAD"])
    dirty_patch = gt_root / "provenance-dirty.patch"
    if dirty_diff and not dirty_diff.startswith("unavailable:"):
        atomic_write_text(dirty_patch, dirty_diff + "\n")
    else:
        dirty_patch.unlink(missing_ok=True)
    command_logs = [
        benchmark.DEFAULT_OUTPUT_ROOT / "commands-reference-gt.txt",
        gt_root / "pilot" / "commands-pilot.txt",
    ]
    result_artifacts = [
        gt_root / "audit.json",
        gt_root / "pilot" / "audit.json",
        gt_root / "pilot" / "estimate.json",
        gt_root / "pilot" / "reference-contact-sheet.png",
        *command_logs,
        *[
            path
            for scene in scenes
            for scene_root in (
                gt_root / "pilot" / scene.key,
                gt_root / "scenes" / scene.key,
            )
            for path in (scene_root / "audit.json",)
        ],
        *[
            path
            for scene in scenes
            for scene_root in (
                gt_root / "pilot" / scene.key,
                gt_root / "scenes" / scene.key,
            )
            for frame in REFERENCE_FRAMES
            for run_root in (frame_run_root(scene_root, frame),)
            for path in (
                run_root / ".complete.json",
                run_root / "audit.json",
                run_root / "camera.json",
                run_root / "render.log",
                run_root / "command.txt",
                run_root / "timing.log",
            )
        ],
    ]
    raw_runs = []
    for phase in ("pilot", "formal"):
        for scene in scenes:
            root = (
                gt_root / "pilot" / scene.key
                if phase == "pilot"
                else gt_root / "scenes" / scene.key
            )
            scene_audit_path = root / "audit.json"
            scene_audit = json.loads(
                scene_audit_path.read_text(encoding="utf-8")
            )
            by_frame = {
                run["frame"]: run for run in scene_audit["runs"]
            }
            for frame in REFERENCE_FRAMES:
                run = by_frame[frame]
                run_root = frame_run_root(root, frame)
                raw_runs.append(
                    {
                        "phase": phase,
                        "scene": scene.key,
                        "target_frame": frame,
                        "run_root": str(run_root.resolve()),
                        "output_path": run["exr"]["path"],
                        "output_sha256": run["exr"]["sha256"],
                        "output_bytes": run["exr"]["bytes"],
                        "audit_path": str(
                            (run_root / "audit.json").resolve()
                        ),
                        "audit_sha256": benchmark.sha256(
                            run_root / "audit.json"
                        ),
                        "frame_count": 1,
                    }
                )
    pilot_marker_paths = [
        frame_run_root(gt_root / "pilot" / scene.key, frame)
        / ".complete.json"
        for scene in scenes
        for frame in REFERENCE_FRAMES
    ]
    formal_marker_paths = [
        frame_run_root(gt_root / "scenes" / scene.key, frame)
        / ".complete.json"
        for scene in scenes
        for frame in REFERENCE_FRAMES
    ]
    pilot_marker_count = sum(path.is_file() for path in pilot_marker_paths)
    formal_marker_count = sum(path.is_file() for path in formal_marker_paths)
    actual_pilot_markers = set(
        (gt_root / "pilot").rglob("*.complete.json")
    )
    actual_formal_markers = set(
        (gt_root / "scenes").rglob("*.complete.json")
    )
    if (
        pilot_marker_count != REFERENCE_TOTAL_FRAME_COUNT
        or formal_marker_count != REFERENCE_TOTAL_FRAME_COUNT
        or len(raw_runs) != REFERENCE_TOTAL_FRAME_COUNT * 2
        or actual_pilot_markers != set(pilot_marker_paths)
        or actual_formal_markers != set(formal_marker_paths)
    ):
        raise RuntimeError(
            "Reference provenance requires exactly 12 pilot and 12 formal "
            "selected-pose runs"
        )
    payload = {
        "status": "passed",
        "generated_at": datetime.now().astimezone().isoformat(),
        "batch": "Tauray bundled reference preset selected-pose estimate",
        "batch_relationship": (
            "independent append to the frozen nine-method formal image batch; "
            "excluded from nine-method timing, cross-seed variance, and "
            "direct/explicit summaries"
        ),
        "nine_method_baseline": nine_method_baseline,
        "protocol": protocol_payload(),
        "tauray": {
            "path": str(tauray.resolve()),
            "sha256": benchmark.sha256(tauray),
            "repo": str(benchmark.REPO_ROOT),
            "branch_at_provenance_generation": benchmark.run_text(
                ["git", "branch", "--show-current"]
            ),
            "head_at_provenance_generation": benchmark.run_text(
                ["git", "rev-parse", "HEAD"]
            ),
            "tracked_status": benchmark.run_text(
                ["git", "status", "--short", "--untracked-files=no"]
            ),
            "tracked_diff_path": str(dirty_patch.resolve()) if dirty_patch.is_file() else None,
            "tracked_diff_sha256": benchmark.sha256(dirty_patch) if dirty_patch.is_file() else None,
            "required_base_commit": "345175adb4985e000817335241c5292875f7bb4e",
            "required_base_is_ancestor": git_ancestor(
                "345175adb4985e000817335241c5292875f7bb4e"
            ),
            "forbidden_commit": "b3bab28",
            "forbidden_commit_is_ancestor": git_ancestor("b3bab28"),
        },
        "hardware": {
            "gpu": benchmark.run_text(
                [
                    "nvidia-smi",
                    "--query-gpu=name,driver_version,memory.total",
                    "--format=csv,noheader",
                ]
            ),
            "python": sys.version,
        },
        "inputs": {
            "reference_preset": {
                "path": str(REFERENCE_PRESET.resolve()),
                "sha256": benchmark.sha256(REFERENCE_PRESET),
                "text": REFERENCE_PRESET.read_text(encoding="utf-8"),
                "parameters": parse_preset(REFERENCE_PRESET),
            },
            "shader_tree": {
                "path": str((benchmark.REPO_ROOT / "shader").resolve()),
                "sha256": benchmark.tree_sha256(
                    str((benchmark.REPO_ROOT / "shader").resolve())
                ),
            },
            "camera_manifest": {
                "path": str(benchmark.CAMERA_MANIFEST.resolve()),
                "sha256": benchmark.sha256(benchmark.CAMERA_MANIFEST),
            },
            "scenes": [
                {
                    "key": scene.key,
                    "path": str(scene.scene_path.resolve()),
                    "sha256": benchmark.sha256(scene.scene_path),
                    "buffers": [
                        {"path": str(path), "sha256": benchmark.sha256(path)}
                        for path in benchmark.local_scene_buffers(scene.scene_path)
                    ],
                    "resolution": [scene.width, scene.height],
                }
                for scene in scenes
            ],
        },
        "source": {
            "reference_gt_script": {
                "path": str(Path(__file__).resolve()),
                "sha256": benchmark.sha256(Path(__file__).resolve()),
            },
            "comparison_generator": {
                "path": str(
                    (benchmark.REPO_ROOT / "tools" / "ssc_restir_dynamic_benchmark.py").resolve()
                ),
                "sha256": benchmark.sha256(
                    benchmark.REPO_ROOT / "tools" / "ssc_restir_dynamic_benchmark.py"
                ),
            },
            "camera_generator": {
                "path": str(
                    (benchmark.REPO_ROOT / "tools" / "ssc_dynamic_camera.py").resolve()
                ),
                "sha256": benchmark.sha256(
                    benchmark.REPO_ROOT / "tools" / "ssc_dynamic_camera.py"
                ),
            },
            "per_frame_sampling_evidence": [
                {
                    "path": str((benchmark.REPO_ROOT / "src" / "tauray.cc").resolve()),
                    "sha256": benchmark.sha256(benchmark.REPO_ROOT / "src" / "tauray.cc"),
                    "description": (
                        "replay_viewer constructs the renderer inside each process, "
                        "advances camera animation for all loop iterations, and calls "
                        "render only when i >= skip_frames"
                    ),
                },
                {
                    "path": str((benchmark.REPO_ROOT / "src" / "rt_stage.cc").resolve()),
                    "sha256": benchmark.sha256(benchmark.REPO_ROOT / "src" / "rt_stage.cc"),
                    "description": (
                        "a newly constructed rt_stage initializes frame_counter to "
                        "zero; skipped animation iterations do not call render"
                    ),
                },
                {
                    "path": str((benchmark.REPO_ROOT / "src" / "rt_camera_stage.cc").resolve()),
                    "sha256": benchmark.sha256(benchmark.REPO_ROOT / "src" / "rt_camera_stage.cc"),
                    "description": (
                        "the camera stage sets sample_count_multiplier to the "
                        "per-pose samples-per-pixel count"
                    ),
                },
                {
                    "path": str((benchmark.REPO_ROOT / "src" / "path_tracer_stage.cc").resolve()),
                    "sha256": benchmark.sha256(benchmark.REPO_ROOT / "src" / "path_tracer_stage.cc"),
                    "description": (
                        "each pass contributes samples-per-pass samples with a "
                        "pass-local previous-sample offset"
                    ),
                },
            ],
        },
        "commands": [
            {"path": str(path.resolve()), "sha256": benchmark.sha256(path)}
            for path in command_logs
            if path.is_file()
        ],
        "audit": audit,
        "completion_markers": {
            "pilot_selected_pose_count": pilot_marker_count,
            "pilot_selected_pose_expected": REFERENCE_TOTAL_FRAME_COUNT,
            "formal_selected_pose_count": formal_marker_count,
            "formal_selected_pose_expected": REFERENCE_TOTAL_FRAME_COUNT,
            "total_count": pilot_marker_count + formal_marker_count,
            "total_expected": REFERENCE_TOTAL_FRAME_COUNT * 2,
        },
        "raw_runs": raw_runs,
        "owned_artifact_scope": (
            "The 12 formal plus 12 pilot selected-pose EXRs and their scene "
            "and per-run audits, commands, markers, camera logs, render logs, "
            "timing estimate, and pilot contact sheet only. The mutable root "
            "report and comparison sheets are deliberately excluded."
        ),
        "result_artifacts": [
            {"path": str(path.resolve()), "sha256": benchmark.sha256(path)}
            for path in result_artifacts
            if path.is_file()
        ],
    }
    benchmark.atomic_write_json(gt_root / "provenance.json", payload)


def integrate(tauray: Path, gt_root: Path, scenes) -> None:
    require_frozen_scenes(scenes, "integration")
    validate_pilot_aggregate(tauray, gt_root, scenes)
    audit = assemble_formal_audit(tauray, gt_root, scenes)
    nine_method_baseline = ensure_pre_integration_provenance_snapshot(gt_root)
    benchmark.integrate_reference_gt(
        benchmark.DEFAULT_OUTPUT_ROOT,
        benchmark.SCENES,
        benchmark.METHODS,
    )
    write_reference_provenance(
        tauray, gt_root, scenes, audit, nine_method_baseline
    )
    benchmark.write_provenance(
        benchmark.DEFAULT_OUTPUT_ROOT,
        tauray,
        benchmark.SCENES,
        benchmark.METHODS,
        benchmark.IMAGE_SEEDS,
    )


def write_invocation(gt_root: Path, args: argparse.Namespace) -> None:
    now = datetime.now().astimezone()
    path = (
        gt_root
        / "invocations"
        / f"{now.strftime('%Y%m%dT%H%M%S.%f%z')}-{args.phase}.json"
    )
    benchmark.atomic_write_json(
        path,
        {
            "started_at": now.isoformat(),
            "phase": args.phase,
            "argv": sys.argv,
            "script_sha256": benchmark.sha256(Path(__file__).resolve()),
            "head": benchmark.run_text(["git", "rev-parse", "HEAD"]),
            "tracked_status": benchmark.run_text(
                ["git", "status", "--short", "--untracked-files=no"]
            ),
        },
    )


def require_frozen_renderer(tauray: Path) -> None:
    if tauray.resolve() != benchmark.DEFAULT_TAURAY.resolve():
        raise RuntimeError(
            "Reference GT must use the exact Tauray executable from the "
            "nine-method batch"
        )
    root_provenance_path = benchmark.DEFAULT_OUTPUT_ROOT / "provenance.json"
    if not root_provenance_path.is_file():
        raise RuntimeError("Missing frozen nine-method root provenance")
    root_provenance = json.loads(
        root_provenance_path.read_text(encoding="utf-8")
    )
    expected_executable_hash = root_provenance.get("tauray", {}).get("sha256")
    if benchmark.sha256(tauray) != expected_executable_hash:
        raise RuntimeError(
            "Tauray executable hash differs from the nine-method batch"
        )
    if not git_ancestor(
        "345175adb4985e000817335241c5292875f7bb4e"
    ):
        raise RuntimeError("Required SSC base commit is not an ancestor")
    if git_ancestor("b3bab28"):
        raise RuntimeError("Forbidden b3bab28 integration commit is an ancestor")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "phase", choices=("pilot", "render", "audit", "integrate", "all")
    )
    parser.add_argument("--tauray", type=Path, default=benchmark.DEFAULT_TAURAY)
    parser.add_argument("--output", type=Path, default=DEFAULT_GT_ROOT)
    parser.add_argument("--scene", action="append", dest="scenes")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--heartbeat-seconds", type=float, default=30.0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    validate_seed()
    parse_preset(REFERENCE_PRESET)
    if args.output.resolve() != DEFAULT_GT_ROOT.resolve():
        raise RuntimeError(
            "This frozen formal workflow requires the canonical reference-gt output root"
        )
    if not args.tauray.is_file():
        raise RuntimeError(f"Missing Tauray executable: {args.tauray}")
    if (
        not math.isfinite(args.heartbeat_seconds)
        or args.heartbeat_seconds < 1.0
        or args.heartbeat_seconds > 60.0
    ):
        raise RuntimeError("heartbeat-seconds must be finite and in [1, 60]")
    require_frozen_renderer(args.tauray)
    scenes = benchmark.select(benchmark.SCENES, args.scenes, "scene")
    require_frozen_scenes(scenes, args.phase)
    benchmark.validate_inputs(args.tauray, scenes)
    # Freeze the exact nine-method provenance before pilot/render can create a
    # formal GT audit.  Later generic nine-method analysis may rewrite its own
    # display artifacts, but cannot erase this immutable baseline record.
    ensure_pre_integration_provenance_snapshot(args.output)
    args.output.mkdir(parents=True, exist_ok=True)
    write_invocation(args.output, args)
    dependencies = benchmark.load_dependencies()
    if args.phase == "pilot":
        run_pilot(
            args.tauray,
            args.output,
            scenes,
            dependencies,
            args.force,
            args.heartbeat_seconds,
        )
    elif args.phase == "render":
        run_formal(
            args.tauray,
            args.output,
            scenes,
            dependencies,
            args.force,
            args.heartbeat_seconds,
        )
    elif args.phase == "audit":
        assemble_formal_audit(args.tauray, args.output, scenes)
    elif args.phase == "integrate":
        integrate(args.tauray, args.output, scenes)
    else:
        run_pilot(
            args.tauray,
            args.output,
            scenes,
            dependencies,
            args.force,
            args.heartbeat_seconds,
        )
        run_formal(
            args.tauray,
            args.output,
            scenes,
            dependencies,
            args.force,
            args.heartbeat_seconds,
        )
        integrate(args.tauray, args.output, scenes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
