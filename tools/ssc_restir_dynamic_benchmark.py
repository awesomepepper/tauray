"""Run and analyze the SSC-ReSTIR V1 moving-camera experiment.

The benchmark consumes the four audited ``*_extended.gltf`` scenes animated by
``ssc_dynamic_camera.py``.  It compares the 2 x 3 SSC-ReSTIR V1 matrix against
native ReSTIR PT with hybrid shift mapping, original SSC, and a one-sample
path tracer.

Image and timing runs are intentionally separate.  Image runs retain linear
RGB32 EXRs and use eight independent RNG seeds so that variance is estimated at
the same scene time across independent realizations.  Timing runs disable file
output and record the Vulkan DEVICE 0 end-to-end span.  Every phase is
resumable; completed sequences are validated before being skipped.
"""

from __future__ import annotations

import argparse
import csv
import functools
import hashlib
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable, Sequence


REPO_ROOT = Path(r"C:\code\tauray-ssc-v1")
DEFAULT_TAURAY = REPO_ROOT / "build-v1-runtime" / "Release" / "tauray.exe"
DEFAULT_CAMERA_ROOT = (
    REPO_ROOT / "result" / "ssc-restir-v1-dynamic-20260823"
)
DEFAULT_OUTPUT_ROOT = DEFAULT_CAMERA_ROOT / "formal"
CAMERA_MANIFEST = DEFAULT_CAMERA_ROOT / "camera-manifest.json"
ANIMATION_NAME = "SSC_RESTIR_DYNAMIC_CAMERA"

FRAME_COUNT = 60
FRAMERATE = 60
WARMUP_FRAMES = 16
PRIMARY_SEED = 20260804
# The ReSTIR/V1 stream selector is an offset into a frame-indexed random
# sequence, so adjacent integers would produce almost completely overlapping
# streams.  Keep the historical primary seed, then use widely separated fixed
# 31-bit values (SHA-256-derived and frozen in provenance) for the other seven
# independent realizations.
IMAGE_SEEDS = (
    PRIMARY_SEED,
    2012180806,
    39885803,
    1939701261,
    1906187588,
    1778246398,
    905679609,
    786236523,
)
TIMING_REPEATS = 3
TIMING_EXCLUDED_OUTPUT_FRAMES = frozenset((*range(5), 58, 59))
EXPECTED_TIMING_TRACE_FRAMES = tuple(
    range(WARMUP_FRAMES, WARMUP_FRAMES + FRAME_COUNT)
)
SELECTED_FRAMES = (0, 30, 59)
LUMINANCE = (0.2126, 0.7152, 0.0722)
REFERENCE_GT_KEY = "tauray-reference-preset-gt"
REFERENCE_GT_DIRECTORY = "reference-gt"
REFERENCE_GT_SEED = 1493374305
REFERENCE_GT_FRAMES = SELECTED_FRAMES
REFERENCE_PRESET_AUTHORITATIVE_OPTIONS = frozenset(
    (
        "filetype",
        "film",
        "max-ray-depth",
        "renderer",
        "sampler",
        "samples-per-pixel",
        "tonemap",
        "tri-light-mode",
    )
)
REFERENCE_PRESET_RECURSIVE_OVERRIDE_OPTIONS = frozenset(("config", "preset"))
# The clean formal image batch was produced immediately before completion
# markers were introduced.  Adoption is opt-in and additionally requires an
# exact command-log match plus the current renderer-input fingerprint.
HISTORICAL_EIGHT_METHOD_IMAGE_GENERATOR_SCRIPT_SHA256 = (
    "7e2ea1d82ec42317cbb40ab4860b0404b9a8c4232ef4d774582c8982f1669084"
)
SSC_APPEND_AND_NINE_METHOD_TIMING_GENERATOR_SCRIPT_SHA256 = (
    "0852bd9f4e5fe40644a09eef8ac02b9646df54fc37fc2b683e512ec71abe15f2"
)


@dataclass(frozen=True)
class SceneSpec:
    key: str
    label: str
    width: int
    height: int

    @property
    def scene_path(self) -> Path:
        return (
            DEFAULT_CAMERA_ROOT
            / "scenes"
            / self.key
            / "accepted"
            / "scene_extended_animated.gltf"
        )


@dataclass(frozen=True)
class MethodSpec:
    key: str
    label: str
    family: str
    arguments: tuple[str, ...]


SCENES = (
    SceneSpec("cornell-box", "Cornell Box", 1024, 1024),
    SceneSpec("modern-hall", "Modern Hall", 1024, 1024),
    SceneSpec("kitchen", "Kitchen", 1280, 720),
    SceneSpec("bathroom2", "Bathroom 2", 1280, 720),
)

REFERENCE_GT_RUN_COUNT = len(SCENES) * len(REFERENCE_GT_FRAMES)


def reference_gt_root(output_root: Path) -> Path:
    return output_root / REFERENCE_GT_DIRECTORY


def reference_gt_frame_path(
    output_root: Path, scene: SceneSpec, frame: int
) -> Path:
    if frame not in REFERENCE_GT_FRAMES:
        raise RuntimeError(f"F{frame} is not a rendered reference pose")
    return (
        reference_gt_root(output_root)
        / "scenes"
        / scene.key
        / "frames"
        / f"frame_{frame}.exr"
    )


def load_reference_gt_audit(
    output_root: Path, *, required: bool = False
) -> dict | None:
    path = reference_gt_root(output_root) / "audit.json"
    if not path.is_file():
        if required:
            raise RuntimeError(f"Missing Tauray reference GT audit: {path}")
        return None
    audit = json.loads(path.read_text(encoding="utf-8"))
    if audit.get("status") != "passed":
        raise RuntimeError(f"Tauray reference GT audit did not pass: {path}")
    scene_entries = audit.get("scenes", [])
    expected_scene_order = [scene.key for scene in SCENES]
    if (
        audit.get("scene_order") != expected_scene_order
        or [entry.get("scene") for entry in scene_entries]
        != expected_scene_order
    ):
        raise RuntimeError(
            "Tauray reference GT audit scene order mismatch"
        )
    protocol = audit.get("protocol", {})
    if (
        protocol.get("selected_frames") != list(REFERENCE_GT_FRAMES)
        or protocol.get("animation_frame_count") != FRAME_COUNT
        or protocol.get("rendered_frame_count_per_scene")
        != len(REFERENCE_GT_FRAMES)
        or protocol.get("total_output_frame_count") != REFERENCE_GT_RUN_COUNT
        or protocol.get("independent_process_count") != REFERENCE_GT_RUN_COUNT
    ):
        raise RuntimeError("Tauray reference GT protocol mismatch")
    summary = audit.get("summary", {})
    required_summary = {
        "scene_count": len(SCENES),
        "frame_count": REFERENCE_GT_RUN_COUNT,
        "selected_frame_count_per_scene": len(REFERENCE_GT_FRAMES),
        "independent_process_count": REFERENCE_GT_RUN_COUNT,
        "all_rgb32": True,
        "all_finite": True,
        "all_selected_camera_poses_different": True,
        "all_camera_target_views_match_pilot": True,
        "all_logs_without_vuid_or_error": True,
        "all_logs_without_danger_matches": True,
    }
    summary_mismatch = {
        key: (summary.get(key), expected)
        for key, expected in required_summary.items()
        if summary.get(key) != expected
    }
    if summary_mismatch:
        raise RuntimeError(
            "Tauray reference GT summary mismatch: "
            + json.dumps(summary_mismatch, sort_keys=True)
        )
    if summary.get("total_bytes") != sum(
        entry.get("exr", {}).get("total_bytes", -1)
        for entry in scene_entries
    ):
        raise RuntimeError("Tauray reference GT total byte count mismatch")
    by_scene = {entry["scene"]: entry for entry in scene_entries}
    for scene in SCENES:
        entry = by_scene[scene.key]
        exr = entry.get("exr", {})
        camera = entry.get("camera", {})
        log = entry.get("log", {})
        expected_resolution = [scene.width, scene.height]
        if (
            entry.get("status") != "passed"
            or entry.get("resolution") != expected_resolution
            or entry.get("selected_frames") != list(REFERENCE_GT_FRAMES)
            or entry.get("run_count") != len(REFERENCE_GT_FRAMES)
            or exr.get("frame_count") != len(REFERENCE_GT_FRAMES)
            or exr.get("resolution") != expected_resolution
            or exr.get("passed") is not True
            or exr.get("all_finite") is not True
            or camera.get("unique_target_view_count")
            != len(REFERENCE_GT_FRAMES)
            or camera.get("matches_pilot_target_views_exactly") is not True
            or camera.get("passed") is not True
            or log.get("passed") is not True
        ):
            raise RuntimeError(
                f"Tauray reference GT scene audit is incomplete: {scene.key}"
            )
        scene_root = (
            reference_gt_root(output_root) / "scenes" / scene.key
        )
        scene_audit_path = scene_root / "audit.json"
        if not scene_audit_path.is_file():
            raise RuntimeError(
                f"Missing Tauray reference GT scene audit: {scene.key}"
            )
        scene_audit = json.loads(
            scene_audit_path.read_text(encoding="utf-8")
        )
        if scene_audit != entry:
            raise RuntimeError(
                f"Tauray reference GT aggregate embeds a stale scene audit: "
                f"{scene.key}"
            )
        expected_frames = {
            f"frame_{frame}.exr" for frame in REFERENCE_GT_FRAMES
        }
        frames_root = scene_root / "frames"
        actual_paths = sorted(frames_root.glob("frame_*.exr"))
        if {frame.name for frame in actual_paths} != expected_frames:
            raise RuntimeError(
                f"Tauray reference GT frame set mismatch: {scene.key}"
            )
        frame_entries = exr.get("frames", [])
        if len(frame_entries) != len(REFERENCE_GT_FRAMES):
            raise RuntimeError(
                f"Tauray reference GT frame audit count mismatch: {scene.key}"
            )
        by_frame = {
            frame_entry.get("frame"): frame_entry
            for frame_entry in frame_entries
        }
        if set(by_frame) != set(REFERENCE_GT_FRAMES):
            raise RuntimeError(
                f"Tauray reference GT frame audit is incomplete: {scene.key}"
            )
        sequence = hashlib.sha256()
        run_entries = entry.get("runs", [])
        if [run.get("frame") for run in run_entries] != list(
            REFERENCE_GT_FRAMES
        ):
            raise RuntimeError(
                f"Tauray reference GT run order mismatch: {scene.key}"
            )
        for frame in REFERENCE_GT_FRAMES:
            frame_path = frames_root / f"frame_{frame}.exr"
            frame_entry = by_frame[frame]
            run_entry = run_entries[list(REFERENCE_GT_FRAMES).index(frame)]
            run_root = scene_root / "runs" / f"frame-{frame}"
            run_audit_path = run_root / "audit.json"
            marker_path = run_root / ".complete.json"
            if not run_audit_path.is_file() or not marker_path.is_file():
                raise RuntimeError(
                    f"Missing Tauray reference GT run audit/marker: "
                    f"{scene.key}/F{frame}"
                )
            local_run = json.loads(
                run_audit_path.read_text(encoding="utf-8")
            )
            marker = json.loads(marker_path.read_text(encoding="utf-8"))
            if local_run != run_entry:
                raise RuntimeError(
                    f"Tauray reference GT aggregate embeds a stale run: "
                    f"{scene.key}/F{frame}"
                )
            if run_entry.get("exr") != frame_entry:
                raise RuntimeError(
                    f"Tauray reference GT run/frame audit mismatch: "
                    f"{scene.key}/F{frame}"
                )
            renderer_inputs = marker.get("renderer_inputs", {})
            encoded_inputs = json.dumps(
                renderer_inputs, sort_keys=True, separators=(",", ":")
            ).encode("utf-8")
            if (
                run_entry.get("status") != "passed"
                or run_entry.get("scene") != scene.key
                or run_entry.get("frame") != frame
                or run_entry.get("resolution") != expected_resolution
                or marker.get("artifact_kind")
                != "tauray-reference-preset-selected-pose"
                or marker.get("frame") != frame
                or marker.get("audit_sha256") != sha256(run_audit_path)
                or marker.get("output_sha256") != frame_entry.get("sha256")
                or marker.get("fingerprint")
                != hashlib.sha256(encoded_inputs).hexdigest()
            ):
                raise RuntimeError(
                    f"Tauray reference GT run marker mismatch: "
                    f"{scene.key}/F{frame}"
                )
            full_argv = renderer_inputs.get("argv", [])
            argv = full_argv[1:]
            required_arguments = {
                "--preset=reference",
                f"--frames={frame + 1}",
                f"--skip-frames={frame}",
                "--warmup-frames=0",
                "--samples-per-pass=64",
                f"--rng-seed={REFERENCE_GT_SEED}",
            }
            if not required_arguments.issubset(set(argv)):
                raise RuntimeError(
                    f"Tauray reference GT run argv mismatch: "
                    f"{scene.key}/F{frame}"
                )
            option_names_after_preset = {
                argument[2:].split("=", 1)[0]
                for argument in full_argv[2:]
                if isinstance(argument, str) and argument.startswith("--")
            }
            preset_identity = renderer_inputs.get("reference_preset", {})
            expected_preset_path = (
                REPO_ROOT / "data" / "presets" / "reference.cfg"
            ).resolve()
            if (
                len(full_argv) < 3
                or full_argv[1] != "--preset=reference"
                or str(Path(full_argv[-1]).resolve())
                != str(scene.scene_path.resolve())
                or option_names_after_preset
                & (
                    REFERENCE_PRESET_AUTHORITATIVE_OPTIONS
                    | REFERENCE_PRESET_RECURSIVE_OVERRIDE_OPTIONS
                )
                or Path(preset_identity.get("path", "")).resolve()
                != expected_preset_path
                or preset_identity.get("sha256")
                != protocol.get("preset_sha256")
                or preset_identity.get("parameters")
                != protocol.get("preset_parameters")
            ):
                raise RuntimeError(
                    f"Tauray reference GT preset merge order mismatch: "
                    f"{scene.key}/F{frame}"
                )
            command_path = run_root / "command.txt"
            if (
                not command_path.is_file()
                or command_path.read_text(encoding="utf-8").strip()
                != subprocess.list2cmdline(full_argv)
            ):
                raise RuntimeError(
                    f"Tauray reference GT command mismatch: "
                    f"{scene.key}/F{frame}"
                )
            for audit_key, filename in (
                ("camera", "camera.json"),
                ("log", "render.log"),
            ):
                artifact = run_root / filename
                if (
                    not artifact.is_file()
                    or run_entry.get(audit_key, {}).get("passed") is not True
                    or run_entry.get(audit_key, {}).get("sha256")
                    != sha256(artifact)
                ):
                    raise RuntimeError(
                        f"Tauray reference GT {audit_key} audit mismatch: "
                        f"{scene.key}/F{frame}"
                    )
            run_camera = run_entry.get("camera", {})
            frame_index = list(REFERENCE_GT_FRAMES).index(frame)
            aggregate_camera_runs = camera.get("runs", [])
            aggregate_target_views = camera.get("target_views", [])
            if (
                len(aggregate_camera_runs) != len(REFERENCE_GT_FRAMES)
                or len(aggregate_target_views) != len(REFERENCE_GT_FRAMES)
                or run_camera != aggregate_camera_runs[frame_index]
                or run_camera.get("frame_count") != frame + 1
                or run_camera.get("target_frame") != frame
                or run_camera.get("all_views_finite") is not True
                or run_camera.get("matches_pilot_target_view_exactly")
                is not True
                or aggregate_target_views[frame_index]
                != run_camera.get("target_view")
            ):
                raise RuntimeError(
                    f"Tauray reference GT camera binding mismatch: "
                    f"{scene.key}/F{frame}"
                )
            if (
                frame_path.stat().st_size != frame_entry.get("bytes")
                or frame_entry.get("finite") is not True
                or frame_entry.get("passed") is not True
                or frame_entry.get("resolution") != expected_resolution
                or frame_entry.get("channels") != ["R", "G", "B"]
                or frame_entry.get("channel_precision")
                != {"R": "FLOAT", "G": "FLOAT", "B": "FLOAT"}
            ):
                raise RuntimeError(
                    f"Tauray reference GT frame metadata mismatch: "
                    f"{scene.key}/F{frame}"
                )
            digest = sha256(frame_path)
            if digest != frame_entry.get("sha256"):
                raise RuntimeError(
                    f"Tauray reference GT frame hash mismatch: "
                    f"{scene.key}/F{frame}"
                )
            sequence.update(frame_path.name.encode("utf-8"))
            sequence.update(b"\0")
            sequence.update(bytes.fromhex(digest))
        if sequence.hexdigest() != exr.get("sequence_sha256"):
            raise RuntimeError(
                f"Tauray reference GT sequence hash mismatch: {scene.key}"
            )
    return audit


def v1_method(worklist: str, spatial: str) -> MethodSpec:
    spatial_label = {
        "restir": "ReSTIR neighbors",
        "baseline-lattice": "baseline lattice",
        "baseline-lattice-adaptive": "lattice + active pixels",
    }[spatial]
    return MethodSpec(
        f"v1-{worklist}-{spatial}",
        f"V1 {worklist} / {spatial_label}",
        "SSC-ReSTIR V1",
        (
            "--renderer=ssc-restir",
            "--restir.max-confidence=16",
            "--restir.canonical-samples=1",
            "--restir.shift-mapping-type=hybrid-shift",
            "--restir.reconnection-scale=2",
            "--restir.min-search-radius=1",
            "--restir.max-search-radius=32",
            "--restir.sample-spatial-disk=on",
            "--ssc-restir.slots=12",
            "--ssc-restir.target-density=4",
            "--ssc-restir.density-tolerance=1",
            "--ssc-restir.trace-mode=adaptive",
            "--ssc-restir.reprojection-mode=two-pass",
            "--ssc-restir.baseline-size=3",
            f"--ssc-restir.worklist-mode={worklist}",
            f"--ssc-restir.spatial-mode={spatial}",
            "--ssc-restir.spatial-samples=4",
            "--ssc-restir.adaptive-spatial-samples=2",
            "--ssc-restir.adaptive-max-probes=8",
            "--ssc-restir.visibility-epsilon=0.001",
            "--ssc-restir.edge-epsilon=0.005",
            "--ssc-restir.reservoir-age-telemetry=off",
            "--ssc-restir.debug-stats=off",
        ),
    )


METHODS = (
    v1_method("direct", "restir"),
    v1_method("direct", "baseline-lattice"),
    v1_method("direct", "baseline-lattice-adaptive"),
    v1_method("explicit", "restir"),
    v1_method("explicit", "baseline-lattice"),
    v1_method("explicit", "baseline-lattice-adaptive"),
    MethodSpec(
        "restir-pt-hybrid",
        "Original ReSTIR PT / hybrid shift",
        "ReSTIR PT",
        (
            "--renderer=restir",
            "--restir.temporal-reuse=on",
            "--restir.max-confidence=16",
            "--restir.canonical-samples=1",
            "--restir.spatial-samples=4",
            "--restir.passes=1",
            "--restir.sample-spatial-disk=on",
            "--restir.shift-mapping-type=hybrid-shift",
            "--restir.reconnection-scale=2",
            "--restir.min-search-radius=1",
            "--restir.max-search-radius=32",
            "--restir.assume-unchanged-material=off",
            "--restir.assume-unchanged-acceleration-structures=off",
            "--restir.assume-unchanged-reconnection-radiance=off",
            "--restir.assume-unchanged-temporal-visibility=off",
        ),
    ),
    MethodSpec(
        "ssc",
        "Original SSC / adaptive shading rate 0.70",
        "Stable Sample Caching",
        (
            "--renderer=ssc",
            "--ssc.slots=12",
            "--ssc.target-density=4",
            "--ssc.density-tolerance=1",
            "--ssc.trace-mode=adaptive",
            "--ssc.shade-mode=adaptive",
            "--ssc.shading-rate=0.70",
            "--ssc.reprojection-mode=two-pass",
            "--ssc.max-history=0",
            "--ssc.stereo-mode=off",
            "--ssc.stereo-sharpness=0.0",
            "--ssc.visibility-epsilon=0.001",
            "--ssc.edge-epsilon=0.005",
            "--ssc.debug-stats=off",
        ),
    ),
    MethodSpec(
        "pt-1spp",
        "Path tracer / 1 spp",
        "Path tracer",
        ("--renderer=path-tracer",),
    ),
)


FRAME_PATTERN = re.compile(r"^FRAME\s+(\d+):", re.MULTILINE)
DEVICE_PATTERN = re.compile(r"^\s*DEVICE\s+0:\s+([0-9.eE+-]+)\s+ms")
HOST_PATTERN = re.compile(r"^\s*HOST:\s+([0-9.eE+-]+)\s+ms")
STAGE_PATTERN = re.compile(r"^\s*\[([^]]+)]\s+([0-9.eE+-]+)\s+ms")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@functools.lru_cache(maxsize=None)
def cached_sha256(path_text: str) -> str:
    return sha256(Path(path_text))


@functools.lru_cache(maxsize=None)
def tree_sha256(root_text: str) -> str:
    root = Path(root_text)
    digest = hashlib.sha256()
    for path in sorted(path for path in root.rglob("*") if path.is_file()):
        relative = path.relative_to(root).as_posix().encode("utf-8")
        digest.update(relative)
        digest.update(b"\0")
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def local_scene_buffers(scene_path: Path) -> list[Path]:
    document = json.loads(scene_path.read_text(encoding="utf-8"))
    paths: list[Path] = []
    for entry in document.get("buffers", []):
        uri = entry.get("uri")
        if not uri or ":" in uri or uri.startswith("data:"):
            continue
        paths.append((scene_path.parent / uri).resolve())
    return paths


def artifact_identity(
    tauray: Path, arguments: Sequence[str], scene_path: Path
) -> dict:
    executable = tauray.resolve()
    scene = scene_path.resolve()
    buffers = local_scene_buffers(scene)
    renderer_inputs = {
        "argv": [str(executable), *map(str, arguments)],
        "tauray": {"path": str(executable), "sha256": cached_sha256(str(executable))},
        "scene": {"path": str(scene), "sha256": cached_sha256(str(scene))},
        "buffers": [
            {"path": str(path), "sha256": cached_sha256(str(path))}
            for path in buffers
        ],
        "shader_tree": {
            "path": str((REPO_ROOT / "shader").resolve()),
            "algorithm": "sha256(sorted POSIX relative path + NUL + file bytes)",
            "sha256": tree_sha256(str((REPO_ROOT / "shader").resolve())),
        },
    }
    encoded = json.dumps(
        renderer_inputs, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return {
        "fingerprint": hashlib.sha256(encoded).hexdigest(),
        "renderer_inputs": renderer_inputs,
        "benchmark_script": {
            "path": str(Path(__file__).resolve()),
            "sha256": sha256(Path(__file__).resolve()),
        },
    }


def completion_marker_path(root: Path) -> Path:
    return root / ".complete.json"


def marker_matches(path: Path, identity: dict) -> bool:
    if not path.is_file():
        return False
    try:
        marker = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return marker.get("fingerprint") == identity["fingerprint"]


def publish_completion(
    marker_path: Path,
    identity: dict,
    *,
    artifact_kind: str,
) -> None:
    payload = {
        **identity,
        "artifact_kind": artifact_kind,
        "completed_at": datetime.now().astimezone().isoformat(),
    }
    atomic_write_json(marker_path, payload)


def run_text(command: Sequence[str]) -> str:
    try:
        result = subprocess.run(
            list(command),
            cwd=REPO_ROOT,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        return result.stdout.strip()
    except (OSError, subprocess.CalledProcessError) as error:
        return f"unavailable: {error}"


def select(items: Sequence, keys: Sequence[str] | None, kind: str) -> tuple:
    if not keys:
        return tuple(items)
    wanted = set(keys)
    selected = tuple(item for item in items if item.key in wanted)
    unknown = wanted - {item.key for item in selected}
    if unknown:
        raise RuntimeError(f"Unknown {kind}(s): {', '.join(sorted(unknown))}")
    return selected


def validate_inputs(tauray: Path, scenes: Sequence[SceneSpec]) -> None:
    required = [tauray, CAMERA_MANIFEST]
    required.extend(scene.scene_path for scene in scenes)
    required.extend(scene.scene_path.with_name("scene.bin") for scene in scenes)
    missing = [path for path in required if not path.is_file()]
    if missing:
        raise RuntimeError("Missing inputs:\n" + "\n".join(map(str, missing)))
    if any("extended" not in scene.scene_path.name for scene in scenes):
        raise RuntimeError("Every benchmark input must be an extended .gltf scene")


def common_arguments(
    scene: SceneSpec,
    seed: int,
    filetype: str,
    prefix: Path,
    *,
    width: int | None = None,
    height: int | None = None,
    frames: int = FRAME_COUNT,
    warmup_frames: int = WARMUP_FRAMES,
    validation: bool = False,
) -> list[str]:
    return [
        "--devices=0",
        f"--validation={'on' if validation else 'off'}",
        "--display=headless",
        "--replay=on",
        f"--animation={ANIMATION_NAME}",
        "--camera=Camera",
        "--camera-clip-range=0.01,100",
        f"--width={width or scene.width}",
        f"--height={height or scene.height}",
        f"--frames={frames}",
        f"--warmup-frames={warmup_frames}",
        f"--framerate={FRAMERATE}",
        "--samples-per-pixel=1",
        "--samples-per-pass=1",
        "--max-ray-depth=4",
        "--film=point",
        "--film-radius=0.5",
        "--sampler=uniform-random",
        "--tri-light-mode=solid-angle",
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
        "--progress=off",
        f"--rng-seed={seed}",
        "--tonemap=linear",
        "--exposure=1",
        f"--filetype={filetype}",
        "--format=rgb32",
        "--compression=piz",
        f"--headless={prefix}",
    ]


def invoke(
    tauray: Path,
    arguments: Sequence[str],
    log_path: Path,
    label: str,
    command_log: Path,
) -> None:
    command = [str(tauray), *arguments]
    rendered = subprocess.list2cmdline(command)
    command_log.parent.mkdir(parents=True, exist_ok=True)
    with command_log.open("a", encoding="utf-8") as stream:
        stream.write(rendered + "\n")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {label}", flush=True)
    started = time.perf_counter()
    with log_path.open("w", encoding="utf-8", errors="replace") as log:
        process = subprocess.run(
            command,
            cwd=REPO_ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    elapsed = time.perf_counter() - started
    if process.returncode:
        tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-120:]
        raise RuntimeError(
            f"{label} failed with exit code {process.returncode}\n"
            + "\n".join(tail)
        )
    print(f"  completed in {elapsed:.2f} s", flush=True)


def sequence_paths(root: Path, frames: int = FRAME_COUNT) -> list[Path]:
    return [root / f"frame_{frame}.exr" for frame in range(frames)]


def sequence_complete(root: Path, frames: int = FRAME_COUNT) -> bool:
    paths = sequence_paths(root, frames)
    return all(path.is_file() and path.stat().st_size > 1024 for path in paths)


def completed_sequence_matches(
    root: Path, identity: dict, frames: int = FRAME_COUNT
) -> bool:
    return sequence_complete(root, frames) and marker_matches(
        completion_marker_path(root), identity
    )


def clear_sequence_outputs(root: Path, frames: int = FRAME_COUNT) -> None:
    """Remove only the exact generated frames for an in-scope rerun.

    A missing completion marker must never allow a shorter new run to inherit
    stale tail frames from an earlier run.
    """
    for path in sequence_paths(root, frames):
        path.unlink(missing_ok=True)


def smoke(
    output_root: Path,
    tauray: Path,
    scenes: Sequence[SceneSpec],
    methods: Sequence[MethodSpec],
    force: bool,
) -> None:
    command_log = output_root / "commands-smoke.txt"
    for scene in scenes:
        width, height = ((192, 192) if scene.width == scene.height else (256, 144))
        for method in methods:
            root = output_root / "smoke" / scene.key / method.key
            arguments = [
                *common_arguments(
                    scene,
                    PRIMARY_SEED,
                    "exr",
                    root / "frame_",
                    width=width,
                    height=height,
                    frames=3,
                    warmup_frames=2,
                    validation=True,
                ),
                *method.arguments,
            ]
            if method.family == "SSC-ReSTIR V1":
                arguments.append("--ssc-restir.debug-stats=on")
            elif method.family == "Stable Sample Caching":
                arguments.append("--ssc.debug-stats=on")
            arguments.append(str(scene.scene_path))
            identity = artifact_identity(tauray, arguments, scene.scene_path)
            if not force and completed_sequence_matches(root, identity, 3):
                print(f"[skip] smoke {scene.key} {method.key}", flush=True)
                continue
            marker = completion_marker_path(root)
            marker.unlink(missing_ok=True)
            clear_sequence_outputs(root, 3)
            invoke(
                tauray,
                arguments,
                root / "render.log",
                f"smoke {scene.key} / {method.key}",
                command_log,
            )
            if not sequence_complete(root, 3):
                raise RuntimeError(f"Incomplete smoke sequence: {root}")
            publish_completion(marker, identity, artifact_kind="smoke-image-sequence")


def render_images(
    output_root: Path,
    tauray: Path,
    scenes: Sequence[SceneSpec],
    methods: Sequence[MethodSpec],
    seeds: Sequence[int],
    force: bool,
) -> None:
    command_log = output_root / "commands-images.txt"
    for scene_index, scene in enumerate(scenes):
        for seed_index, seed in enumerate(seeds):
            offset = (scene_index + seed_index) % len(methods)
            ordered = tuple(methods[offset:]) + tuple(methods[:offset])
            for method in ordered:
                root = (
                    output_root
                    / "scenes"
                    / scene.key
                    / "images"
                    / method.key
                    / f"seed-{seed}"
                )
                arguments = [
                    *common_arguments(scene, seed, "exr", root / "frame_"),
                    *method.arguments,
                    str(scene.scene_path),
                ]
                identity = artifact_identity(tauray, arguments, scene.scene_path)
                if not force and completed_sequence_matches(root, identity):
                    print(
                        f"[skip] images {scene.key} {method.key} seed {seed}",
                        flush=True,
                    )
                    continue
                root.mkdir(parents=True, exist_ok=True)
                marker = completion_marker_path(root)
                marker.unlink(missing_ok=True)
                clear_sequence_outputs(root)
                invoke(
                    tauray,
                    arguments,
                    root / "render.log",
                    f"images {scene.key} / {method.key} / seed {seed}",
                    command_log,
                )
                if not sequence_complete(root):
                    raise RuntimeError(f"Incomplete output sequence: {root}")
                publish_completion(marker, identity, artifact_kind="formal-image-sequence")


def render_geometry_masks(
    output_root: Path,
    tauray: Path,
    scenes: Sequence[SceneSpec],
    force: bool,
) -> None:
    """Capture full-resolution first-hit distance for geometry-only metrics."""
    command_log = output_root / "commands-geometry.txt"
    for scene in scenes:
        root = output_root / "scenes" / scene.key / "geometry"
        arguments = [
            *common_arguments(
                scene,
                PRIMARY_SEED,
                "exr",
                root / "frame_",
                warmup_frames=0,
            ),
            "--renderer=distance",
            str(scene.scene_path),
        ]
        identity = artifact_identity(tauray, arguments, scene.scene_path)
        if not force and completed_sequence_matches(root, identity):
            print(f"[skip] geometry {scene.key}", flush=True)
            continue
        root.mkdir(parents=True, exist_ok=True)
        marker = completion_marker_path(root)
        marker.unlink(missing_ok=True)
        clear_sequence_outputs(root)
        invoke(
            tauray,
            arguments,
            root / "render.log",
            f"geometry mask {scene.key}",
            command_log,
        )
        if not sequence_complete(root):
            raise RuntimeError(f"Incomplete geometry sequence: {root}")
        publish_completion(marker, identity, artifact_kind="geometry-distance-sequence")


def validated_timing_records(path: Path) -> list[TimingRecord]:
    if not path.is_file():
        raise RuntimeError(f"Missing timing log: {path}")
    records = [
        record
        for record in parse_timing(path)
        if WARMUP_FRAMES <= record.frame < WARMUP_FRAMES + FRAME_COUNT
    ]
    frames = tuple(record.frame for record in records)
    if frames != EXPECTED_TIMING_TRACE_FRAMES:
        raise RuntimeError(
            f"Timing frames in {path} are not the unique ordered range "
            f"{EXPECTED_TIMING_TRACE_FRAMES[0]}..{EXPECTED_TIMING_TRACE_FRAMES[-1]}: "
            f"found {frames}"
        )
    for record in records:
        if (
            record.gpu_ms is None
            or not math.isfinite(record.gpu_ms)
            or record.gpu_ms <= 0.0
        ):
            raise RuntimeError(
                f"Invalid DEVICE 0 time in {path}, frame {record.frame}: "
                f"{record.gpu_ms}"
            )
    return records


def timing_complete(path: Path, identity: dict | None = None) -> bool:
    if not path.is_file():
        return False
    try:
        validated_timing_records(path)
    except RuntimeError:
        return False
    if identity is None:
        return True
    return marker_matches(path.with_suffix(".complete.json"), identity)


def render_timings(
    output_root: Path,
    tauray: Path,
    scenes: Sequence[SceneSpec],
    methods: Sequence[MethodSpec],
    force: bool,
) -> None:
    command_log = output_root / "commands-timing.txt"
    for scene_index, scene in enumerate(scenes):
        for repeat in range(TIMING_REPEATS):
            # Spread three repeats around the method cycle instead of
            # placing each method in nearly the same thermal/order position.
            offset = (scene_index * 2 + repeat * 3) % len(methods)
            ordered = tuple(methods[offset:]) + tuple(methods[:offset])
            for method in ordered:
                root = output_root / "scenes" / scene.key / "timing" / method.key
                timing_path = root / f"timing-{repeat}.log"
                arguments = [
                    *common_arguments(
                        scene,
                        PRIMARY_SEED,
                        "none",
                        root / f"discard-{repeat}_",
                    ),
                    *method.arguments,
                    "--timing=on",
                    f"--timing-output={timing_path}",
                    "--silent=on",
                    str(scene.scene_path),
                ]
                identity = artifact_identity(tauray, arguments, scene.scene_path)
                marker = timing_path.with_suffix(".complete.json")
                if not force and timing_complete(timing_path, identity):
                    print(
                        f"[skip] timing {scene.key} {method.key} repeat {repeat}",
                        flush=True,
                    )
                    continue
                root.mkdir(parents=True, exist_ok=True)
                marker.unlink(missing_ok=True)
                timing_path.unlink(missing_ok=True)
                invoke(
                    tauray,
                    arguments,
                    root / f"render-{repeat}.log",
                    f"timing {scene.key} / {method.key} / repeat {repeat}",
                    command_log,
                )
                if not timing_complete(timing_path):
                    raise RuntimeError(f"Incomplete timing log: {timing_path}")
                publish_completion(
                    marker, identity, artifact_kind="gpu-timing-sequence"
                )


@dataclass
class TimingRecord:
    frame: int
    gpu_ms: float | None = None
    host_ms: float | None = None
    stages: dict[str, float] | None = None


def parse_timing(path: Path) -> list[TimingRecord]:
    records: list[TimingRecord] = []
    current: TimingRecord | None = None
    in_device = False
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = re.match(r"^FRAME\s+(\d+):", line)
        if match:
            current = TimingRecord(int(match.group(1)), stages={})
            records.append(current)
            in_device = False
            continue
        if current is None:
            continue
        match = DEVICE_PATTERN.match(line)
        if match:
            current.gpu_ms = float(match.group(1))
            in_device = True
            continue
        match = HOST_PATTERN.match(line)
        if match:
            current.host_ms = float(match.group(1))
            in_device = False
            continue
        match = STAGE_PATTERN.match(line)
        if match and in_device and current.stages is not None:
            current.stages[match.group(1)] = float(match.group(2))
    return records


def percentile(values: Sequence[float], fraction: float) -> float:
    if not values:
        return math.nan
    ordered = sorted(values)
    position = min(1.0, max(0.0, fraction)) * (len(ordered) - 1)
    low = math.floor(position)
    high = math.ceil(position)
    if low == high:
        return ordered[low]
    alpha = position - low
    return ordered[low] * (1.0 - alpha) + ordered[high] * alpha


def load_dependencies():
    try:
        import numpy as np
        import pyexr
        from PIL import Image, ImageDraw, ImageFont
    except ImportError as error:
        raise RuntimeError(
            "Analysis needs numpy, pyexr and Pillow; use the WSKP Python environment"
        ) from error
    return np, pyexr, Image, ImageDraw, ImageFont


def read_rgb(path: Path, np, pyexr):
    image = np.asarray(pyexr.read(path), dtype=np.float32)
    if image.ndim == 2:
        image = image[..., None]
    if image.shape[-1] < 3:
        image = np.repeat(image[..., :1], 3, axis=-1)
    image = image[..., :3]
    if not np.all(np.isfinite(image)):
        raise RuntimeError(f"Non-finite image data: {path}")
    return image


def read_scalar_allow_nonfinite(path: Path, np, pyexr):
    """Read a feature channel whose documented miss value may be NaN."""
    image = np.asarray(pyexr.read(path), dtype=np.float32)
    if image.ndim == 2:
        return image
    return image[..., 0]


def write_csv(path: Path, rows: Sequence[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def display_map(rgb, exposure: float, np):
    value = np.maximum(rgb * exposure, 0.0)
    value = (value * (2.51 * value + 0.03)) / (
        value * (2.43 * value + 0.59) + 0.14
    )
    value = np.clip(value, 0.0, 1.0)
    value = np.where(
        value <= 0.0031308,
        12.92 * value,
        1.055 * np.power(value, 1.0 / 2.4) - 0.055,
    )
    return np.asarray(np.rint(value * 255.0), dtype=np.uint8)


def scene_exposure(
    scene: SceneSpec,
    output_root: Path,
    methods,
    np,
    pyexr,
    *,
    include_reference_gt: bool = False,
) -> float:
    luminances = []
    for method in methods:
        for frame in SELECTED_FRAMES:
            path = (
                output_root
                / "scenes"
                / scene.key
                / "images"
                / method.key
                / f"seed-{PRIMARY_SEED}"
                / f"frame_{frame}.exr"
            )
            rgb = read_rgb(path, np, pyexr)
            y = sum(rgb[..., i] * LUMINANCE[i] for i in range(3))
            finite = y[(y > 1e-6) & np.isfinite(y)]
            if finite.size:
                luminances.append(finite[:: max(1, finite.size // 100000)])
    if include_reference_gt:
        for frame in SELECTED_FRAMES:
            rgb = read_rgb(
                reference_gt_frame_path(output_root, scene, frame), np, pyexr
            )
            y = sum(rgb[..., i] * LUMINANCE[i] for i in range(3))
            finite = y[(y > 1e-6) & np.isfinite(y)]
            if finite.size:
                luminances.append(finite[:: max(1, finite.size // 100000)])
    if not luminances:
        raise RuntimeError(f"No positive finite luminance for {scene.key}")
    pooled = np.concatenate(luminances)
    middle = float(np.median(pooled))
    return float(np.clip(0.18 / max(middle, 1e-6), 0.05, 20.0))


def analyze_variance(
    output_root: Path,
    scenes: Sequence[SceneSpec],
    methods: Sequence[MethodSpec],
    seeds: Sequence[int],
    np,
    pyexr,
) -> tuple[list[dict], list[dict]]:
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise RuntimeError(
            "Variance analysis requires at least two unique independent seeds"
        )
    frame_rows: list[dict] = []
    summary_rows: list[dict] = []
    for scene in scenes:
        geometry_masks = []
        for frame in range(FRAME_COUNT):
            distance_path = (
                output_root
                / "scenes"
                / scene.key
                / "geometry"
                / f"frame_{frame}.exr"
            )
            distance = read_scalar_allow_nonfinite(distance_path, np, pyexr)
            geometry_masks.append(np.isfinite(distance) & (distance > 0.0))
        for method in methods:
            aggregate_variance_sum = 0.0
            aggregate_mean_square_sum = 0.0
            aggregate_mean_luminance_sum = 0.0
            aggregate_pixels = 0
            geometry_variance_sum = 0.0
            geometry_mean_square_sum = 0.0
            geometry_mean_luminance_sum = 0.0
            geometry_pixels = 0
            frame_mean_variances = []
            frame_geometry_mean_variances = []
            for frame in range(FRAME_COUNT):
                mean = np.zeros((scene.height, scene.width), dtype=np.float64)
                m2 = np.zeros_like(mean)
                rgb_variance_sum = 0.0
                rgb_mean = np.zeros((scene.height, scene.width, 3), dtype=np.float64)
                rgb_m2 = np.zeros_like(rgb_mean)
                count = 0
                for seed in seeds:
                    path = (
                        output_root
                        / "scenes"
                        / scene.key
                        / "images"
                        / method.key
                        / f"seed-{seed}"
                        / f"frame_{frame}.exr"
                    )
                    rgb = read_rgb(path, np, pyexr).astype(np.float64)
                    y = sum(rgb[..., i] * LUMINANCE[i] for i in range(3))
                    count += 1
                    delta = y - mean
                    mean += delta / count
                    m2 += delta * (y - mean)
                    rgb_delta = rgb - rgb_mean
                    rgb_mean += rgb_delta / count
                    rgb_m2 += rgb_delta * (rgb - rgb_mean)
                variance = m2 / (count - 1)
                rgb_variance = rgb_m2 / (count - 1)
                mean_variance = float(np.mean(variance, dtype=np.float64))
                mean_rgb_variance = float(np.mean(rgb_variance, dtype=np.float64))
                mean_luminance = float(np.mean(mean, dtype=np.float64))
                relative = math.sqrt(float(np.sum(variance, dtype=np.float64))) / max(
                    math.sqrt(float(np.sum(mean * mean, dtype=np.float64))), 1e-12
                )
                geometry = geometry_masks[frame]
                geometry_count = int(np.count_nonzero(geometry))
                if geometry_count == 0:
                    raise RuntimeError(f"No geometry in {scene.key}, frame {frame}")
                geometry_variance = variance[geometry]
                geometry_mean = mean[geometry]
                geometry_mean_variance = float(
                    np.mean(geometry_variance, dtype=np.float64)
                )
                geometry_relative = math.sqrt(
                    float(np.sum(geometry_variance, dtype=np.float64))
                ) / max(
                    math.sqrt(float(np.sum(geometry_mean * geometry_mean, dtype=np.float64))),
                    1e-12,
                )
                row = {
                    "scene": scene.key,
                    "method": method.key,
                    "frame": frame,
                    "independent_seeds": count,
                    "mean_luminance": mean_luminance,
                    "mean_luminance_variance": mean_variance,
                    "median_luminance_variance": float(np.median(variance)),
                    "p95_luminance_variance": float(np.percentile(variance, 95)),
                    "rms_luminance_std": math.sqrt(max(mean_variance, 0.0)),
                    "relative_luminance_std": relative,
                    "mean_rgb_variance": mean_rgb_variance,
                    "geometry_coverage": geometry_count / mean.size,
                    "geometry_mean_luminance": float(
                        np.mean(geometry_mean, dtype=np.float64)
                    ),
                    "geometry_mean_luminance_variance": geometry_mean_variance,
                    "geometry_median_luminance_variance": float(
                        np.median(geometry_variance)
                    ),
                    "geometry_p95_luminance_variance": float(
                        np.percentile(geometry_variance, 95)
                    ),
                    "geometry_rms_luminance_std": math.sqrt(
                        max(geometry_mean_variance, 0.0)
                    ),
                    "geometry_relative_luminance_std": geometry_relative,
                }
                frame_rows.append(row)
                frame_mean_variances.append(mean_variance)
                frame_geometry_mean_variances.append(geometry_mean_variance)
                aggregate_variance_sum += float(np.sum(variance, dtype=np.float64))
                aggregate_mean_square_sum += float(np.sum(mean * mean, dtype=np.float64))
                aggregate_mean_luminance_sum += float(np.sum(mean, dtype=np.float64))
                aggregate_pixels += mean.size
                geometry_variance_sum += float(
                    np.sum(geometry_variance, dtype=np.float64)
                )
                geometry_mean_square_sum += float(
                    np.sum(geometry_mean * geometry_mean, dtype=np.float64)
                )
                geometry_mean_luminance_sum += float(
                    np.sum(geometry_mean, dtype=np.float64)
                )
                geometry_pixels += geometry_count
                if frame in SELECTED_FRAMES:
                    root = output_root / "analysis" / scene.key / method.key
                    root.mkdir(parents=True, exist_ok=True)
                    pyexr.write(root / f"mean-frame-{frame}.exr", rgb_mean.astype(np.float32))
                    pyexr.write(
                        root / f"luminance-variance-frame-{frame}.exr",
                        np.repeat(
                            variance.astype(np.float32)[..., None], 3, axis=-1
                        ),
                    )
            total_mean_variance = aggregate_variance_sum / aggregate_pixels
            summary_rows.append(
                {
                    "scene": scene.key,
                    "method": method.key,
                    "independent_seeds": len(seeds),
                    "frames": FRAME_COUNT,
                    "pixels_per_frame": scene.width * scene.height,
                    "mean_luminance": aggregate_mean_luminance_sum / aggregate_pixels,
                    "mean_luminance_variance": total_mean_variance,
                    "rms_luminance_std": math.sqrt(max(total_mean_variance, 0.0)),
                    "relative_luminance_std": math.sqrt(aggregate_variance_sum)
                    / max(math.sqrt(aggregate_mean_square_sum), 1e-12),
                    "median_frame_mean_variance": statistics.median(frame_mean_variances),
                    "p95_frame_mean_variance": percentile(frame_mean_variances, 0.95),
                    "geometry_coverage": geometry_pixels / aggregate_pixels,
                    "geometry_mean_luminance": geometry_mean_luminance_sum
                    / geometry_pixels,
                    "geometry_mean_luminance_variance": geometry_variance_sum
                    / geometry_pixels,
                    "geometry_rms_luminance_std": math.sqrt(
                        max(geometry_variance_sum / geometry_pixels, 0.0)
                    ),
                    "geometry_relative_luminance_std": math.sqrt(
                        geometry_variance_sum
                    )
                    / max(math.sqrt(geometry_mean_square_sum), 1e-12),
                    "geometry_median_frame_mean_variance": statistics.median(
                        frame_geometry_mean_variances
                    ),
                    "geometry_p95_frame_mean_variance": percentile(
                        frame_geometry_mean_variances, 0.95
                    ),
                }
            )
            print(f"[analysis] variance {scene.key} / {method.key}", flush=True)
    return frame_rows, summary_rows


def analyze_timing(
    output_root: Path,
    scenes: Sequence[SceneSpec],
    methods: Sequence[MethodSpec],
) -> tuple[list[dict], list[dict], list[dict]]:
    sample_rows: list[dict] = []
    repeat_rows: list[dict] = []
    summary_rows: list[dict] = []
    for scene in scenes:
        for method in methods:
            values = []
            repeat_medians = []
            for repeat in range(TIMING_REPEATS):
                path = (
                    output_root
                    / "scenes"
                    / scene.key
                    / "timing"
                    / method.key
                    / f"timing-{repeat}.log"
                )
                repeat_values = []
                for record in validated_timing_records(path):
                    output_frame = record.frame - WARMUP_FRAMES
                    if (
                        output_frame < 0
                        or output_frame >= FRAME_COUNT
                        or output_frame in TIMING_EXCLUDED_OUTPUT_FRAMES
                    ):
                        continue
                    values.append(record.gpu_ms)
                    repeat_values.append(record.gpu_ms)
                    sample_rows.append(
                        {
                            "scene": scene.key,
                            "method": method.key,
                            "repeat": repeat,
                            "output_frame": output_frame,
                            "trace_frame": record.frame,
                            "gpu_ms": record.gpu_ms,
                            "host_ms": record.host_ms,
                        }
                    )
                expected_per_repeat = FRAME_COUNT - len(
                    TIMING_EXCLUDED_OUTPUT_FRAMES
                )
                if len(repeat_values) != expected_per_repeat:
                    raise RuntimeError(
                        f"Expected {expected_per_repeat} retained timing samples in "
                        f"{path}, found {len(repeat_values)}"
                    )
                repeat_median = statistics.median(repeat_values)
                repeat_medians.append(repeat_median)
                repeat_rows.append(
                    {
                        "scene": scene.key,
                        "method": method.key,
                        "repeat": repeat,
                        "samples": len(repeat_values),
                        "gpu_mean_ms": statistics.fmean(repeat_values),
                        "gpu_median_ms": repeat_median,
                        "gpu_p95_ms": percentile(repeat_values, 0.95),
                    }
                )
            expected = TIMING_REPEATS * (
                FRAME_COUNT - len(TIMING_EXCLUDED_OUTPUT_FRAMES)
            )
            if len(values) != expected:
                raise RuntimeError(
                    f"Expected {expected} timing samples for {scene.key}/{method.key}, "
                    f"found {len(values)}"
                )
            summary_rows.append(
                {
                    "scene": scene.key,
                    "method": method.key,
                    "samples": len(values),
                    "gpu_mean_ms": statistics.fmean(values),
                    "gpu_median_ms": statistics.median(values),
                    "gpu_frame_spread_ms": statistics.stdev(values),
                    "gpu_p05_ms": percentile(values, 0.05),
                    "gpu_p95_ms": percentile(values, 0.95),
                    "repeat_median_mean_ms": statistics.fmean(repeat_medians),
                    "repeat_median_min_ms": min(repeat_medians),
                    "repeat_median_max_ms": max(repeat_medians),
                    "median_fps": 1000.0 / max(statistics.median(values), 1e-12),
                }
            )
    return sample_rows, repeat_rows, summary_rows


def font(ImageFont, size: int):
    candidates = (
        Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts" / "segoeui.ttf",
        Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts" / "arial.ttf",
    )
    for path in candidates:
        if path.is_file():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default()


def create_comparison_sheets(
    output_root,
    scenes,
    methods,
    np,
    pyexr,
    Image,
    ImageDraw,
    ImageFont,
    *,
    include_reference_gt: bool = False,
):
    reference_audit = load_reference_gt_audit(
        output_root, required=include_reference_gt
    )
    columns = [(method.key, method.label) for method in methods]
    if include_reference_gt:
        preset_parameters = reference_audit["protocol"]["preset_parameters"]
        reference_spp = int(preset_parameters["samples-per-pixel"])
        columns.append(
            (
                REFERENCE_GT_KEY,
                f"Tauray reference preset estimate\n{reference_spp:,} spp",
            )
        )
    manifest = {
        "generated_at": datetime.now().astimezone().isoformat(),
        "selected_frames": list(SELECTED_FRAMES),
        "column_order": [
            {"index": index, "key": key, "label": label}
            for index, (key, label) in enumerate(columns)
        ],
        # Keep the historical key for machine consumers; this batch is a
        # high-sample reference estimate, not matched-integrand ground truth.
        "reference_gt_included": include_reference_gt,
        "reference_estimate_included": include_reference_gt,
        "display_transform": {
            "source": "linear RGB32 EXR",
            "exposure_estimator": (
                "pool positive finite Rec.709 luminance from every displayed "
                "method and F0/F30/F59, deterministically subsample each image "
                "to at most about 100000 values, then clamp "
                "0.18 / pooled_median to [0.05, 20]"
            ),
            "curve": "ACES fitted curve followed by linear-to-sRGB transfer",
            "shared_within_scene": True,
            "recomputed_after_adding_reference_gt": include_reference_gt,
        },
        "scenes": [],
    }
    if include_reference_gt:
        audit_path = reference_gt_root(output_root) / "audit.json"
        manifest["reference_estimate"] = {
            "classification": (
                "high-sample visual reference estimate; not "
                "matched-integrand ground truth"
            ),
            "aggregate_audit_path": str(audit_path.resolve()),
            "aggregate_audit_sha256": sha256(audit_path),
            "animation_frame_count": FRAME_COUNT,
            "selected_frame_indices": list(REFERENCE_GT_FRAMES),
            "run_count": REFERENCE_GT_RUN_COUNT,
            "rendered_image_count": REFERENCE_GT_RUN_COUNT,
            "one_process_per_selected_pose": True,
        }
        if (
            len(columns) != len(methods) + 1
            or columns[-1][0] != REFERENCE_GT_KEY
        ):
            raise RuntimeError(
                "Reference estimate must be the final comparison column"
            )
    paths = []
    for scene in scenes:
        exposure = scene_exposure(
            scene,
            output_root,
            methods,
            np,
            pyexr,
            include_reference_gt=include_reference_gt,
        )
        target_width = 320
        target_height = round(scene.height * target_width / scene.width)
        label_height = 52
        frame_label_width = 78
        title_height = 58
        canvas = Image.new(
            "RGB",
            (
                frame_label_width + target_width * len(columns),
                title_height + (target_height + label_height) * len(SELECTED_FRAMES),
            ),
            (20, 23, 29),
        )
        draw = ImageDraw.Draw(canvas)
        title_font = font(ImageFont, 24)
        label_font = font(ImageFont, 15)
        draw.text(
            (14, 14),
            f"{scene.label} · moving camera · linear RGB32 source · "
            f"{len(columns)}-column shared display exposure {exposure:.6g}",
            font=title_font,
            fill=(242, 244, 248),
        )
        for column, (_, label) in enumerate(columns):
            x = frame_label_width + column * target_width
            draw.rectangle((x, title_height, x + target_width, title_height + label_height), fill=(32, 37, 47))
            draw.multiline_text((x + 8, title_height + 7), label, font=label_font, fill=(240, 242, 246), spacing=2)
        source_entries = []
        for row, frame in enumerate(SELECTED_FRAMES):
            y = title_height + label_height + row * (target_height + label_height)
            draw.text((9, y + target_height // 2 - 10), f"F{frame}", font=title_font, fill=(221, 226, 235))
            for column, (key, _) in enumerate(columns):
                if key == REFERENCE_GT_KEY:
                    path = reference_gt_frame_path(output_root, scene, frame)
                    seed = REFERENCE_GT_SEED
                else:
                    path = (
                        output_root
                        / "scenes"
                        / scene.key
                        / "images"
                        / key
                        / f"seed-{PRIMARY_SEED}"
                        / f"frame_{frame}.exr"
                    )
                    seed = PRIMARY_SEED
                rgb = read_rgb(path, np, pyexr)
                tile = Image.fromarray(display_map(rgb, exposure, np), "RGB")
                tile = tile.resize((target_width, target_height), Image.Resampling.LANCZOS)
                canvas.paste(tile, (frame_label_width + column * target_width, y))
                source_entries.append(
                    {
                        "column": column,
                        "key": key,
                        "seed": seed,
                        "frame": frame,
                        "path": str(path.resolve()),
                        "sha256": sha256(path),
                    }
                )
        if len(source_entries) != len(columns) * len(SELECTED_FRAMES):
            raise RuntimeError(
                f"Comparison source count mismatch for {scene.key}"
            )
        path = output_root / "analysis" / f"comparison-{scene.key}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(path)
        paths.append(path)
        manifest["scenes"].append(
            {
                "key": scene.key,
                "label": scene.label,
                "resolution": [scene.width, scene.height],
                "shared_display_exposure": exposure,
                "output": str(path.resolve()),
                "output_sha256": sha256(path),
                "sources": source_entries,
            }
        )
    atomic_write_json(
        output_root / "analysis" / "comparison-manifest.json", manifest
    )
    return paths


def create_variance_sheets(output_root, scenes, methods, np, pyexr, Image, ImageDraw, ImageFont):
    paths = []
    for scene in scenes:
        target_width = 320
        target_height = round(scene.height * target_width / scene.width)
        label_height = 50
        title_height = 58
        frame_label_width = 78
        variances = {}
        pooled = []
        for method in methods:
            for frame in SELECTED_FRAMES:
                path = output_root / "analysis" / scene.key / method.key / f"luminance-variance-frame-{frame}.exr"
                value = np.asarray(pyexr.read(path), dtype=np.float32)
                if value.ndim == 3:
                    value = value[..., 0]
                variances[(method.key, frame)] = value
                pooled.append(value[::4, ::4].reshape(-1))
        scale = float(np.percentile(np.concatenate(pooled), 99.5))
        scale = max(scale, 1e-12)
        canvas = Image.new(
            "RGB",
            (frame_label_width + target_width * len(methods), title_height + (target_height + label_height) * len(SELECTED_FRAMES)),
            (18, 21, 27),
        )
        draw = ImageDraw.Draw(canvas)
        title_font = font(ImageFont, 24)
        label_font = font(ImageFont, 15)
        draw.text((14, 14), f"{scene.label} · independent-seed luminance variance · shared p99.5={scale:.5g}", font=title_font, fill=(244, 246, 250))
        for column, method in enumerate(methods):
            x = frame_label_width + column * target_width
            draw.rectangle((x, title_height, x + target_width, title_height + label_height), fill=(32, 37, 47))
            draw.multiline_text((x + 8, title_height + 7), method.label, font=label_font, fill=(240, 242, 246), spacing=2)
        for row, frame in enumerate(SELECTED_FRAMES):
            y = title_height + label_height + row * (target_height + label_height)
            draw.text((9, y + target_height // 2 - 10), f"F{frame}", font=title_font, fill=(221, 226, 235))
            for column, method in enumerate(methods):
                normalized = np.log1p(31.0 * np.maximum(variances[(method.key, frame)], 0.0) / scale) / math.log(32.0)
                normalized = np.clip(normalized, 0.0, 1.0)
                # Perceptually ordered black -> blue -> cyan -> yellow -> white map.
                r = np.clip(2.2 * normalized - 0.65, 0.0, 1.0)
                g = np.clip(2.0 * normalized - 0.15, 0.0, 1.0)
                b = np.clip(1.7 * normalized + 0.12 - 1.25 * normalized * normalized, 0.0, 1.0)
                heat = np.asarray(np.rint(np.stack((r, g, b), axis=-1) * 255), dtype=np.uint8)
                tile = Image.fromarray(heat, "RGB").resize((target_width, target_height), Image.Resampling.BILINEAR)
                canvas.paste(tile, (frame_label_width + column * target_width, y))
        path = output_root / "analysis" / f"variance-{scene.key}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(path)
        paths.append(path)
    return paths


def compare_direct_explicit(output_root, scenes, seeds, np, pyexr) -> list[dict]:
    rows = []
    for scene in scenes:
        for spatial in ("restir", "baseline-lattice", "baseline-lattice-adaptive"):
            direct = f"v1-direct-{spatial}"
            explicit = f"v1-explicit-{spatial}"
            different = 0
            maximum = 0.0
            absolute_sum = 0.0
            square_sum = 0.0
            reference_square_sum = 0.0
            component_count = 0
            exact_images = 0
            for seed in seeds:
                for frame in range(FRAME_COUNT):
                    left = read_rgb(output_root / "scenes" / scene.key / "images" / direct / f"seed-{seed}" / f"frame_{frame}.exr", np, pyexr)
                    right = read_rgb(output_root / "scenes" / scene.key / "images" / explicit / f"seed-{seed}" / f"frame_{frame}.exr", np, pyexr)
                    delta = np.abs(left - right)
                    changed = int(np.count_nonzero(delta))
                    different += changed
                    exact_images += int(changed == 0)
                    maximum = max(maximum, float(np.max(delta)))
                    absolute_sum += float(np.sum(delta, dtype=np.float64))
                    square_sum += float(np.sum(delta * delta, dtype=np.float64))
                    reference_square_sum += float(
                        np.sum(left * left, dtype=np.float64)
                    )
                    component_count += delta.size
            relative_l2 = math.sqrt(square_sum) / max(
                math.sqrt(reference_square_sum), 1e-12
            )
            rows.append(
                {
                    "scene": scene.key,
                    "spatial_mode": spatial,
                    "independent_seeds": len(seeds),
                    "images": FRAME_COUNT * len(seeds),
                    "exact_images": exact_images,
                    "different_components": different,
                    "mean_abs_difference": absolute_sum / component_count,
                    "rms_difference": math.sqrt(square_sum / component_count),
                    "relative_l2_difference": relative_l2,
                    "max_abs_difference": maximum,
                    "exact": different == 0,
                }
            )
    return rows


def write_report(output_root, scenes, methods, timing_rows, variance_rows, direct_rows, comparison_paths, variance_paths):
    timing = {(row["scene"], row["method"]): row for row in timing_rows}
    variance = {(row["scene"], row["method"]): row for row in variance_rows}
    comparison_manifest_path = output_root / "analysis" / "comparison-manifest.json"
    comparison_manifest = (
        json.loads(comparison_manifest_path.read_text(encoding="utf-8"))
        if comparison_manifest_path.is_file()
        else None
    )
    reference_in_comparison = bool(
        (comparison_manifest or {}).get("reference_estimate_included", False)
    )
    reference_audit = (
        load_reference_gt_audit(output_root, required=True)
        if reference_in_comparison
        else None
    )
    comparison_exposures = {
        entry["key"]: entry["shared_display_exposure"]
        for entry in (comparison_manifest or {}).get("scenes", [])
    }
    lines = [
        "# SSC-ReSTIR V1 动态相机测试",
        "",
        f"生成时间：{datetime.now().astimezone().isoformat()}",
        "",
        "以下九种测试方法在四个 `*_extended.gltf` 输入上完整运行 60 帧/60 Hz，并在正式输出前静止预热 16 帧。画质统计使用 8 个独立随机流，在相同场景时间逐像素计算无偏样本方差；相机运动本身不进入方差。各方法使用匹配的 seed ID，但不同 renderer 的 RNG 映射不同，因此这不是 common-random-number 设计。历史八方法图像批次采用完整 8×8 循环轮换，Original SSC 随后以相同场景、seed、预热和相机协议独立追加。性能数据则将全部九方法重新进行 3 次循环轮换（不是完整 Latin square），并剔除输出帧 0–4 与 58–59。",
        "",
        "GPU 时间是 Tauray Vulkan 时间戳给出的 `DEVICE 0` 端到端帧跨度。汇总 spread 同时包含动画帧难度变化与三次运行抖动，逐次统计另见 CSV。方差为线性 Rec.709 亮度方差；它衡量随机噪声，不衡量偏差。这里的“无偏”只描述样本方差估计量，不表示 renderer 无偏。N=8 是筛选级估计，正态近似下方差估计的相对标准误约为 sqrt(2/7)=53%，因此不把细小方差差异解释为统计显著。",
        "",
        "Original SSC 使用 adaptive shading rate 0.70 与 `max-history=0`。其跨 seed 方差衡量经过 per-slot cache/history 累积后的最终 reconstruction 输出噪声，不是 raw 1-spp sample variance，也不衡量 bias。",
        "",
        "`baseline-lattice` 与 `baseline-lattice-adaptive`（Mode 2/3）没有 proposal-probability correction，属于 experimental 模式，不作严格无偏声明。",
        "",
    ]
    if reference_audit is not None:
        gt_protocol = reference_audit["protocol"]
        preset = gt_protocol["preset_parameters"]
        column_labels = [
            entry["label"]
            for entry in comparison_manifest["column_order"]
        ]
        lines.extend(
            [
                "## Tauray reference preset 高样本参考估计口径",
                "",
                "该 reference estimate 是在既有九方法正式 raw 批次之后独立追加的高样本批次；它不进入九方法的 GPU timing、跨-seed variance 或 direct/explicit 汇总。因为 reference preset 的最大深度、film filter 和 triangle-light mode 与九方法不同，它用于视觉参考，不是 matched-integrand 的严格 ground truth，也不用于声称 bias/PSNR。九方法仍输出完整 60 帧/60 Hz 动画；reference 只在同一 accepted `scene_extended_animated.gltf` 动画中定位 F0、F30、F59，并以 12 个独立进程渲染四个场景的 12 张关键姿态图。Cornell Box、Modern Hall 为 1024×1024，Kitchen、Bathroom 2 为 1280×720。",
                "",
                f"命令首先加载 Tauray 自带的 `--preset=reference`，实际 preset 文件的权威参数为：renderer=`{preset['renderer']}`、samples-per-pixel=`{preset['samples-per-pixel']}`、max-ray-depth=`{preset['max-ray-depth']}`、film=`{preset['film']}`、sampler=`{preset['sampler']}`、tri-light-mode=`{preset['tri-light-mode']}`、tonemap=`{preset['tonemap']}`、filetype=`{preset['filetype']}`。后续 shared experiment overrides 只设置动画/相机/分辨率/输出、验证层及九方法共用的材质与光采样协议，不覆盖上述权威参数。额外的 `--samples-per-pass=64` 只将每个姿态的总样本分批执行，`--progress=on` 只改变命令缓冲分块；两者都不改变 samples-per-pixel 或目标样本集合。",
                "",
                f"Reference estimate 固定 seed 为 `{gt_protocol['rng_seed']}`，由 `{gt_protocol['seed_derivation']['label']}` 的 SHA-256 digest 首 4 字节按 little-endian 解释后取 31-bit 正整数得到，与九方法的 8 个 seed 均不重叠。每个目标姿态 `f` 都启动新进程，并用 `--frames=f+1 --skip-frames=f` 只推进动画而不渲染前置帧；目标相机与完整 60 帧序列的 Ff 精确一致。它显式使用 `accumulation=off`、`warmup-frames=0`。令 `S={preset['samples-per-pixel']}`，每个独立进程的唯一次渲染都从 sample counter 0 开始并使用半开区间 `[0, S)`；三个姿态刻意复用相同 seed 和 sample-index pattern，但不共享 radiance、reservoir 或 renderer 运行时状态。九方法原有的 16 帧静止预热保持不变。",
                gt_protocol["seed_derivation"]["selection_note"],
                "",
                "四张结果图已用全部十列的 F0/F30/F59 线性 RGB 重新估计场景内共享显示曝光。列顺序严格为：" + " → ".join(column_labels) + "。曝光值与每个源 EXR/结果 PNG 的哈希见 [comparison manifest](analysis/comparison-manifest.json)。",
                "",
            ]
        )
    for scene in scenes:
        scene_intro = "下表只包含九种测试方法；方差列采用 first-hit geometry mask，包含背景的完整口径保留在 CSV。"
        if reference_audit is not None:
            scene_intro += " 高样本 reference estimate 只出现在结果图中，不进入 timing 或方差。"
        if scene.key in comparison_exposures:
            scene_intro += (
                " 十列 F0/F30/F59 的共享显示曝光为 "
                f"`{comparison_exposures[scene.key]:.9g}`。"
            )
        lines.extend([f"## {scene.label} ({scene.width}×{scene.height})", "", scene_intro, "", "| 方法 | GPU median (ms) | GPU mean (ms) | GPU p95 (ms) | 几何区亮度方差均值 | 几何区 RMS 噪声标准差 | 几何区相对标准差 |", "|---|---:|---:|---:|---:|---:|---:|"])
        for method in methods:
            t = timing[(scene.key, method.key)]
            v = variance[(scene.key, method.key)]
            lines.append(f"| {method.label} | {t['gpu_median_ms']:.3f} | {t['gpu_mean_ms']:.3f} | {t['gpu_p95_ms']:.3f} | {v['geometry_mean_luminance_variance']:.6g} | {v['geometry_rms_luminance_std']:.6g} | {v['geometry_relative_luminance_std']:.3%} |")
        comparison_link = f"analysis/comparison-{scene.key}.png"
        variance_link = f"analysis/variance-{scene.key}.png"
        lines.extend(
            [
                "",
                f"- [结果图]({comparison_link})",
                f"- [方差热图]({variance_link})",
            ]
        )
        if reference_audit is not None:
            lines.append(
                f"- [Tauray reference preset estimate raw EXR](reference-gt/scenes/{scene.key}/frames/)"
            )
        lines.append("")
    exact = all(bool(row["exact"]) for row in direct_rows)
    lines.extend([
        "## 一致性与数据文件",
        "",
        f"同一 spatial mode 下 direct/explicit 在 8 seeds × 60 帧上逐分量精确一致：**{'是' if exact else '否'}**。两者从相同首帧出发后可因执行次序和时域反馈形成不同随机轨迹；这里报告实测差异，不预设 5e-4 等价门槛。具体数值见差异 CSV。",
        "",
        "- [gpu-timing-summary.csv](gpu-timing-summary.csv) / [gpu-timing-per-repeat.csv](gpu-timing-per-repeat.csv) / [gpu-timing-samples.csv](gpu-timing-samples.csv)：汇总、逐次及全部 GPU 时间样本。",
        "- [variance-summary.csv](variance-summary.csv) / [variance-per-frame.csv](variance-per-frame.csv)：汇总及逐帧独立种子方差，同时包含 full-frame 与 first-hit geometry-mask 两套口径。",
        "- [direct-explicit-difference.csv](direct-explicit-difference.csv)：Update List 两种执行路径的实测轨迹差异。",
        "- [comparison manifest](analysis/comparison-manifest.json)：列顺序、共享显示曝光、F0/F30/F59 源文件及输出图哈希。",
        "- [root provenance](provenance.json)：九方法与独立 reference-estimate 批次的可执行文件、提交、场景、相机、命令、shader 与硬件来源。",
        "",
    ])
    if reference_audit is not None:
        lines[-1:-1] = [
            "- [reference estimate audit](reference-gt/audit.json) / "
            "[reference estimate provenance](reference-gt/provenance.json)："
            "12 个关键姿态 EXR、相机、日志、preset 合并规则、"
            "命令和输入/输出哈希审计。"
        ]
    (output_root / "REPORT.zh-CN.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def analyze(output_root, tauray, scenes, methods, seeds):
    np, pyexr, Image, ImageDraw, ImageFont = load_dependencies()
    for scene in scenes:
        geometry_root = output_root / "scenes" / scene.key / "geometry"
        geometry_arguments = [
            *common_arguments(
                scene,
                PRIMARY_SEED,
                "exr",
                geometry_root / "frame_",
                warmup_frames=0,
            ),
            "--renderer=distance",
            str(scene.scene_path),
        ]
        geometry_identity = artifact_identity(
            tauray, geometry_arguments, scene.scene_path
        )
        if not completed_sequence_matches(geometry_root, geometry_identity):
            raise RuntimeError(f"Missing geometry sequence: {scene.key}")
        for method in methods:
            for seed in seeds:
                root = output_root / "scenes" / scene.key / "images" / method.key / f"seed-{seed}"
                image_arguments = [
                    *common_arguments(scene, seed, "exr", root / "frame_"),
                    *method.arguments,
                    str(scene.scene_path),
                ]
                image_identity = artifact_identity(
                    tauray, image_arguments, scene.scene_path
                )
                if not completed_sequence_matches(root, image_identity):
                    raise RuntimeError(f"Missing complete image sequence: {root}")
            for repeat in range(TIMING_REPEATS):
                timing_root = (
                    output_root / "scenes" / scene.key / "timing" / method.key
                )
                path = timing_root / f"timing-{repeat}.log"
                timing_arguments = [
                    *common_arguments(
                        scene,
                        PRIMARY_SEED,
                        "none",
                        timing_root / f"discard-{repeat}_",
                    ),
                    *method.arguments,
                    "--timing=on",
                    f"--timing-output={path}",
                    "--silent=on",
                    str(scene.scene_path),
                ]
                timing_identity = artifact_identity(
                    tauray, timing_arguments, scene.scene_path
                )
                if not timing_complete(path, timing_identity):
                    raise RuntimeError(f"Missing complete timing log: {path}")
    variance_frames, variance_summary = analyze_variance(output_root, scenes, methods, seeds, np, pyexr)
    timing_samples, timing_repeats, timing_summary = analyze_timing(
        output_root, scenes, methods
    )
    direct_rows = compare_direct_explicit(
        output_root, scenes, seeds, np, pyexr
    )
    write_csv(output_root / "variance-per-frame.csv", variance_frames)
    write_csv(output_root / "variance-summary.csv", variance_summary)
    write_csv(output_root / "gpu-timing-samples.csv", timing_samples)
    write_csv(output_root / "gpu-timing-per-repeat.csv", timing_repeats)
    write_csv(output_root / "gpu-timing-summary.csv", timing_summary)
    write_csv(output_root / "direct-explicit-difference.csv", direct_rows)
    comparison_paths = create_comparison_sheets(
        output_root,
        scenes,
        methods,
        np,
        pyexr,
        Image,
        ImageDraw,
        ImageFont,
        # The generic nine-method analysis never performs GT integration.
        # Only ssc_restir_reference_gt.py may explicitly regenerate ten-column
        # comparisons after freezing and validating the baseline provenance.
        include_reference_gt=False,
    )
    variance_paths = create_variance_sheets(output_root, scenes, methods, np, pyexr, Image, ImageDraw, ImageFont)
    write_report(output_root, scenes, methods, timing_summary, variance_summary, direct_rows, comparison_paths, variance_paths)


def read_existing_csv(path: Path) -> list[dict]:
    if not path.is_file():
        raise RuntimeError(f"Missing existing analysis CSV: {path}")
    rows = []
    with path.open("r", newline="", encoding="utf-8") as stream:
        for source in csv.DictReader(stream):
            row = {}
            for key, value in source.items():
                if value == "True":
                    row[key] = True
                elif value == "False":
                    row[key] = False
                else:
                    try:
                        row[key] = float(value)
                    except (TypeError, ValueError):
                        row[key] = value
            rows.append(row)
    return rows


def integrate_reference_gt(
    output_root: Path, scenes, methods, seeds=IMAGE_SEEDS
) -> None:
    """Append a reference estimate to frozen nine-method comparisons/report."""
    if (
        tuple(scenes) != SCENES
        or tuple(methods) != METHODS
        or tuple(seeds) != IMAGE_SEEDS
    ):
        raise RuntimeError(
            "Reference-estimate integration requires the frozen four scenes, "
            "all nine test methods, and the ordered default eight-seed set"
        )
    load_reference_gt_audit(output_root, required=True)
    np, pyexr, Image, ImageDraw, ImageFont = load_dependencies()
    comparison_paths = create_comparison_sheets(
        output_root,
        scenes,
        methods,
        np,
        pyexr,
        Image,
        ImageDraw,
        ImageFont,
        include_reference_gt=True,
    )
    variance_paths = [
        output_root / "analysis" / f"variance-{scene.key}.png"
        for scene in scenes
    ]
    missing_variance = [path for path in variance_paths if not path.is_file()]
    if missing_variance:
        raise RuntimeError(
            "Missing frozen nine-method variance sheets:\n"
            + "\n".join(map(str, missing_variance))
        )
    write_report(
        output_root,
        scenes,
        methods,
        read_existing_csv(output_root / "gpu-timing-summary.csv"),
        read_existing_csv(output_root / "variance-summary.csv"),
        read_existing_csv(output_root / "direct-explicit-difference.csv"),
        comparison_paths,
        variance_paths,
    )


def write_provenance(output_root: Path, tauray: Path, scenes, methods, seeds) -> None:
    camera_manifest = json.loads(CAMERA_MANIFEST.read_text(encoding="utf-8"))
    reference_gt_provenance_path = (
        reference_gt_root(output_root) / "provenance.json"
    )
    pre_integration_provenance_path = (
        reference_gt_root(output_root)
        / "nine-method-provenance-before-reference-gt.json"
    )
    reference_integration_complete = (
        reference_gt_provenance_path.is_file()
        and pre_integration_provenance_path.is_file()
    )
    reference_audit = (
        load_reference_gt_audit(output_root, required=True)
        if reference_integration_complete
        else None
    )
    formal_aggregate_audit_path = reference_gt_root(output_root) / "audit.json"
    formal_aggregate_audit = None
    if formal_aggregate_audit_path.is_file():
        candidate = json.loads(
            formal_aggregate_audit_path.read_text(encoding="utf-8")
        )
        if (
            candidate.get("status") == "passed"
            and candidate.get("scene_order")
            == [scene.key for scene in SCENES]
            and [
                entry.get("scene")
                for entry in candidate.get("scenes", [])
            ]
            == [scene.key for scene in SCENES]
            and candidate.get("summary", {}).get("frame_count")
            == REFERENCE_GT_RUN_COUNT
            and candidate.get("summary", {}).get(
                "independent_process_count"
            )
            == REFERENCE_GT_RUN_COUNT
        ):
            formal_aggregate_audit = candidate
    pilot_aggregate_audit_path = (
        reference_gt_root(output_root) / "pilot" / "audit.json"
    )
    pilot_aggregate_audit = None
    if pilot_aggregate_audit_path.is_file():
        candidate = json.loads(
            pilot_aggregate_audit_path.read_text(encoding="utf-8")
        )
        if candidate.get("status") == "passed":
            audited_scenes = [
                entry.get("scene") for entry in candidate.get("scenes", [])
            ]
            expected_scenes = [scene.key for scene in SCENES]
            if (
                candidate.get("scene_order") != expected_scenes
                or audited_scenes != expected_scenes
                or candidate.get("summary", {}).get("frame_count")
                != REFERENCE_GT_RUN_COUNT
                or candidate.get("summary", {}).get(
                    "independent_process_count"
                )
                != REFERENCE_GT_RUN_COUNT
            ):
                raise RuntimeError(
                    "Passed reference pilot aggregate audit scene set mismatch: "
                    f"expected {expected_scenes}, got {audited_scenes}"
                )
            pilot_aggregate_audit = candidate
    dirty_diff = run_text(["git", "diff", "--binary", "HEAD"])
    dirty_patch_path = output_root / "provenance-dirty.patch"
    if dirty_diff and not dirty_diff.startswith("unavailable:"):
        dirty_patch_path.write_text(dirty_diff + "\n", encoding="utf-8")
    else:
        dirty_patch_path.unlink(missing_ok=True)
    command_logs = sorted(
        path
        for path in output_root.glob("commands-*.txt")
        if path.name != "commands-reference-gt.txt"
    )
    result_candidates = [
        output_root / "REPORT.zh-CN.md",
        output_root / "gpu-timing-summary.csv",
        output_root / "gpu-timing-per-repeat.csv",
        output_root / "gpu-timing-samples.csv",
        output_root / "variance-summary.csv",
        output_root / "variance-per-frame.csv",
        output_root / "direct-explicit-difference.csv",
        output_root / "analysis" / "comparison-manifest.json",
        *sorted((output_root / "analysis").glob("comparison-*.png")),
        *sorted((output_root / "analysis").glob("variance-*.png")),
    ]
    result_artifacts = sorted(path for path in result_candidates if path.is_file())
    nine_method_marker_count = sum(
        1
        for path in output_root.rglob("*.complete.json")
        if REFERENCE_GT_DIRECTORY not in path.parts
    )
    nine_method_marker_expected = len(SCENES) * (
        1
        + len(METHODS)
        * (1 + len(IMAGE_SEEDS) + TIMING_REPEATS)
    )
    reference_formal_marker_paths = [
        reference_gt_root(output_root)
        / "scenes"
        / scene.key
        / "runs"
        / f"frame-{frame}"
        / ".complete.json"
        for scene in SCENES
        for frame in REFERENCE_GT_FRAMES
    ]
    reference_pilot_marker_paths = [
        reference_gt_root(output_root)
        / "pilot"
        / scene.key
        / "runs"
        / f"frame-{frame}"
        / ".complete.json"
        for scene in SCENES
        for frame in REFERENCE_GT_FRAMES
    ]
    reference_formal_marker_count = sum(
        path.is_file() for path in reference_formal_marker_paths
    )
    reference_pilot_marker_count = sum(
        path.is_file() for path in reference_pilot_marker_paths
    )
    actual_formal_marker_paths = set(
        (reference_gt_root(output_root) / "scenes").rglob("*.complete.json")
    )
    actual_pilot_marker_paths = set(
        (reference_gt_root(output_root) / "pilot").rglob("*.complete.json")
    )
    if formal_aggregate_audit is not None and actual_formal_marker_paths != set(
        reference_formal_marker_paths
    ):
        raise RuntimeError(
            "Formal reference marker path set does not match the 12 selected poses"
        )
    if pilot_aggregate_audit is not None and actual_pilot_marker_paths != set(
        reference_pilot_marker_paths
    ):
        raise RuntimeError(
            "Pilot reference marker path set does not match the 12 selected poses"
        )
    reference_formal_marker_expected = (
        REFERENCE_GT_RUN_COUNT if formal_aggregate_audit is not None else 0
    )
    reference_pilot_marker_expected = (
        REFERENCE_GT_RUN_COUNT if pilot_aggregate_audit is not None else 0
    )
    payload = {
        "generated_at": datetime.now().astimezone().isoformat(),
        "protocol": {
            "scope": "nine-method-formal-benchmark",
            "scene_variant": "extended text glTF",
            "frames": FRAME_COUNT,
            "framerate": FRAMERATE,
            "warmup_frames": WARMUP_FRAMES,
            "image_seeds": list(seeds),
            "image_seed_policy": (
                "historical primary 20260804 plus seven frozen, widely "
                "separated 31-bit SHA-256-derived stream offsets; adjacent "
                "offsets are forbidden because ReSTIR sequences are frame-indexed"
            ),
            "primary_seed": PRIMARY_SEED,
            "samples_per_pixel": 1,
            "max_ray_depth": 4,
            "film": "point",
            "sampler": "uniform-random",
            "linear_rgb32_exr": True,
            "timing_repeats": TIMING_REPEATS,
            "timing_excluded_output_frames": sorted(TIMING_EXCLUDED_OUTPUT_FRAMES),
            "timing_measure": "Tauray DEVICE 0 end-to-end Vulkan timestamp span",
            "variance": (
                "unbiased statistical estimator of per-pixel sample variance "
                "across independent streams at matching scene time; this does "
                "not assert that a renderer is unbiased"
            ),
            "variance_signal": "linear Rec.709 luminance",
            "variance_estimator_relative_standard_error_normal_approximation": (
                math.sqrt(2.0 / (len(seeds) - 1)) if len(seeds) > 1 else None
            ),
            "image_method_order": (
                "historical eight-method batch used a complete 8x8 cyclic "
                "rotation; original SSC was appended later with the identical "
                "scene, seed, warmup, and camera protocol"
            ),
            "timing_method_order": (
                "three cyclic rotations across all nine methods per scene; "
                "not a complete Latin square"
            ),
            "seed_pairing": (
                "matched seed IDs across methods; RNG mappings differ, so this "
                "is not a common-random-number design"
            ),
            "experimental_spatial_modes": {
                "baseline-lattice": "no proposal-probability correction",
                "baseline-lattice-adaptive": "no proposal-probability correction",
            },
            "original_ssc": {
                "shading_rate": 0.70,
                "max_history": 0,
                "variance_interpretation": (
                    "cross-seed noise of the final reconstructed output after "
                    "per-slot cache/history accumulation; not raw 1-spp sample "
                    "variance and not a bias measurement"
                ),
            },
        },
        "tauray": {
            "path": str(tauray.resolve()),
            "sha256": sha256(tauray),
            "repo": str(REPO_ROOT),
            "branch": run_text(["git", "branch", "--show-current"]),
            "head": run_text(["git", "rev-parse", "HEAD"]),
            "status": run_text(["git", "status", "--short"]),
            "tracked_diff_sha256": (
                sha256(dirty_patch_path) if dirty_patch_path.is_file() else None
            ),
            "tracked_diff_path": (
                str(dirty_patch_path.resolve()) if dirty_patch_path.is_file() else None
            ),
            "base_commit": "345175adb4985e000817335241c5292875f7bb4e",
            "text_gltf_reference_commit": "8f75f8ec7c01c6110bbba5336598f181508cfa0d",
        },
        "hardware": {
            "gpu": run_text(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"]),
            "python": sys.version,
        },
        "scenes": [
            {
                **asdict(scene),
                "path": str(scene.scene_path.resolve()),
                "sha256": sha256(scene.scene_path),
                "buffer_sha256": sha256(scene.scene_path.with_name("scene.bin")),
            }
            for scene in scenes
        ],
        "methods": [{**asdict(method), "arguments": list(method.arguments)} for method in methods],
        "source": {
            "benchmark_script_sha256": sha256(Path(__file__).resolve()),
            "camera_script_sha256": sha256(
                REPO_ROOT / "tools" / "ssc_dynamic_camera.py"
            ),
            "historical_eight_method_image_generator_script_sha256": (
                HISTORICAL_EIGHT_METHOD_IMAGE_GENERATOR_SCRIPT_SHA256
            ),
            "ssc_append_generator_script_sha256": (
                SSC_APPEND_AND_NINE_METHOD_TIMING_GENERATOR_SCRIPT_SHA256
            ),
            "nine_method_timing_generator_script_sha256": (
                SSC_APPEND_AND_NINE_METHOD_TIMING_GENERATOR_SCRIPT_SHA256
            ),
            "shader_tree_sha256": tree_sha256(
                str((REPO_ROOT / "shader").resolve())
            ),
            "reference_estimate_script_sha256": (
                sha256(REPO_ROOT / "tools" / "ssc_restir_reference_gt.py")
                if (REPO_ROOT / "tools" / "ssc_restir_reference_gt.py").is_file()
                else None
            ),
        },
        "command_logs": [
            {"path": str(path.resolve()), "sha256": sha256(path)}
            for path in command_logs
        ],
        "result_artifacts": [
            {"path": str(path.resolve()), "sha256": sha256(path)}
            for path in result_artifacts
        ],
        "completion_markers": {
            # Legacy fields retain their original nine-method-only semantics.
            "count": nine_method_marker_count,
            "expected": nine_method_marker_expected,
            "scope": "nine-method-only",
            "nine_method": {
                "count": nine_method_marker_count,
                "expected": nine_method_marker_expected,
            },
            "pilot": {
                "count": reference_pilot_marker_count,
                "expected": reference_pilot_marker_expected,
                "expected_basis": "passed pilot aggregate audit",
                "scope": "reference-selected-pose-runs",
            },
            "formal": {
                "count": reference_formal_marker_count,
                "expected": reference_formal_marker_expected,
                "expected_basis": "passed formal aggregate audit",
                "scope": "reference-selected-pose-runs",
            },
            "total": {
                "count": (
                    nine_method_marker_count
                    + reference_pilot_marker_count
                    + reference_formal_marker_count
                ),
                "expected": (
                    nine_method_marker_expected
                    + reference_pilot_marker_expected
                    + reference_formal_marker_expected
                ),
            },
        },
        "camera_manifest_path": str(CAMERA_MANIFEST.resolve()),
        "camera_manifest_sha256": sha256(CAMERA_MANIFEST),
        "camera_manifest": camera_manifest,
    }
    if reference_audit is not None:
        payload["reference_estimate"] = {
            "classification": (
                "high-sample visual reference estimate; not matched-integrand "
                "ground truth"
            ),
            "batch_relationship": (
                "independent append to the frozen nine-method image batch; "
                "excluded from timing, cross-seed variance, direct/explicit "
                "summaries, and quantitative bias claims"
            ),
            "animation_frame_count": FRAME_COUNT,
            "selected_frame_indices": list(REFERENCE_GT_FRAMES),
            "run_count": REFERENCE_GT_RUN_COUNT,
            "rendered_image_count": REFERENCE_GT_RUN_COUNT,
            "one_process_per_selected_pose": True,
            "pose_selection": (
                "each process advances the 60 Hz animation to its absolute "
                "target F0/F30/F59 with --frames=f+1 --skip-frames=f; skipped "
                "iterations are not rendered"
            ),
            "sample_stream": (
                "each fresh process starts sample counter zero; all selected "
                "poses deliberately reuse the fixed seed and [0,S) sample-"
                "index pattern without sharing radiance or renderer state"
            ),
            "aggregate_audit": {
                "path": str(
                    (reference_gt_root(output_root) / "audit.json").resolve()
                ),
                "sha256": sha256(reference_gt_root(output_root) / "audit.json"),
            },
            "provenance": (
                {
                    "path": str(reference_gt_provenance_path.resolve()),
                    "sha256": sha256(reference_gt_provenance_path),
                    "relationship": (
                        "separate reference-batch provenance; linked by hash "
                        "rather than embedded"
                    ),
                }
                if reference_gt_provenance_path.is_file()
                else None
            ),
            "pre_integration_nine_method_provenance": (
                {
                    "path": str(pre_integration_provenance_path.resolve()),
                    "sha256": sha256(pre_integration_provenance_path),
                    "relationship": (
                        "immutable snapshot of the nine-method root provenance "
                        "taken before reference integration"
                    ),
                }
                if pre_integration_provenance_path.is_file()
                else None
            ),
            "embedding_policy": (
                "reference audit/provenance/result artifacts are not embedded "
                "in this root provenance and are not duplicated in its "
                "result_artifacts"
            ),
        }
    output_root.mkdir(parents=True, exist_ok=True)
    atomic_write_json(output_root / "provenance.json", payload)


def write_invocation(output_root: Path, args: argparse.Namespace) -> None:
    now = datetime.now().astimezone()
    path = (
        output_root
        / "invocations"
        / f"{now.strftime('%Y%m%dT%H%M%S.%f%z')}-{args.phase}.json"
    )
    atomic_write_json(
        path,
        {
            "started_at": now.isoformat(),
            "phase": args.phase,
            "argv": sys.argv,
            "benchmark_script_sha256": sha256(Path(__file__).resolve()),
            "head": run_text(["git", "rev-parse", "HEAD"]),
            "tracked_status": run_text(
                ["git", "status", "--short", "--untracked-files=no"]
            ),
        },
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "phase",
        choices=(
            "smoke",
            "geometry",
            "images",
            "timing",
            "analyze",
            "all",
        ),
    )
    parser.add_argument("--tauray", type=Path, default=DEFAULT_TAURAY)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--scene", action="append", dest="scenes")
    parser.add_argument("--method", action="append", dest="methods")
    parser.add_argument("--seed", action="append", type=int, dest="seeds")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    scenes = select(SCENES, args.scenes, "scene")
    methods = select(METHODS, args.methods, "method")
    seeds = tuple(args.seeds) if args.seeds else IMAGE_SEEDS
    if args.phase in ("analyze", "all") and (
        tuple(scenes) != SCENES
        or tuple(methods) != METHODS
        or tuple(seeds) != IMAGE_SEEDS
    ):
        raise RuntimeError(
            "Formal analyze/all requires the frozen "
            "four scenes, all nine methods, and the ordered eight-seed set"
        )
    validate_inputs(args.tauray, scenes)
    args.output.mkdir(parents=True, exist_ok=True)
    write_invocation(args.output, args)
    if args.phase == "smoke":
        smoke(args.output, args.tauray, scenes, methods, args.force)
    elif args.phase == "geometry":
        render_geometry_masks(args.output, args.tauray, scenes, args.force)
    elif args.phase == "images":
        render_images(
            args.output,
            args.tauray,
            scenes,
            methods,
            seeds,
            args.force,
        )
    elif args.phase == "timing":
        render_timings(args.output, args.tauray, scenes, methods, args.force)
    elif args.phase == "analyze":
        analyze(args.output, args.tauray, scenes, methods, seeds)
        write_provenance(args.output, args.tauray, scenes, methods, seeds)
    else:
        smoke(args.output, args.tauray, scenes, methods, args.force)
        render_geometry_masks(args.output, args.tauray, scenes, args.force)
        render_images(
            args.output,
            args.tauray,
            scenes,
            methods,
            seeds,
            args.force,
        )
        render_timings(args.output, args.tauray, scenes, methods, args.force)
        analyze(args.output, args.tauray, scenes, methods, seeds)
        write_provenance(args.output, args.tauray, scenes, methods, seeds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
