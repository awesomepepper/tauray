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


def scene_exposure(scene: SceneSpec, output_root: Path, methods, np, pyexr) -> float:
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


def create_comparison_sheets(output_root, scenes, methods, np, pyexr, Image, ImageDraw, ImageFont):
    paths = []
    for scene in scenes:
        exposure = scene_exposure(scene, output_root, methods, np, pyexr)
        target_width = 320
        target_height = round(scene.height * target_width / scene.width)
        label_height = 52
        frame_label_width = 78
        title_height = 58
        canvas = Image.new(
            "RGB",
            (
                frame_label_width + target_width * len(methods),
                title_height + (target_height + label_height) * len(SELECTED_FRAMES),
            ),
            (20, 23, 29),
        )
        draw = ImageDraw.Draw(canvas)
        title_font = font(ImageFont, 24)
        label_font = font(ImageFont, 15)
        draw.text(
            (14, 14),
            f"{scene.label} · moving camera · linear RGB32 source · shared display exposure {exposure:.3g}",
            font=title_font,
            fill=(242, 244, 248),
        )
        for column, method in enumerate(methods):
            x = frame_label_width + column * target_width
            draw.rectangle((x, title_height, x + target_width, title_height + label_height), fill=(32, 37, 47))
            draw.multiline_text((x + 8, title_height + 7), method.label, font=label_font, fill=(240, 242, 246), spacing=2)
        for row, frame in enumerate(SELECTED_FRAMES):
            y = title_height + label_height + row * (target_height + label_height)
            draw.text((9, y + target_height // 2 - 10), f"F{frame}", font=title_font, fill=(221, 226, 235))
            for column, method in enumerate(methods):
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
                tile = Image.fromarray(display_map(rgb, exposure, np), "RGB")
                tile = tile.resize((target_width, target_height), Image.Resampling.LANCZOS)
                canvas.paste(tile, (frame_label_width + column * target_width, y))
        path = output_root / "analysis" / f"comparison-{scene.key}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(path)
        paths.append(path)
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
    lines = [
        "# SSC-ReSTIR V1 动态相机测试",
        "",
        f"生成时间：{datetime.now().astimezone().isoformat()}",
        "",
        "四个输入均为 `*_extended.gltf`，每段动画 60 帧/60 Hz，正式输出前静止预热 16 帧。画质统计使用 8 个独立随机流，在相同场景时间逐像素计算无偏样本方差；相机运动本身不进入方差。各方法使用匹配的 seed ID，但不同 renderer 的 RNG 映射不同，因此这不是 common-random-number 设计。历史八方法图像批次采用完整 8×8 循环轮换，Original SSC 随后以相同场景、seed、预热和相机协议独立追加。性能数据则将全部九方法重新进行 3 次循环轮换（不是完整 Latin square），并剔除输出帧 0–4 与 58–59。",
        "",
        "GPU 时间是 Tauray Vulkan 时间戳给出的 `DEVICE 0` 端到端帧跨度。汇总 spread 同时包含动画帧难度变化与三次运行抖动，逐次统计另见 CSV。方差为线性 Rec.709 亮度方差；它衡量随机噪声，不衡量偏差。这里的“无偏”只描述样本方差估计量，不表示 renderer 无偏。N=8 是筛选级估计，正态近似下方差估计的相对标准误约为 sqrt(2/7)=53%，因此不把细小方差差异解释为统计显著。",
        "",
        "Original SSC 使用 adaptive shading rate 0.70 与 `max-history=0`。其跨 seed 方差衡量经过 per-slot cache/history 累积后的最终 reconstruction 输出噪声，不是 raw 1-spp sample variance，也不衡量 bias。",
        "",
        "`baseline-lattice` 与 `baseline-lattice-adaptive`（Mode 2/3）没有 proposal-probability correction，属于 experimental 模式，不作严格无偏声明。",
        "",
    ]
    for scene in scenes:
        lines.extend([f"## {scene.label} ({scene.width}×{scene.height})", "", "下表方差列采用 first-hit geometry mask；包含背景的完整口径保留在 CSV。", "", "| 方法 | GPU median (ms) | GPU mean (ms) | GPU p95 (ms) | 几何区亮度方差均值 | 几何区 RMS 噪声标准差 | 几何区相对标准差 |", "|---|---:|---:|---:|---:|---:|---:|"])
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
                "",
            ]
        )
    exact = all(bool(row["exact"]) for row in direct_rows)
    lines.extend([
        "## 一致性与数据文件",
        "",
        f"同一 spatial mode 下 direct/explicit 在 8 seeds × 60 帧上逐分量精确一致：**{'是' if exact else '否'}**。两者从相同首帧出发后可因执行次序和时域反馈形成不同随机轨迹；这里报告实测差异，不预设 5e-4 等价门槛。具体数值见差异 CSV。",
        "",
        "- `gpu-timing-summary.csv` / `gpu-timing-per-repeat.csv` / `gpu-timing-samples.csv`：汇总、逐次及全部 GPU 时间样本。",
        "- `variance-summary.csv` / `variance-per-frame.csv`：汇总及逐帧独立种子方差，同时包含 full-frame 与 first-hit geometry-mask 两套口径。",
        "- `direct-explicit-difference.csv`：Update List 两种执行路径的实测轨迹差异。",
        "- `provenance.json`：可执行文件、提交、场景、相机、命令与硬件来源。",
        "",
    ])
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
    comparison_paths = create_comparison_sheets(output_root, scenes, methods, np, pyexr, Image, ImageDraw, ImageFont)
    variance_paths = create_variance_sheets(output_root, scenes, methods, np, pyexr, Image, ImageDraw, ImageFont)
    write_report(output_root, scenes, methods, timing_summary, variance_summary, direct_rows, comparison_paths, variance_paths)


def write_provenance(output_root: Path, tauray: Path, scenes, methods, seeds) -> None:
    camera_manifest = json.loads(CAMERA_MANIFEST.read_text(encoding="utf-8"))
    dirty_diff = run_text(["git", "diff", "--binary", "HEAD"])
    dirty_patch_path = output_root / "provenance-dirty.patch"
    if dirty_diff and not dirty_diff.startswith("unavailable:"):
        dirty_patch_path.write_text(dirty_diff + "\n", encoding="utf-8")
    else:
        dirty_patch_path.unlink(missing_ok=True)
    command_logs = sorted(output_root.glob("commands-*.txt"))
    result_candidates = [
        output_root / "REPORT.zh-CN.md",
        output_root / "gpu-timing-summary.csv",
        output_root / "gpu-timing-per-repeat.csv",
        output_root / "gpu-timing-samples.csv",
        output_root / "variance-summary.csv",
        output_root / "variance-per-frame.csv",
        output_root / "direct-explicit-difference.csv",
        *sorted((output_root / "analysis").glob("comparison-*.png")),
        *sorted((output_root / "analysis").glob("variance-*.png")),
    ]
    result_artifacts = sorted(path for path in result_candidates if path.is_file())
    payload = {
        "generated_at": datetime.now().astimezone().isoformat(),
        "protocol": {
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
            "count": sum(
                1 for _ in output_root.rglob("*.complete.json")
            ),
            "expected": len(scenes)
            * (1 + len(methods) * (1 + len(seeds) + TIMING_REPEATS)),
        },
        "camera_manifest_path": str(CAMERA_MANIFEST.resolve()),
        "camera_manifest_sha256": sha256(CAMERA_MANIFEST),
        "camera_manifest": camera_manifest,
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
    parser.add_argument("phase", choices=("smoke", "geometry", "images", "timing", "analyze", "all"))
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
            "Formal analyze/all requires the frozen four scenes, all nine "
            "methods, and the ordered eight-seed set"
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
