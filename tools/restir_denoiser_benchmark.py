"""Render and analyze the extended-scene Tauray ReSTIR denoiser benchmark.

The benchmark renders same-resolution 16384-spp reference-preset images, six
current ReSTIR variants, and Vulkan DEVICE 0 frame timings.  Every phase is
resumable.  Analysis creates native-pixel comparison sheets and keeps PSNR/GPU
timing data in separate CSV/JSON/Markdown files.

Analysis requires NumPy and Pillow.  On the development machine they are
available in the weight-sharing training virtual environment.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import statistics
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable, Sequence


REPO_ROOT = Path(r"C:\code\tauray-restir-vr-oidn")
SCENE_ROOT = Path(r"C:\code\scene\gltf-research-scenes\scenes")
DEFAULT_OUTPUT_ROOT = (
    REPO_ROOT
    / "result"
    / "restir-denoiser-comparison-extended-temporal-20260820"
)
DEFAULT_TAURAY = REPO_ROOT / "build" / "oidn-nrd" / "tauray.exe"

WSKP_MODEL = REPO_ROOT / "data" / "wskp" / "kitchen-extended-restir-temporal-v5.wskp"
MRWSKP_MODEL = (
    REPO_ROOT / "data" / "mrwskp" / "kitchen-extended-restir-temporal-v5.mrwskp"
)

ENGINE_BINARY_COMMIT = "068addf365b7e022f50dcd49f076bcde08812941"
ENGINE_BINARY_SHA256 = (
    "4f98b724561a7da43f0fd1fd91b8cc1123324623e17b8336b2a6075837a7e614"
)
REFERENCE_SEED = 20260821
REFERENCE_SPP = 16384
IMAGE_SEED = 20260818
IMAGE_WARMUP_FRAMES = 32
IMAGE_FRAMES = 8
TIMING_WARMUP_FRAMES = 32
TIMING_FRAMES = 64
TIMING_REPEATS = 3
RAW_BYTES_PER_PIXEL = 16  # Tauray raw output is little-endian RGBA32F.


@dataclass(frozen=True)
class SceneSpec:
    key: str
    label: str
    width: int
    height: int
    scene_relative: str

    @property
    def scene_path(self) -> Path:
        return SCENE_ROOT / self.scene_relative

    def reference_path(self, output_root: Path) -> Path:
        return output_root / self.key / "reference-preset-16384" / "reference_0.raw"


@dataclass(frozen=True)
class MethodSpec:
    key: str
    label: str
    short_label: str
    color: tuple[int, int, int]
    arguments: tuple[str, ...]


SCENES = (
    SceneSpec(
        "cornell-box",
        "Cornell Box",
        1024,
        1024,
        r"cornell-box\gltf\cornell_box_extended.gltf",
    ),
    SceneSpec(
        "modern-hall",
        "Modern Hall",
        1024,
        1024,
        r"modern-hall\gltf\modern_hall_extended.gltf",
    ),
    SceneSpec(
        "kitchen",
        "Kitchen",
        1280,
        720,
        r"kitchen\gltf\kitchen_extended.gltf",
    ),
    SceneSpec(
        "bathroom",
        "Bathroom",
        1024,
        1024,
        r"bathroom\gltf\bathroom_extended.gltf",
    ),
    SceneSpec(
        "staircase",
        "Staircase",
        720,
        1280,
        r"staircase\gltf\staircase_extended.gltf",
    ),
    SceneSpec(
        "living-room-2",
        "Living Room 2",
        1280,
        720,
        r"living-room-2\gltf\living_room_2_extended.gltf",
    ),
)

METHODS = (
    MethodSpec(
        "none",
        "ReSTIR PT (no denoiser)",
        "No denoiser",
        (132, 144, 160),
        ("--denoiser=none", "--restir.demodulated-output=auto"),
    ),
    MethodSpec(
        "svgf",
        "ReSTIR + SVGF",
        "SVGF",
        (238, 154, 57),
        ("--denoiser=svgf", "--restir.demodulated-output=auto"),
    ),
    MethodSpec(
        "nrd",
        "ReSTIR + NRD RELAX",
        "NRD RELAX",
        (67, 190, 116),
        (
            "--denoiser=nrd",
            "--nrd.validation=off",
            "--restir.demodulated-output=auto",
        ),
    ),
    MethodSpec(
        "oidn",
        "ReSTIR + OIDN",
        "OIDN",
        (79, 154, 241),
        (
            "--denoiser=oidn",
            "--oidn.device=cuda",
            "--oidn.quality=balanced",
            "--restir.demodulated-output=auto",
        ),
    ),
    MethodSpec(
        "wskp",
        "ReSTIR + WSKP (temporal kitchen overfit)",
        "WSKP temporal",
        (186, 107, 237),
        (
            "--denoiser=wskp",
            f"--wskp-model={WSKP_MODEL}",
            "--wskp-input=bmfr-albedo-removed",
            "--wskp-output=full",
            "--wskp-temporal=on",
            "--wskp=0.0009,0.04,0.2,0.001",
            "--restir.demodulated-output=off",
        ),
    ),
    MethodSpec(
        "mrwskp",
        "ReSTIR + MR-WSKP (temporal kitchen overfit)",
        "MR-WSKP temporal",
        (237, 91, 111),
        (
            "--denoiser=mrwskp",
            f"--mrwskp-model={MRWSKP_MODEL}",
            "--mrwskp-temporal=on",
            "--mrwskp.albedo-epsilon=0.01",
            "--mrwskp.effective-albedo-threshold=0.001",
            "--wskp=0.0009,0.04,0.2,0.001",
            "--restir.demodulated-output=off",
        ),
    ),
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_text(command: Sequence[str], cwd: Path = REPO_ROOT) -> str:
    try:
        result = subprocess.run(
            list(command),
            cwd=cwd,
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


def validate_inputs(tauray: Path) -> None:
    required = [tauray, WSKP_MODEL, MRWSKP_MODEL]
    required.extend(scene.scene_path for scene in SCENES)
    missing = [path for path in required if not path.is_file()]
    if missing:
        raise RuntimeError("Missing benchmark inputs:\n" + "\n".join(map(str, missing)))
    actual_engine_hash = sha256(tauray)
    if actual_engine_hash != ENGINE_BINARY_SHA256:
        raise RuntimeError(
            "Tauray executable does not match the audited temporal-input build: "
            f"{actual_engine_hash} != {ENGINE_BINARY_SHA256}"
        )


def validate_references(output_root: Path) -> None:
    for scene in SCENES:
        path = scene.reference_path(output_root)
        if not path.is_file():
            raise RuntimeError(f"Missing same-resolution reference: {path}")
        expected = scene.width * scene.height * RAW_BYTES_PER_PIXEL
        actual = path.stat().st_size
        if actual != expected:
            raise RuntimeError(
                f"Reference size mismatch for {scene.key}: {actual} bytes, "
                f"expected {expected}"
            )


def common_arguments(
    scene: SceneSpec,
    frames: int,
    warmup_frames: int,
    filetype: str,
    headless_prefix: Path,
) -> list[str]:
    # This follows the ReSTIR signal used to retrain both kitchen-overfit
    # networks: 1 spp, full 8-bounce beauty, uniform random sampling,
    # temporal reuse and reconnection shift mapping.
    return [
        "--renderer=restir",
        "--devices=0",
        "--validation=off",
        "--display=headless",
        "--camera=Camera",
        f"--width={scene.width}",
        f"--height={scene.height}",
        f"--frames={frames}",
        f"--warmup-frames={warmup_frames}",
        "--samples-per-pixel=1",
        "--max-ray-depth=8",
        "--film=point",
        "--sampler=uniform-random",
        "--tri-light-mode=solid-angle",
        "--multiple-importance-sampling=power",
        "--sample-point-lights=1",
        "--sample-directional-lights=1",
        "--sample-emissive-triangles=1",
        "--sample-envmap=1",
        "--indirect-clamping=0",
        "--regularization=0",
        "--force-double-sided=on",
        "--gltf-pbrt-metadata-lights=on",
        "--restir.temporal-reuse=on",
        "--restir.canonical-samples=1",
        "--restir.spatial-samples=2",
        "--restir.passes=1",
        "--restir.sample-spatial-disk=on",
        "--restir.shift-mapping-type=reconnection-shift",
        "--restir.max-confidence=16",
        "--restir.assume-unchanged-acceleration-structures=on",
        f"--rng-seed={IMAGE_SEED}",
        "--accumulation=off",
        "--tonemap=linear",
        "--exposure=1",
        f"--filetype={filetype}",
        f"--headless={headless_prefix}",
    ]


def image_complete(root: Path, scene: SceneSpec) -> bool:
    expected_size = scene.width * scene.height * RAW_BYTES_PER_PIXEL
    return all(
        (root / f"frame_{frame}.raw").is_file()
        and (root / f"frame_{frame}.raw").stat().st_size == expected_size
        for frame in range(IMAGE_FRAMES)
    )


def reference_complete(output_root: Path, scene: SceneSpec) -> bool:
    path = scene.reference_path(output_root)
    expected_size = scene.width * scene.height * RAW_BYTES_PER_PIXEL
    return path.is_file() and path.stat().st_size == expected_size


FRAME_PATTERN = re.compile(r"^FRAME\s+(\d+):", re.MULTILINE)


def timing_complete(path: Path) -> bool:
    if not path.is_file():
        return False
    text = path.read_text(encoding="utf-8", errors="replace")
    expected_last = TIMING_WARMUP_FRAMES + TIMING_FRAMES - 1
    frames = [int(value) for value in FRAME_PATTERN.findall(text)]
    measured = [
        value
        for value in frames
        if TIMING_WARMUP_FRAMES <= value <= expected_last
    ]
    return len(measured) == TIMING_FRAMES and measured[-1] == expected_last


def invoke_tauray(
    tauray: Path,
    arguments: Sequence[str],
    log_path: Path,
    label: str,
    command_log,
) -> None:
    command = [str(tauray), *arguments]
    display = subprocess.list2cmdline(command)
    command_log.write(display + "\n")
    command_log.flush()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {label}", flush=True)
    started = time.perf_counter()
    with log_path.open("w", encoding="utf-8", errors="replace") as log:
        result = subprocess.run(
            command,
            cwd=REPO_ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    elapsed = time.perf_counter() - started
    if result.returncode != 0:
        tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-100:]
        raise RuntimeError(
            f"{label} failed with exit code {result.returncode}\n" + "\n".join(tail)
        )
    print(f"  completed in {elapsed:.2f} s", flush=True)


def select_scenes(keys: Sequence[str] | None) -> tuple[SceneSpec, ...]:
    if not keys:
        return SCENES
    wanted = set(keys)
    result = tuple(scene for scene in SCENES if scene.key in wanted)
    unknown = wanted - {scene.key for scene in result}
    if unknown:
        raise RuntimeError(f"Unknown scene(s): {', '.join(sorted(unknown))}")
    return result


def select_methods(keys: Sequence[str] | None) -> tuple[MethodSpec, ...]:
    if not keys:
        return METHODS
    wanted = set(keys)
    result = tuple(method for method in METHODS if method.key in wanted)
    unknown = wanted - {method.key for method in result}
    if unknown:
        raise RuntimeError(f"Unknown method(s): {', '.join(sorted(unknown))}")
    return result


def render_benchmark(
    output_root: Path,
    tauray: Path,
    scenes: Sequence[SceneSpec],
    methods: Sequence[MethodSpec],
    render_references: bool,
    render_images: bool,
    render_timings: bool,
    force: bool,
) -> None:
    output_root.mkdir(parents=True, exist_ok=True)
    command_path = output_root / "commands.txt"
    with command_path.open("w", encoding="utf-8") as command_log:
        command_log.write(
            f"# Generated {datetime.now().astimezone().isoformat()}\n"
            "# High-resolution same-size references and ReSTIR candidates.\n"
        )
        for scene_index, scene in enumerate(scenes):
            scene_root = output_root / scene.key
            if render_references:
                reference_root = scene_root / "reference-preset-16384"
                prefix = reference_root / "reference_"
                log_path = reference_root / "render.log"
                arguments = [
                    "--preset=reference",
                    "--samples-per-pixel=16384",
                    "--devices=0",
                    "--validation=off",
                    "--display=headless",
                    "--camera=Camera",
                    f"--width={scene.width}",
                    f"--height={scene.height}",
                    "--frames=1",
                    "--progress=on",
                    "--samples-per-pass=8",
                    f"--rng-seed={REFERENCE_SEED}",
                    "--force-double-sided=on",
                    "--gltf-pbrt-metadata-lights=on",
                    "--tonemap=linear",
                    "--exposure=1",
                    "--filetype=raw",
                    f"--headless={prefix}",
                    str(scene.scene_path),
                ]
                if not force and reference_complete(output_root, scene):
                    command_log.write(
                        "# SKIP complete: "
                        + subprocess.list2cmdline([str(tauray), *arguments])
                        + "\n"
                    )
                    print(f"[skip] {scene.key} reference 16384 spp", flush=True)
                else:
                    invoke_tauray(
                        tauray,
                        arguments,
                        log_path,
                        f"{scene.key} reference preset 16384 spp",
                        command_log,
                    )
            if render_images:
                # Rotate only the non-timing order.  It has no effect on the
                # deterministic outputs, but exercises every integration early.
                ordered = tuple(methods[scene_index % len(methods) :]) + tuple(
                    methods[: scene_index % len(methods)]
                )
                for method in ordered:
                    image_root = scene_root / "images" / method.key
                    prefix = image_root / "frame_"
                    log_path = image_root / "render.log"
                    arguments = [
                        *common_arguments(
                            scene, IMAGE_FRAMES, IMAGE_WARMUP_FRAMES, "raw", prefix
                        ),
                        *method.arguments,
                        str(scene.scene_path),
                    ]
                    if not force and image_complete(image_root, scene):
                        command_log.write(
                            "# SKIP complete: " + subprocess.list2cmdline([str(tauray), *arguments]) + "\n"
                        )
                        print(f"[skip] {scene.key} images {method.key}", flush=True)
                    else:
                        invoke_tauray(
                            tauray,
                            arguments,
                            log_path,
                            f"{scene.key} image sequence {method.key}",
                            command_log,
                        )

            if render_timings:
                for repeat in range(TIMING_REPEATS):
                    offset = (repeat + scene_index) % len(methods)
                    ordered = tuple(methods[offset:]) + tuple(methods[:offset])
                    for method in ordered:
                        timing_root = scene_root / "timing" / method.key
                        timing_path = timing_root / f"timing_{repeat}.log"
                        render_log = timing_root / f"render_{repeat}.log"
                        prefix = timing_root / f"discard_{repeat}_"
                        arguments = [
                            *common_arguments(
                                scene,
                                TIMING_FRAMES,
                                TIMING_WARMUP_FRAMES,
                                "none",
                                prefix,
                            ),
                            *method.arguments,
                            "--timing=on",
                            f"--timing-output={timing_path}",
                            "--silent=on",
                            str(scene.scene_path),
                        ]
                        if not force and timing_complete(timing_path):
                            command_log.write(
                                "# SKIP complete: "
                                + subprocess.list2cmdline([str(tauray), *arguments])
                                + "\n"
                            )
                            print(
                                f"[skip] {scene.key} timing {method.key} repeat {repeat}",
                                flush=True,
                            )
                        else:
                            invoke_tauray(
                                tauray,
                                arguments,
                                render_log,
                                f"{scene.key} timing {method.key} repeat {repeat}",
                                command_log,
                            )


def write_provenance(output_root: Path, tauray: Path) -> None:
    references = []
    for scene in SCENES:
        path = scene.reference_path(output_root)
        references.append(
            {
                "scene": scene.key,
                "path": str(path),
                "width": scene.width,
                "height": scene.height,
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
        )
    payload = {
        "generated_at": datetime.now().astimezone().isoformat(),
        "benchmark": {
            "scene_variant": "extended",
            "candidate_renderer": "ReSTIR PT",
            "candidate_spp": 1,
            "candidate_seed": IMAGE_SEED,
            "candidate_sampler": "uniform-random",
            "max_ray_depth": 8,
            "gltf_pbrt_metadata_lights": True,
            "restir_temporal_reuse": True,
            "restir_canonical_samples": 1,
            "restir_spatial_samples": 2,
            "restir_shift_mapping": "reconnection-shift",
            "image_warmup_frames": IMAGE_WARMUP_FRAMES,
            "image_frames": IMAGE_FRAMES,
            "timing_warmup_frames": TIMING_WARMUP_FRAMES,
            "timing_frames_per_repeat": TIMING_FRAMES,
            "timing_repeats": TIMING_REPEATS,
        },
        "tauray": {
            "repo": str(REPO_ROOT),
            "branch": run_text(["git", "branch", "--show-current"]),
            "repo_head_at_run": run_text(["git", "rev-parse", "HEAD"]),
            "engine_binary_commit": ENGINE_BINARY_COMMIT,
            "engine_binary_sha256": ENGINE_BINARY_SHA256,
            "status": run_text(["git", "status", "--short"]),
            "executable": str(tauray),
            "executable_sha256": sha256(tauray),
        },
        "hardware": {
            "gpu": run_text(
                [
                    "nvidia-smi",
                    "--query-gpu=name,driver_version,memory.total",
                    "--format=csv,noheader",
                ]
            ),
            "python": sys.version,
        },
        "references": {
            "generated_for_this_resolution": True,
            "same_executable_as_candidates": True,
            "engine_binary_commit": ENGINE_BINARY_COMMIT,
            "seed": REFERENCE_SEED,
            "spp": REFERENCE_SPP,
            "preset": {
                "renderer": "path-tracer",
                "film": "blackman-harris",
                "max_ray_depth": 8,
                "sampler": "uniform-random",
                "tri_light_mode": "hybrid",
                "gltf_pbrt_metadata_lights": True,
            },
            "files": references,
        },
        "models": {
            "wskp": {
                "path": str(WSKP_MODEL),
                "sha256": sha256(WSKP_MODEL),
                "training_run": (
                    "gltf-restir-wskp-temporal-ab-"
                    "v5-extended-restir-temporal-20260820-reference-fixed"
                ),
                "training_scene": "kitchen_extended",
                "temporal": True,
                "temporal_input": "direct internal RGBA32F accumulated C",
                "contract": "legacy-bmfr / bmfr-albedo-removed / full output",
            },
            "mrwskp": {
                "path": str(MRWSKP_MODEL),
                "sha256": sha256(MRWSKP_MODEL),
                "training_run": (
                    "tauray-mrwskp-kitchen-temporal-"
                    "v5-extended-restir-temporal-20260820"
                ),
                "training_scene": "kitchen_extended",
                "temporal": True,
                "temporal_input": "direct internal RGBA32F accumulated C",
                "contract": "Tungsten three-level MR-WSKP, Aeff modulation",
                "effective_albedo_threshold": 0.001,
                "albedo_epsilon": 0.01,
            },
        },
        "scenes": [asdict(scene) for scene in SCENES],
        "methods": [
            {
                "key": method.key,
                "label": method.label,
                "arguments": list(method.arguments),
            }
            for method in METHODS
        ],
    }
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "provenance.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


@dataclass
class TimingRecord:
    frame: int
    gpu_ms: float | None = None
    host_ms: float | None = None
    stages: dict[str, float] | None = None


def parse_timing(path: Path) -> list[TimingRecord]:
    frame_pattern = re.compile(r"^FRAME\s+(\d+):")
    device_pattern = re.compile(r"^\s*DEVICE\s+0:\s+([0-9.eE+-]+)\s+ms")
    host_pattern = re.compile(r"^\s*HOST:\s+([0-9.eE+-]+)\s+ms")
    stage_pattern = re.compile(r"^\s*\[([^]]+)]\s+([0-9.eE+-]+)\s+ms")
    records: list[TimingRecord] = []
    current: TimingRecord | None = None
    in_device = False
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = frame_pattern.match(line)
        if match:
            current = TimingRecord(frame=int(match.group(1)), stages={})
            records.append(current)
            in_device = False
            continue
        if current is None:
            continue
        match = device_pattern.match(line)
        if match:
            current.gpu_ms = float(match.group(1))
            in_device = True
            continue
        match = host_pattern.match(line)
        if match:
            current.host_ms = float(match.group(1))
            in_device = False
            continue
        match = stage_pattern.match(line)
        if match and in_device and current.stages is not None:
            current.stages[match.group(1)] = float(match.group(2))
    return records


def percentile(values: Sequence[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = max(0.0, min(1.0, fraction)) * (len(ordered) - 1)
    low = math.floor(position)
    high = math.ceil(position)
    if low == high:
        return ordered[low]
    alpha = position - low
    return ordered[low] * (1.0 - alpha) + ordered[high] * alpha


def load_analysis_dependencies():
    try:
        import numpy as np
        from PIL import Image, ImageDraw, ImageFont
    except ImportError as error:
        raise RuntimeError(
            "Analysis requires NumPy and Pillow. Run this tool with "
            r"C:\code\weight-sharing-kernel-prediction-denoising\.venv\Scripts\python.exe"
        ) from error
    return np, Image, ImageDraw, ImageFont


def load_raw(path: Path, scene: SceneSpec, np):
    expected = scene.width * scene.height * 4
    image = np.fromfile(path, dtype="<f4")
    if image.size != expected:
        raise RuntimeError(f"{path}: got {image.size} floats, expected {expected}")
    image = image.reshape(scene.height, scene.width, 4)
    if not np.isfinite(image).all():
        bad = int(np.size(image) - np.count_nonzero(np.isfinite(image)))
        raise RuntimeError(f"{path}: contains {bad} non-finite values")
    return image


def choose_exposure(reference_rgb, np) -> tuple[float, float]:
    positive = np.maximum(reference_rgb.astype(np.float64), 0.0)
    luminance = (
        0.2126 * positive[..., 0]
        + 0.7152 * positive[..., 1]
        + 0.0722 * positive[..., 2]
    )
    values = luminance[luminance > 1.0e-8]
    if values.size == 0:
        return 1.0, 0.0
    q75 = float(np.quantile(values, 0.75))
    exposure = min(10000.0, max(0.01, 1.0 / max(3.0 * q75, 1.0e-8)))
    return exposure, q75


def tone_map_u8(rgb, exposure: float, np):
    linear = np.maximum(rgb.astype(np.float64), 0.0) * exposure
    mapped = linear / (1.0 + linear)
    srgb = np.where(
        mapped <= 0.0031308,
        12.92 * mapped,
        1.055 * np.power(mapped, 1.0 / 2.4) - 0.055,
    )
    return np.rint(np.clip(srgb, 0.0, 1.0) * 255.0).astype(np.uint8)


def image_metrics(candidate, reference, candidate_display, reference_display, np) -> dict[str, float]:
    display_delta = (
        candidate_display.astype(np.float64) - reference_display.astype(np.float64)
    ) / 255.0
    display_mse = float(np.mean(np.square(display_delta)))
    lhs = np.maximum(candidate.astype(np.float64), 0.0)
    rhs = np.maximum(reference.astype(np.float64), 0.0)
    delta = lhs - rhs
    rmse = float(np.sqrt(np.mean(np.square(delta))))
    reference_rms = float(np.sqrt(np.mean(np.square(rhs))))
    return {
        "psnr_db": math.inf if display_mse == 0.0 else -10.0 * math.log10(display_mse),
        "display_rmse": math.sqrt(display_mse),
        "display_mae": float(np.mean(np.abs(display_delta))),
        "linear_hdr_nrmse": rmse / max(reference_rms, 1.0e-12),
        "linear_hdr_relative_l1": float(np.sum(np.abs(delta)))
        / max(float(np.sum(np.abs(rhs))), 1.0e-12),
    }


def write_csv(path: Path, rows: Sequence[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def load_font(ImageFont, size: int, bold: bool = False):
    candidates = (
        Path(r"C:\Windows\Fonts\msyhbd.ttc") if bold else Path(r"C:\Windows\Fonts\msyh.ttc"),
        Path(r"C:\Windows\Fonts\seguisb.ttf") if bold else Path(r"C:\Windows\Fonts\segoeui.ttf"),
        Path(r"C:\Windows\Fonts\arialbd.ttf") if bold else Path(r"C:\Windows\Fonts\arial.ttf"),
    )
    for path in candidates:
        if path.is_file():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def create_scene_comparison(
    output_root: Path,
    scene: SceneSpec,
    snapshots: dict[str, object],
    reference_image,
    Image,
    ImageDraw,
    ImageFont,
) -> Path:
    gutter = 8
    title_height = 54
    label_height = 44
    panels = [method.key for method in METHODS] + ["reference"]
    width = len(panels) * scene.width + (len(panels) - 1) * gutter
    height = title_height + label_height + scene.height
    canvas = Image.new("RGB", (width, height), (18, 21, 27))
    draw = ImageDraw.Draw(canvas)
    title_font = load_font(ImageFont, 25, bold=True)
    label_font = load_font(ImageFont, 17, bold=True)
    draw.text(
        (18, 12),
        f"{scene.label} · {scene.width}×{scene.height} native-resolution panels · no resampling",
        font=title_font,
        fill=(240, 243, 248),
    )
    for column, key in enumerate(panels):
        x = column * (scene.width + gutter)
        if key == "reference":
            image = reference_image
            heading = "16384-spp reference preset"
            color = (224, 224, 224)
        else:
            method = next(item for item in METHODS if item.key == key)
            image = snapshots[key]
            heading = method.label
            color = method.color
        if image.size != (scene.width, scene.height):
            raise RuntimeError(
                f"{scene.key}/{key}: got display image {image.size}, expected "
                f"{scene.width}x{scene.height}"
            )
        draw.rectangle((x, title_height, x + scene.width, title_height + label_height), fill=(28, 32, 41))
        draw.text((x + 10, title_height + 10), heading, font=label_font, fill=color)
        canvas.paste(image, (x, title_height + label_height))
    path = output_root / "comparison" / scene.key / "comparison.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path, optimize=True)
    return path


def create_native_contact_sheet(
    output_root: Path,
    scene_images: dict[tuple[str, str], object],
    Image,
    ImageDraw,
    ImageFont,
) -> Path:
    columns = [method.key for method in METHODS] + ["reference"]
    left = 184
    gutter = 8
    title_height = 66
    label_height = 40
    row_gap = 12
    content_width = max(
        len(columns) * scene.width + (len(columns) - 1) * gutter
        for scene in SCENES
    )
    width = left + content_width
    height = title_height + sum(
        label_height + scene.height + row_gap for scene in SCENES
    )
    canvas = Image.new(
        "RGB", (width, height), (17, 20, 26)
    )
    draw = ImageDraw.Draw(canvas)
    title_font = load_font(ImageFont, 25, bold=True)
    header_font = load_font(ImageFont, 15, bold=True)
    scene_font = load_font(ImageFont, 20, bold=True)
    draw.text(
        (18, 15),
        "Native-resolution ReSTIR PT denoiser comparison · source pixels preserved 1:1",
        font=title_font,
        fill=(240, 243, 248),
    )
    y = title_height
    for scene in SCENES:
        row_height = label_height + scene.height
        draw.rectangle((0, y, canvas.width, y + row_height), fill=(23, 27, 35))
        draw.multiline_text(
            (16, y + label_height + max(8, scene.height // 2 - 30)),
            f"{scene.label}\n{scene.width}×{scene.height}",
            font=scene_font,
            fill=(232, 236, 243),
            spacing=5,
        )
        x = left
        for key in columns:
            source = scene_images[(scene.key, key)]
            if source.size != (scene.width, scene.height):
                raise RuntimeError(
                    f"{scene.key}/{key}: got display image {source.size}, expected "
                    f"{scene.width}x{scene.height}"
                )
            if key == "reference":
                label = "Reference · 16384 spp"
                color = (225, 225, 225)
            else:
                method = next(item for item in METHODS if item.key == key)
                label = method.short_label
                color = method.color
            draw.rectangle(
                (x, y, x + scene.width, y + label_height),
                fill=(28, 32, 41),
            )
            draw.text((x + 9, y + 9), label, font=header_font, fill=color)
            canvas.paste(source, (x, y + label_height))
            x += scene.width + gutter
        y += row_height + row_gap
    path = output_root / "comparison_all.png"
    canvas.save(path, optimize=True)
    return path


def analyze_benchmark(output_root: Path) -> None:
    np, Image, ImageDraw, ImageFont = load_analysis_dependencies()
    frame_rows: list[dict] = []
    quality_rows: list[dict] = []
    timing_repeat_rows: list[dict] = []
    timing_rows: list[dict] = []
    reference_rows: list[dict] = []
    scene_images: dict[tuple[str, str], object] = {}
    quality_lookup: dict[tuple[str, str], dict] = {}

    for scene in SCENES:
        reference_path = scene.reference_path(output_root)
        reference = load_raw(reference_path, scene, np)[..., :3]
        exposure, q75 = choose_exposure(reference, np)
        reference_display = tone_map_u8(reference, exposure, np)
        reference_image = Image.fromarray(reference_display, mode="RGB")
        reference_rows.append(
            {
                "scene": scene.key,
                "scene_label": scene.label,
                "width": scene.width,
                "height": scene.height,
                "reference_spp": REFERENCE_SPP,
                "reference_seed": REFERENCE_SEED,
                "engine_binary_commit": ENGINE_BINARY_COMMIT,
                "shared_exposure": exposure,
                "reference_luminance_q75": q75,
                "reference_path": str(reference_path),
                "reference_sha256": sha256(reference_path),
            }
        )
        reference_png = output_root / "comparison" / scene.key / "reference_16384spp.png"
        reference_png.parent.mkdir(parents=True, exist_ok=True)
        reference_image.save(reference_png, optimize=True)
        scene_images[(scene.key, "reference")] = reference_image
        snapshots: dict[str, object] = {}

        for method in METHODS:
            method_metrics: list[dict[str, float]] = []
            for frame in range(IMAGE_FRAMES):
                path = output_root / scene.key / "images" / method.key / f"frame_{frame}.raw"
                if not path.is_file():
                    raise RuntimeError(f"Missing candidate image: {path}")
                candidate = load_raw(path, scene, np)[..., :3]
                candidate_display = tone_map_u8(candidate, exposure, np)
                metrics = image_metrics(
                    candidate, reference, candidate_display, reference_display, np
                )
                method_metrics.append(metrics)
                frame_rows.append(
                    {
                        "scene": scene.key,
                        "scene_label": scene.label,
                        "method": method.key,
                        "method_label": method.label,
                        "frame": frame,
                        **metrics,
                    }
                )
                if frame == IMAGE_FRAMES - 1:
                    snapshot = Image.fromarray(candidate_display, mode="RGB")
                    snapshots[method.key] = snapshot
                    scene_images[(scene.key, method.key)] = snapshot
                    snapshot_path = output_root / "comparison" / scene.key / f"{method.key}_frame_7.png"
                    snapshot.save(snapshot_path, optimize=True)

            row = {
                "scene": scene.key,
                "scene_label": scene.label,
                "method": method.key,
                "method_label": method.label,
                "frames": IMAGE_FRAMES,
                "psnr_db_mean": statistics.fmean(item["psnr_db"] for item in method_metrics),
                "psnr_db_final": method_metrics[-1]["psnr_db"],
                "display_rmse_mean": statistics.fmean(item["display_rmse"] for item in method_metrics),
                "display_mae_mean": statistics.fmean(item["display_mae"] for item in method_metrics),
                "linear_hdr_nrmse_mean": statistics.fmean(item["linear_hdr_nrmse"] for item in method_metrics),
                "linear_hdr_relative_l1_mean": statistics.fmean(
                    item["linear_hdr_relative_l1"] for item in method_metrics
                ),
            }
            quality_rows.append(row)
            quality_lookup[(scene.key, method.key)] = row

    stage_summary: dict[str, dict[str, float]] = {}
    for scene in SCENES:
        for method in METHODS:
            all_gpu: list[float] = []
            all_host: list[float] = []
            stages: dict[str, list[float]] = {}
            for repeat in range(TIMING_REPEATS):
                path = output_root / scene.key / "timing" / method.key / f"timing_{repeat}.log"
                if not path.is_file():
                    raise RuntimeError(f"Missing timing log: {path}")
                records = [
                    record
                    for record in parse_timing(path)
                    if TIMING_WARMUP_FRAMES
                    <= record.frame
                    < TIMING_WARMUP_FRAMES + TIMING_FRAMES
                ]
                gpu = [record.gpu_ms for record in records if record.gpu_ms is not None]
                host = [record.host_ms for record in records if record.host_ms is not None]
                if len(gpu) != TIMING_FRAMES:
                    raise RuntimeError(
                        f"{path}: got {len(gpu)} measured GPU frames, expected {TIMING_FRAMES}"
                    )
                all_gpu.extend(float(value) for value in gpu)
                all_host.extend(float(value) for value in host)
                for record in records:
                    for name, value in (record.stages or {}).items():
                        stages.setdefault(name, []).append(value)
                timing_repeat_rows.append(
                    {
                        "scene": scene.key,
                        "scene_label": scene.label,
                        "method": method.key,
                        "method_label": method.label,
                        "repeat": repeat,
                        "frames": len(gpu),
                        "gpu_mean_ms": statistics.fmean(gpu),
                        "gpu_median_ms": statistics.median(gpu),
                        "gpu_p95_ms": percentile(gpu, 0.95),
                        "gpu_stddev_ms": statistics.pstdev(gpu),
                        "host_mean_ms": statistics.fmean(host) if host else math.nan,
                    }
                )
            timing_rows.append(
                {
                    "scene": scene.key,
                    "scene_label": scene.label,
                    "method": method.key,
                    "method_label": method.label,
                    "samples": len(all_gpu),
                    "gpu_mean_ms": statistics.fmean(all_gpu),
                    "gpu_median_ms": statistics.median(all_gpu),
                    "gpu_p95_ms": percentile(all_gpu, 0.95),
                    "gpu_min_ms": min(all_gpu),
                    "gpu_max_ms": max(all_gpu),
                    "gpu_stddev_ms": statistics.pstdev(all_gpu),
                    "host_mean_ms": statistics.fmean(all_host) if all_host else math.nan,
                    "fps": 1000.0 / statistics.fmean(all_gpu),
                    "gpu_overhead_vs_none_ms": 0.0,
                }
            )
            stage_summary[f"{scene.key}/{method.key}"] = {
                name: statistics.fmean(values) for name, values in sorted(stages.items())
            }

    timing_lookup = {(row["scene"], row["method"]): row for row in timing_rows}
    for scene in SCENES:
        baseline = float(timing_lookup[(scene.key, "none")]["gpu_mean_ms"])
        for method in METHODS:
            timing_lookup[(scene.key, method.key)]["gpu_overhead_vs_none_ms"] = (
                float(timing_lookup[(scene.key, method.key)]["gpu_mean_ms"]) - baseline
            )

    scene_lookup = {scene.key: scene for scene in SCENES}
    psnr_rows = [
        {
            "scene": row["scene"],
            "scene_label": row["scene_label"],
            "width": scene_lookup[row["scene"]].width,
            "height": scene_lookup[row["scene"]].height,
            "method": row["method"],
            "method_label": row["method_label"],
            "frames": row["frames"],
            "psnr_db_mean": row["psnr_db_mean"],
            "psnr_db_final": row["psnr_db_final"],
        }
        for row in quality_rows
    ]
    gpu_frame_time_rows = [
        {
            "scene": row["scene"],
            "scene_label": row["scene_label"],
            "width": scene_lookup[row["scene"]].width,
            "height": scene_lookup[row["scene"]].height,
            "method": row["method"],
            "method_label": row["method_label"],
            "samples": row["samples"],
            "gpu_mean_ms": row["gpu_mean_ms"],
            "gpu_median_ms": row["gpu_median_ms"],
            "gpu_p95_ms": row["gpu_p95_ms"],
            "gpu_stddev_ms": row["gpu_stddev_ms"],
            "fps": row["fps"],
            "gpu_overhead_vs_none_ms": row["gpu_overhead_vs_none_ms"],
        }
        for row in timing_rows
    ]

    write_csv(output_root / "quality_frame_metrics.csv", frame_rows)
    write_csv(output_root / "quality_summary.csv", quality_rows)
    write_csv(output_root / "timing_repeats.csv", timing_repeat_rows)
    write_csv(output_root / "timing_summary.csv", timing_rows)
    write_csv(output_root / "reference_sources.csv", reference_rows)
    write_csv(output_root / "psnr.csv", psnr_rows)
    write_csv(output_root / "gpu_frame_time.csv", gpu_frame_time_rows)

    scene_comparisons = []
    for scene in SCENES:
        scene_comparisons.append(
            str(
                create_scene_comparison(
                    output_root,
                    scene,
                    {method.key: scene_images[(scene.key, method.key)] for method in METHODS},
                    scene_images[(scene.key, "reference")],
                    Image,
                    ImageDraw,
                    ImageFont,
                )
            )
        )
    contact_sheet = create_native_contact_sheet(
        output_root,
        scene_images,
        Image,
        ImageDraw,
        ImageFont,
    )
    # Older revisions embedded metric charts in PNGs.  Metrics now live only
    # in independent data files and Markdown tables.
    for obsolete in ("quality_psnr.png", "performance_gpu_ms.png"):
        (output_root / obsolete).unlink(missing_ok=True)

    quality_means = {
        method.key: statistics.fmean(
            float(quality_lookup[(scene.key, method.key)]["psnr_db_mean"])
            for scene in SCENES
        )
        for method in METHODS
    }
    timing_means = {
        method.key: statistics.fmean(
            float(timing_lookup[(scene.key, method.key)]["gpu_mean_ms"])
            for scene in SCENES
        )
        for method in METHODS
    }
    summary = {
        "generated_at": datetime.now().astimezone().isoformat(),
        "metric_definition": {
            "primary_psnr": (
                "Per-scene reference-derived shared exposure, channel-wise Reinhard, "
                "sRGB, quantized RGB8; arithmetic mean of frame PSNR over 8 frames."
            ),
            "gpu_time": (
                "Tauray DEVICE 0 end-to-end frame time after 32 warmup frames; "
                "192 samples per scene/method (3 repeats x 64 frames)."
            ),
        },
        "quality": quality_rows,
        "timing": timing_rows,
        "reference_sources": reference_rows,
        "stage_gpu_mean_ms": stage_summary,
        "scene_arithmetic_means": {
            method.key: {
                "psnr_db": quality_means[method.key],
                "gpu_ms": timing_means[method.key],
                "fps_from_mean_ms": 1000.0 / timing_means[method.key],
            }
            for method in METHODS
        },
        "artifacts": {
            "native_resolution_contact_sheet": str(contact_sheet),
            "scene_comparisons": scene_comparisons,
            "psnr_csv": str(output_root / "psnr.csv"),
            "gpu_frame_time_csv": str(output_root / "gpu_frame_time.csv"),
            "metrics_markdown": str(output_root / "metrics.md"),
        },
    }
    (output_root / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    write_report(
        output_root,
        quality_lookup,
        timing_lookup,
        quality_means,
        timing_means,
    )
    write_metrics_markdown(
        output_root,
        quality_lookup,
        timing_lookup,
        quality_means,
        timing_means,
    )
    print(f"Analysis complete: {output_root}", flush=True)


def write_metrics_markdown(
    output_root: Path,
    quality_lookup: dict[tuple[str, str], dict],
    timing_lookup: dict[tuple[str, str], dict],
    quality_means: dict[str, float],
    timing_means: dict[str, float],
) -> None:
    lines = [
        "# PSNR 与 GPU 帧时数据",
        "",
        "本文件只包含独立指标数据；对比图片不嵌入 PSNR、GPU 帧时或 FPS。",
        "",
        "## PSNR",
        "",
        "单位：dB。数值为预热 32 帧后保存的 8 帧显示域 PSNR 算术均值；越高越好。",
        "",
        "| 场景（本轮指定分辨率） | "
        + " | ".join(method.short_label for method in METHODS)
        + " |",
        "|---|" + "---:|" * len(METHODS),
    ]
    for scene in SCENES:
        lines.append(
            f"| {scene.label} ({scene.width}×{scene.height}) | "
            + " | ".join(
                f"{quality_lookup[(scene.key, method.key)]['psnr_db_mean']:.2f}"
                for method in METHODS
            )
            + " |"
        )
    lines.extend(
        [
            "| 六场景算术均值 | "
            + " | ".join(f"{quality_means[method.key]:.2f}" for method in METHODS)
            + " |",
            "",
            "## GPU 帧时",
            "",
            "单位：ms。数值为预热 32 帧后 3 次×64 帧的 `DEVICE 0` 端到端 GPU 均值，共 192 个样本；越低越好。",
            "",
            "| 场景（本轮指定分辨率） | "
            + " | ".join(method.short_label for method in METHODS)
            + " |",
            "|---|" + "---:|" * len(METHODS),
        ]
    )
    for scene in SCENES:
        lines.append(
            f"| {scene.label} ({scene.width}×{scene.height}) | "
            + " | ".join(
                f"{timing_lookup[(scene.key, method.key)]['gpu_mean_ms']:.2f}"
                for method in METHODS
            )
            + " |"
        )
    lines.extend(
        [
            "| 六场景算术均值 | "
            + " | ".join(f"{timing_means[method.key]:.2f}" for method in METHODS)
            + " |",
            "",
            "逐方法的 final-frame PSNR、GPU median/p95/stddev、FPS 与相对无降噪开销分别见 `psnr.csv` 和 `gpu_frame_time.csv`。",
            "",
        ]
    )
    (output_root / "metrics.md").write_text("\n".join(lines), encoding="utf-8")


def write_report(
    output_root: Path,
    quality_lookup: dict[tuple[str, str], dict],
    timing_lookup: dict[tuple[str, str], dict],
    quality_means: dict[str, float],
    timing_means: dict[str, float],
) -> None:
    lines = [
        "# ReSTIR PT 实时降噪器六场景对比",
        "",
        f"生成时间：{datetime.now().astimezone().isoformat()}",
        "",
        "## 结论数据",
        "",
        "显示域 PSNR（dB，8 帧均值；越高越好）：",
        "",
        "| 场景 | " + " | ".join(method.short_label for method in METHODS) + " |",
        "|---|" + "---:|" * len(METHODS),
    ]
    for scene in SCENES:
        lines.append(
            "| "
            + scene.label
            + " | "
            + " | ".join(
                f"{quality_lookup[(scene.key, method.key)]['psnr_db_mean']:.2f}"
                for method in METHODS
            )
            + " |"
        )
    lines.append(
        "| 六场景算术均值 | "
        + " | ".join(f"{quality_means[method.key]:.2f}" for method in METHODS)
        + " |"
    )
    lines.extend(
        [
            "",
            "端到端 GPU 帧时（ms，3×64 帧均值；越低越好）：",
            "",
            "| 场景 | " + " | ".join(method.short_label for method in METHODS) + " |",
            "|---|" + "---:|" * len(METHODS),
        ]
    )
    for scene in SCENES:
        lines.append(
            "| "
            + scene.label
            + " | "
            + " | ".join(
                f"{timing_lookup[(scene.key, method.key)]['gpu_mean_ms']:.2f}"
                for method in METHODS
            )
            + " |"
        )
    lines.append(
        "| 六场景算术均值 | "
        + " | ".join(f"{timing_means[method.key]:.2f}" for method in METHODS)
        + " |"
    )
    lines.extend(
        [
            "",
            "## 评测口径",
            "",
            "- 分辨率按本轮要求固定：方形场景 Cornell Box、Modern Hall、Bathroom 为 1024×1024；横屏场景 Kitchen、Living Room 2 为 1280×720；Staircase 为 720×1280。",
            "- 总览和逐场景对比图按各场景源像素 1:1 拼接，不调用任何缩放或重采样；图片只包含场景/方法名称，所有指标均放在独立数据文件中。",
            "- 候选图：当前 Tauray ReSTIR PT，1 spp、8 bounce、uniform-random、temporal reuse、2 个 spatial samples、reconnection shift，并启用 extended 资产的 PBRT metadata lights；静态 Camera。",
            "- 质量：预热 32 帧后保存 8 帧。每个场景只从 16384-spp 参考图计算一次共享曝光，再对候选和参考同时做逐通道 Reinhard 与 sRGB；主 PSNR 是 RGB8 显示域逐帧 PSNR 的算术均值。",
            "- 性能：预热 32 帧后，每种方法做 3 次、每次 64 帧；表中是 Tauray `DEVICE 0` 的端到端 GPU 帧时，合计 192 个样本。方法顺序按场景和重复轮换。",
            "- OIDN 固定为 CUDA/Vulkan zero-copy、balanced；NRD 为 RELAX_DIFFUSE_SPECULAR。",
            "- WSKP 与 MR-WSKP 在全部场景固定使用本轮 `kitchen_extended` Temporal-on 过拟合模型；两者都消费与训练一致的 WSKP 时域累积 C，并使用相同的重投影阈值。",
            "",
            "## 参考图与版本说明",
            "",
            f"本轮为六个 extended 资产按指定分辨率重新生成同尺寸 16384-spp reference preset，seed `{REFERENCE_SEED}`。参考图和候选图使用同一个 Tauray 可执行文件（对应引擎提交 `{ENGINE_BINARY_COMMIT}`），因此 PSNR 不混入不同引擎版本或 core/extended 资产差异。",
            "",
            "两个学习模型都在 `kitchen_extended` 的 60 帧 camera replay 上过拟合训练；本基准六个场景也全部使用 extended 资产，但使用每个资产的静态默认 Camera。Kitchen 属于同一资产、不同相机输入，其余五个场景是分布外测试。不要把这些结果解释为通用模型上限。",
            "",
            "## 输出",
            "",
            "- [六场景指定分辨率总对比图](comparison_all.png)",
            "- [独立 PSNR 与 GPU 帧时表](metrics.md)",
            "- [独立 PSNR CSV](psnr.csv)",
            "- [独立 GPU 帧时 CSV](gpu_frame_time.csv)",
            "- [完整质量汇总 CSV](quality_summary.csv)",
            "- [完整 GPU 帧时汇总 CSV](timing_summary.csv)",
            "- [完整 JSON](summary.json)",
            "- [版本、模型与参考哈希](provenance.json)",
            "- [全部实际命令](commands.txt)",
            "",
        ]
    )
    for scene in SCENES:
        lines.append(
            f"- [{scene.label} {scene.width}×{scene.height} 对比]"
            f"(comparison/{scene.key}/comparison.png)"
        )
    (output_root / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode",
        nargs="?",
        choices=("all", "render", "analyze"),
        default="all",
        help="all renders and analyzes; render/analyze run only one phase",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--tauray", type=Path, default=DEFAULT_TAURAY)
    parser.add_argument(
        "--scenes", nargs="+", choices=[scene.key for scene in SCENES]
    )
    parser.add_argument(
        "--methods", nargs="+", choices=[method.key for method in METHODS]
    )
    parser.add_argument("--images-only", action="store_true")
    parser.add_argument("--timings-only", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_root = args.output.resolve()
    tauray = args.tauray.resolve()
    validate_inputs(tauray)
    if args.mode in ("all", "render"):
        if args.images_only and args.timings_only:
            raise RuntimeError("--images-only and --timings-only are mutually exclusive")
        render_benchmark(
            output_root,
            tauray,
            select_scenes(args.scenes),
            select_methods(args.methods),
            render_references=not args.timings_only,
            render_images=not args.timings_only,
            render_timings=not args.images_only,
            force=args.force,
        )
    if args.mode in ("all", "analyze"):
        if args.scenes or args.methods:
            raise RuntimeError("Analysis requires the complete six-scene, six-method result set")
        validate_references(output_root)
        write_provenance(output_root, tauray)
        analyze_benchmark(output_root)
    elif args.mode == "render" and all(
        reference_complete(output_root, scene) for scene in SCENES
    ):
        write_provenance(output_root, tauray)


if __name__ == "__main__":
    main()
