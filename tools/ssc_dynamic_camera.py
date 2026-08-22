"""Build deterministic 60-frame camera animations for SSC-ReSTIR benchmarks.

The motion curve follows the experiment protocol used by the referenced WSKP
task: take a robust component-wise median of five released BMFR moving-camera
trajectories, smooth it, scale translation to five percent of the first view's
median visible distance, and retry at half amplitudes when a preview is unsafe.

The locked Tauray baseline has no camera-replay option.  This tool stores the
same per-frame poses as a regular glTF camera animation, which keeps the full
60-frame render in one process and therefore preserves temporal history.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import struct
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyexr
from PIL import Image, ImageDraw


FRAME_COUNT = 60
FRAMERATE = 60
ANIMATION_NAME = "SSC_RESTIR_DYNAMIC_CAMERA"
MOTION_SCALES = (1.0, 0.5, 0.25)
CAMERA_HEADERS = (
    "classroom.h",
    "living-room.h",
    "san-miguel.h",
    "sponza.h",
    "sponza-glossy.h",
)
FRAME_BLOCK = re.compile(
    r"\{\s*//\s*frame\s+\d+\s*((?:\s*\{[^{}]+\},?){4})\s*\}",
    re.IGNORECASE,
)
NUMBER = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?")


@dataclass(frozen=True)
class SceneSpec:
    name: str
    source: Path
    width: int
    height: int

    @property
    def preview_size(self) -> tuple[int, int]:
        if self.width == self.height:
            return (256, 256)
        return (320, 180)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_checked(program: Path, args: list[str], cwd: Path, log: Path) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    rendered = subprocess.list2cmdline([str(program), *args])
    log.with_suffix(log.suffix + ".command.txt").write_text(
        rendered + "\n", encoding="utf-8"
    )
    with log.open("w", encoding="utf-8", newline="") as stream:
        process = subprocess.Popen(
            [str(program), *args],
            cwd=str(cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        assert process.stdout is not None
        for line in process.stdout:
            sys.stdout.write(line)
            stream.write(line)
        code = process.wait()
    if code:
        raise RuntimeError(f"Command failed with exit code {code}: {rendered}")


def read_bmfr_matrices(path: Path) -> list[np.ndarray]:
    text = path.read_text(encoding="utf-8")
    matrices = []
    for block in FRAME_BLOCK.findall(text):
        values = [float(value) for value in NUMBER.findall(block)]
        if len(values) != 16:
            raise ValueError(f"Malformed camera block in {path}: {len(values)} values")
        matrices.append(np.asarray(values, dtype=np.float64).reshape(4, 4))
    if len(matrices) != FRAME_COUNT:
        raise ValueError(
            f"Expected {FRAME_COUNT} camera frames in {path}, found {len(matrices)}"
        )
    return matrices


def rotation_vector(rotation: np.ndarray) -> np.ndarray:
    u, _, vh = np.linalg.svd(rotation)
    rotation = u @ vh
    if np.linalg.det(rotation) < 0.0:
        u[:, -1] *= -1.0
        rotation = u @ vh
    cosine = float(np.clip((np.trace(rotation) - 1.0) * 0.5, -1.0, 1.0))
    angle = math.acos(cosine)
    if angle < 1e-8:
        return np.zeros(3, dtype=np.float64)
    axis = np.asarray(
        [
            rotation[2, 1] - rotation[1, 2],
            rotation[0, 2] - rotation[2, 0],
            rotation[1, 0] - rotation[0, 1],
        ],
        dtype=np.float64,
    )
    length = float(np.linalg.norm(axis))
    if length < 1e-8:
        eigenvalues, eigenvectors = np.linalg.eig(rotation)
        axis = np.real(eigenvectors[:, np.argmin(np.abs(eigenvalues - 1.0))])
        length = float(np.linalg.norm(axis))
    return axis / max(length, 1e-12) * angle


def rotation_matrix(vector: np.ndarray) -> np.ndarray:
    angle = float(np.linalg.norm(vector))
    if angle < 1e-10:
        return np.eye(3, dtype=np.float64)
    x, y, z = vector / angle
    skew = np.asarray([[0, -z, y], [z, 0, -x], [-y, x, 0]], dtype=np.float64)
    return np.eye(3) + math.sin(angle) * skew + (1.0 - math.cos(angle)) * (
        skew @ skew
    )


def relative_camera_poses(matrices: list[np.ndarray]) -> list[np.ndarray]:
    inverse_first = np.linalg.inv(matrices[0])
    poses = []
    for current in matrices:
        relative_view = (current @ inverse_first).T
        pose = np.linalg.inv(relative_view)
        pose[:3, :3] = rotation_matrix(rotation_vector(pose[:3, :3]))
        pose[3, :] = np.asarray([0.0, 0.0, 0.0, 1.0])
        poses.append(pose)
    return poses


def smooth(values: np.ndarray) -> np.ndarray:
    padded = np.pad(values, ((2, 2), (0, 0)), mode="edge")
    result = sum(padded[offset : offset + len(values)] for offset in range(5)) / 5.0
    result -= result[0]
    return result


def robust_motion_template(camera_headers: list[Path]) -> tuple[np.ndarray, np.ndarray, dict]:
    translations = []
    rotations = []
    source_stats = []
    for path in camera_headers:
        poses = relative_camera_poses(read_bmfr_matrices(path))
        translation = np.asarray([pose[:3, 3] for pose in poses])
        rotation = np.asarray([rotation_vector(pose[:3, :3]) for pose in poses])
        translation_scale = float(np.quantile(np.linalg.norm(translation, axis=1), 0.95))
        translations.append(translation / max(translation_scale, 1e-8))
        rotations.append(rotation)
        source_stats.append(
            {
                "path": str(path.resolve()),
                "sha256": sha256(path),
                "translation_p95": translation_scale,
                "rotation_max_degrees": float(
                    np.degrees(np.max(np.linalg.norm(rotation, axis=1)))
                ),
            }
        )
    translation_template = smooth(np.median(np.stack(translations), axis=0))
    max_translation = float(np.max(np.linalg.norm(translation_template, axis=1)))
    translation_template /= max(max_translation, 1e-8)
    rotation_template = smooth(np.median(np.stack(rotations), axis=0))
    return translation_template, rotation_template, {"sources": source_stats}


def gltf_matrix(values: list[float]) -> np.ndarray:
    if len(values) != 16:
        raise ValueError(f"Expected a 4x4 glTF matrix, found {len(values)} values")
    return np.asarray(values, dtype=np.float64).reshape(4, 4).T


def node_matrix(node: dict) -> np.ndarray:
    if "matrix" in node:
        return gltf_matrix(node["matrix"])
    translation = np.asarray(node.get("translation", [0.0, 0.0, 0.0]), dtype=np.float64)
    scale = np.asarray(node.get("scale", [1.0, 1.0, 1.0]), dtype=np.float64)
    x, y, z, w = node.get("rotation", [0.0, 0.0, 0.0, 1.0])
    rotation = np.asarray(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )
    result = np.eye(4, dtype=np.float64)
    result[:3, :3] = rotation @ np.diag(scale)
    result[:3, 3] = translation
    return result


def matrix_to_quaternion_xyzw(rotation: np.ndarray) -> np.ndarray:
    u, _, vh = np.linalg.svd(rotation)
    rotation = u @ vh
    if np.linalg.det(rotation) < 0:
        u[:, -1] *= -1
        rotation = u @ vh
    trace = float(np.trace(rotation))
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (rotation[2, 1] - rotation[1, 2]) / s
        y = (rotation[0, 2] - rotation[2, 0]) / s
        z = (rotation[1, 0] - rotation[0, 1]) / s
    else:
        index = int(np.argmax(np.diag(rotation)))
        if index == 0:
            s = math.sqrt(1.0 + rotation[0, 0] - rotation[1, 1] - rotation[2, 2]) * 2.0
            w = (rotation[2, 1] - rotation[1, 2]) / s
            x = 0.25 * s
            y = (rotation[0, 1] + rotation[1, 0]) / s
            z = (rotation[0, 2] + rotation[2, 0]) / s
        elif index == 1:
            s = math.sqrt(1.0 + rotation[1, 1] - rotation[0, 0] - rotation[2, 2]) * 2.0
            w = (rotation[0, 2] - rotation[2, 0]) / s
            x = (rotation[0, 1] + rotation[1, 0]) / s
            y = 0.25 * s
            z = (rotation[1, 2] + rotation[2, 1]) / s
        else:
            s = math.sqrt(1.0 + rotation[2, 2] - rotation[0, 0] - rotation[1, 1]) * 2.0
            w = (rotation[1, 0] - rotation[0, 1]) / s
            x = (rotation[0, 2] + rotation[2, 0]) / s
            y = (rotation[1, 2] + rotation[2, 1]) / s
            z = 0.25 * s
    quaternion = np.asarray([x, y, z, w], dtype=np.float64)
    quaternion /= max(float(np.linalg.norm(quaternion)), 1e-12)
    return quaternion


def camera_node_index(gltf: dict) -> int:
    indices = [index for index, node in enumerate(gltf["nodes"]) if "camera" in node]
    if len(indices) != 1:
        raise ValueError(f"Expected exactly one camera node, found {len(indices)}")
    return indices[0]


def append_aligned(buffer: bytearray, payload: bytes, alignment: int = 4) -> tuple[int, int]:
    padding = (-len(buffer)) % alignment
    if padding:
        buffer.extend(b"\0" * padding)
    offset = len(buffer)
    buffer.extend(payload)
    return offset, len(payload)


def add_accessor(
    gltf: dict,
    buffer: bytearray,
    values: np.ndarray,
    accessor_type: str,
    include_bounds: bool = False,
) -> int:
    values = np.asarray(values, dtype="<f4")
    offset, length = append_aligned(buffer, values.tobytes(order="C"))
    view_index = len(gltf.setdefault("bufferViews", []))
    gltf["bufferViews"].append(
        {"buffer": 0, "byteOffset": offset, "byteLength": length}
    )
    accessor = {
        "bufferView": view_index,
        "byteOffset": 0,
        "componentType": 5126,
        "count": int(values.shape[0]),
        "type": accessor_type,
    }
    if include_bounds:
        flattened = values.reshape(values.shape[0], -1)
        accessor["min"] = flattened.min(axis=0).astype(float).tolist()
        accessor["max"] = flattened.max(axis=0).astype(float).tolist()
    accessor_index = len(gltf.setdefault("accessors", []))
    gltf["accessors"].append(accessor)
    return accessor_index


def build_animated_scene(
    source: Path,
    output_dir: Path,
    median_visible_distance: float,
    motion_scale: float,
    translation_template: np.ndarray,
    rotation_template: np.ndarray,
    motion_metadata: dict,
) -> tuple[Path, dict]:
    gltf = json.loads(source.read_text(encoding="utf-8"))
    if len(gltf.get("buffers", [])) != 1:
        raise ValueError(f"Only one-buffer glTF scenes are supported: {source}")
    source_buffer = source.parent / gltf["buffers"][0]["uri"]
    if not source_buffer.is_file():
        raise FileNotFoundError(source_buffer)
    buffer = bytearray(source_buffer.read_bytes())
    camera_index = camera_node_index(gltf)
    camera_node = gltf["nodes"][camera_index]
    base = node_matrix(camera_node)
    translation_amplitude = median_visible_distance * 0.05 * motion_scale

    translations = []
    rotations = []
    for frame in range(FRAME_COUNT):
        local = np.eye(4, dtype=np.float64)
        local[:3, :3] = rotation_matrix(rotation_template[frame] * motion_scale)
        local[:3, 3] = translation_template[frame] * translation_amplitude
        pose = base @ local
        translations.append(pose[:3, 3])
        rotations.append(matrix_to_quaternion_xyzw(pose[:3, :3]))
    translations_array = np.asarray(translations, dtype=np.float32)
    rotations_array = np.asarray(rotations, dtype=np.float32)
    for frame in range(1, FRAME_COUNT):
        if float(np.dot(rotations_array[frame - 1], rotations_array[frame])) < 0.0:
            rotations_array[frame] *= -1.0

    # Tauray stops an animation before applying a key whose timestamp equals
    # the animation duration.  Add a terminal hold key at t = 1 s so displayed
    # frame 59 (t = 59/60 s) receives the intended 60th camera pose instead of
    # repeating frame 58.
    times = np.arange(FRAME_COUNT + 1, dtype=np.float32) / float(FRAMERATE)
    animation_translations = np.concatenate(
        (translations_array, translations_array[-1:]), axis=0
    )
    animation_rotations = np.concatenate(
        (rotations_array, rotations_array[-1:]), axis=0
    )
    time_accessor = add_accessor(gltf, buffer, times, "SCALAR", include_bounds=True)
    translation_accessor = add_accessor(
        gltf, buffer, animation_translations, "VEC3", include_bounds=True
    )
    rotation_accessor = add_accessor(gltf, buffer, animation_rotations, "VEC4")

    camera_node.pop("matrix", None)
    camera_node["translation"] = translations_array[0].astype(float).tolist()
    camera_node["rotation"] = rotations_array[0].astype(float).tolist()
    camera_node.pop("scale", None)
    gltf["animations"] = [
        {
            "name": ANIMATION_NAME,
            "samplers": [
                {
                    "input": time_accessor,
                    "output": translation_accessor,
                    "interpolation": "LINEAR",
                },
                {
                    "input": time_accessor,
                    "output": rotation_accessor,
                    "interpolation": "LINEAR",
                },
            ],
            "channels": [
                {"sampler": 0, "target": {"node": camera_index, "path": "translation"}},
                {"sampler": 1, "target": {"node": camera_index, "path": "rotation"}},
            ],
        }
    ]

    output_dir.mkdir(parents=True, exist_ok=True)
    output_buffer = output_dir / "scene.bin"
    output_scene = output_dir / "scene_extended_animated.gltf"
    gltf["buffers"][0]["uri"] = output_buffer.name
    gltf["buffers"][0]["byteLength"] = len(buffer)
    output_buffer.write_bytes(buffer)
    output_scene.write_text(json.dumps(gltf, indent=2) + "\n", encoding="utf-8")
    metadata = {
        "method": "robust component-wise median of five released BMFR moving-camera trajectories",
        "excluded": "sponza-moving-light.h (static camera)",
        "source_scene": str(source.resolve()),
        "source_scene_sha256": sha256(source),
        "source_buffer": str(source_buffer.resolve()),
        "source_buffer_sha256": sha256(source_buffer),
        "derived_scene": str(output_scene.resolve()),
        "derived_scene_sha256": sha256(output_scene),
        "derived_buffer_sha256": sha256(output_buffer),
        "median_visible_distance": median_visible_distance,
        "translation_amplitude": translation_amplitude,
        "motion_scale": motion_scale,
        "frame_count": FRAME_COUNT,
        "animation_key_count": FRAME_COUNT + 1,
        "terminal_hold_key": True,
        "animation_duration_seconds": FRAME_COUNT / FRAMERATE,
        "framerate": FRAMERATE,
        "animation_name": ANIMATION_NAME,
        "motion_sources": motion_metadata["sources"],
    }
    (output_dir / "camera-motion.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    return output_scene, metadata


def tauray_common(width: int, height: int) -> list[str]:
    return [
        "--validation=off",
        "--devices=0",
        "--replay=on",
        f"--animation={ANIMATION_NAME}",
        f"--frames={FRAME_COUNT}",
        f"--framerate={FRAMERATE}",
        f"--width={width}",
        f"--height={height}",
        "--camera=Camera",
        "--camera-clip-range=0.01,100",
        "--force-double-sided=on",
        "--tonemap=linear",
        "--exposure=1",
        "--format=rgb32",
        "--compression=none",
    ]


def capture_static_distance(
    executable: Path, repo: Path, scene: SceneSpec, output: Path
) -> float:
    width, height = scene.preview_size
    prefix = output / "distance-"
    args = [
        "--renderer=distance",
        "--replay=on",
        "--frames=1",
        "--warmup-frames=0",
        f"--width={width}",
        f"--height={height}",
        "--camera=Camera",
        "--camera-clip-range=0.01,100",
        "--validation=off",
        "--devices=0",
        "--force-double-sided=on",
        "--tonemap=linear",
        "--exposure=1",
        "--format=rgb32",
        "--compression=none",
        "--filetype=exr",
        f"--headless={prefix}",
        str(scene.source),
    ]
    run_checked(executable, args, repo, output / "distance.log")
    image = np.asarray(pyexr.read(str(output / "distance-0.exr")), dtype=np.float32)
    distance = image[:, :, 0]
    valid = np.isfinite(distance) & (distance > 0.0)
    if not np.any(valid):
        raise ValueError(f"No visible geometry in base camera for {scene.name}")
    return float(np.median(distance[valid]))


def capture_preview(
    executable: Path,
    repo: Path,
    scene: SceneSpec,
    animated_scene: Path,
    output: Path,
) -> dict:
    width, height = scene.preview_size
    output.mkdir(parents=True, exist_ok=True)
    prefix = output / "distance-"
    args = [
        "--renderer=distance",
        "--warmup-frames=0",
        "--filetype=exr",
        f"--headless={prefix}",
        *tauray_common(width, height),
        str(animated_scene),
    ]
    run_checked(executable, args, repo, output / "preview.log")

    rows = []
    base_median = None
    for frame in range(FRAME_COUNT):
        path = output / f"distance-{frame}.exr"
        if not path.is_file():
            raise FileNotFoundError(path)
        distance = np.asarray(pyexr.read(str(path)), dtype=np.float32)[:, :, 0]
        valid = np.isfinite(distance) & (distance > 0.0)
        values = distance[valid]
        median = float(np.median(values)) if values.size else None
        if frame == 0:
            base_median = median
        rows.append(
            {
                "frame": frame,
                "coverage": float(np.mean(valid)),
                "median_visible_distance": median,
                "p01_visible_distance": (
                    float(np.quantile(values, 0.01)) if values.size else None
                ),
            }
        )
    medians = [row["median_visible_distance"] for row in rows]
    finite = all(value is not None and np.isfinite(value) for value in medians)
    min_coverage = min(row["coverage"] for row in rows)
    relative_min_median = (
        min(medians) / max(float(base_median), 1e-12) if finite else 0.0
    )
    passed = finite and min_coverage >= 0.50 and relative_min_median >= 0.12
    report = {
        "scene": scene.name,
        "frame_count": FRAME_COUNT,
        "minimum_coverage": min_coverage,
        "minimum_relative_median_visible_distance": relative_min_median,
        "thresholds": {
            "minimum_coverage": 0.50,
            "minimum_relative_median_visible_distance": 0.12,
        },
        "frames": rows,
        "passed": passed,
    }
    (output / "validation.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def capture_visual_preview(
    executable: Path,
    repo: Path,
    scene: SceneSpec,
    animated_scene: Path,
    output: Path,
) -> None:
    width, height = scene.preview_size
    output.mkdir(parents=True, exist_ok=True)
    prefix = output / "beauty-"
    args = [
        "--renderer=path-tracer",
        "--samples-per-pixel=1",
        "--max-ray-depth=4",
        "--accumulation=off",
        "--sampler=uniform-random",
        "--rng-seed=20260804",
        "--film=point",
        "--multiple-importance-sampling=power",
        "--sample-point-lights=1",
        "--sample-directional-lights=1",
        "--sample-emissive-triangles=1",
        "--sample-envmap=1",
        "--indirect-clamping=0",
        "--regularization=0",
        "--warmup-frames=0",
        "--filetype=exr",
        f"--headless={prefix}",
        *tauray_common(width, height),
        str(animated_scene),
    ]
    run_checked(executable, args, repo, output / "visual.log")


def encode_preview(image: np.ndarray) -> Image.Image:
    rgb = np.nan_to_num(image[:, :, :3], nan=0.0, posinf=0.0, neginf=0.0)
    mapped = rgb / (1.0 + np.maximum(rgb, 0.0))
    encoded = np.round(np.power(np.clip(mapped, 0.0, 1.0), 1.0 / 2.2) * 255.0)
    return Image.fromarray(encoded.astype(np.uint8), "RGB")


def make_contact_sheet(rows: list[tuple[SceneSpec, float, Path]], output: Path) -> None:
    selected = (0, 30, 59)
    prepared = []
    for scene, scale, directory in rows:
        panels = [
            encode_preview(
                np.asarray(pyexr.read(str(directory / f"beauty-{frame}.exr")))
            )
            for frame in selected
        ]
        prepared.append((scene, scale, panels))
    panel_width = 320
    panel_height = 180
    title_height = 28
    canvas = Image.new(
        "RGB", (panel_width * len(selected), (panel_height + title_height) * len(rows))
    )
    draw = ImageDraw.Draw(canvas)
    for row, (scene, scale, panels) in enumerate(prepared):
        top = row * (panel_height + title_height)
        for column, (frame, panel) in enumerate(zip(selected, panels)):
            panel.thumbnail((panel_width, panel_height), Image.Resampling.LANCZOS)
            tile = Image.new("RGB", (panel_width, panel_height))
            tile.paste(
                panel,
                ((panel_width - panel.width) // 2, (panel_height - panel.height) // 2),
            )
            left = column * panel_width
            canvas.paste(tile, (left, top + title_height))
            draw.text(
                (left + 7, top + 7),
                f"{scene.name} scale={scale:g} frame={frame}",
                fill=(255, 255, 255),
            )
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)


def prepare(args: argparse.Namespace) -> None:
    repo = args.repo.resolve()
    executable = args.executable.resolve()
    output = args.output.resolve()
    camera_dir = args.camera_dir.resolve()
    required_headers = [camera_dir / name for name in CAMERA_HEADERS]
    missing = [
        path
        for path in [executable, *required_headers, *(scene.source for scene in args.scenes)]
        if not path.is_file()
    ]
    if missing:
        raise FileNotFoundError("Missing required file(s): " + ", ".join(map(str, missing)))
    translation, rotation, motion_metadata = robust_motion_template(required_headers)
    accepted_rows = []
    scene_manifest = []
    for scene in args.scenes:
        print(f"Preparing {scene.name} ({scene.width}x{scene.height})", flush=True)
        scene_root = output / "scenes" / scene.name
        base_root = scene_root / "base"
        base_root.mkdir(parents=True, exist_ok=True)
        median_distance = capture_static_distance(
            executable, repo, scene, base_root
        )
        accepted = None
        attempts = []
        for scale in MOTION_SCALES:
            candidate_root = scene_root / f"scale-{scale:.2f}"
            animated_scene, metadata = build_animated_scene(
                scene.source,
                candidate_root,
                median_distance,
                scale,
                translation,
                rotation,
                motion_metadata,
            )
            preview_root = candidate_root / "distance-preview"
            report = capture_preview(
                executable, repo, scene, animated_scene, preview_root
            )
            attempts.append(
                {
                    "motion_scale": scale,
                    "derived_scene": str(animated_scene),
                    "validation": report,
                }
            )
            if report["passed"]:
                accepted = (scale, animated_scene, candidate_root, metadata)
                break
        if accepted is None:
            raise RuntimeError(
                f"{scene.name} camera failed at scales {', '.join(map(str, MOTION_SCALES))}"
            )
        scale, animated_scene, candidate_root, metadata = accepted
        visual_root = candidate_root / "visual-preview"
        capture_visual_preview(executable, repo, scene, animated_scene, visual_root)
        accepted_link = scene_root / "accepted"
        if accepted_link.exists():
            if accepted_link.is_dir():
                shutil.rmtree(accepted_link)
            else:
                accepted_link.unlink()
        shutil.copytree(candidate_root, accepted_link)
        accepted_scene = accepted_link / animated_scene.name
        accepted_metadata = dict(metadata)
        accepted_metadata["derived_scene"] = str(accepted_scene.resolve())
        accepted_metadata["accepted_motion_scale"] = scale
        accepted_metadata["attempts"] = attempts
        accepted_metadata["resolution"] = [scene.width, scene.height]
        (accepted_link / "camera-motion.json").write_text(
            json.dumps(accepted_metadata, indent=2) + "\n", encoding="utf-8"
        )
        (scene_root / "accepted-camera.json").write_text(
            json.dumps(accepted_metadata, indent=2) + "\n", encoding="utf-8"
        )
        accepted_rows.append((scene, scale, accepted_link / "visual-preview"))
        scene_manifest.append(accepted_metadata)
    make_contact_sheet(accepted_rows, output / "camera-preview-sheet.png")
    manifest = {
        "protocol": "SSC-ReSTIR V1 dynamic camera benchmark",
        "frame_count": FRAME_COUNT,
        "framerate": FRAMERATE,
        "warmup_frames_for_formal_runs": 16,
        "motion_scales_tried": list(MOTION_SCALES),
        "translation_fraction_of_median_visible_distance": 0.05,
        "scenes": scene_manifest,
    }
    (output / "camera-manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


def scene_specs(scene_root: Path) -> list[SceneSpec]:
    return [
        SceneSpec(
            "cornell-box",
            scene_root / "cornell-box/gltf/cornell_box_extended.gltf",
            1024,
            1024,
        ),
        SceneSpec(
            "modern-hall",
            scene_root / "modern-hall/gltf/modern_hall_extended.gltf",
            1024,
            1024,
        ),
        SceneSpec(
            "kitchen",
            scene_root / "kitchen/gltf/kitchen_extended.gltf",
            1280,
            720,
        ),
        SceneSpec(
            "bathroom2",
            scene_root / "bathroom2/gltf/bathroom2_extended.gltf",
            1280,
            720,
        ),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo", type=Path, default=Path(r"C:\code\tauray-ssc-v1")
    )
    parser.add_argument(
        "--executable",
        type=Path,
        default=Path(r"C:\code\tauray-ssc-v1\build-v1-runtime\Release\tauray.exe"),
    )
    parser.add_argument(
        "--scene-root",
        type=Path,
        default=Path(r"C:\code\scene\gltf-research-scenes\scenes"),
    )
    parser.add_argument(
        "--camera-dir",
        type=Path,
        default=Path(
            r"C:\code\weight-sharing-kernel-prediction-denoising\dataset\cameras"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            r"C:\code\tauray-ssc-v1\result\ssc-restir-v1-dynamic-20260823"
        ),
    )
    args = parser.parse_args()
    args.scenes = scene_specs(args.scene_root.resolve())
    prepare(args)


if __name__ == "__main__":
    main()
