#!/usr/bin/env python3
"""Create the synthetic Quest-3-resolution D1-small capture profiles.

The generated rig uses the requested 1680x1760 eye-texture dimensions and a
fixed 63 mm physical baseline after a documented per-scene unit
normalization.  It is not a measured OpenXR/Quest 3 calibration and the
manifest deliberately labels that limitation.  Each of the sixteen static
head poses gets its own replay sequence so Stereo ReSTIR history is warmed at
that exact pose before the sole retained frame is captured.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence


Matrix = list[list[float]]


SCENES: tuple[dict[str, Any], ...] = (
    {"name": "bathroom", "split": "train", "focus_world": 2.5},
    {
        "name": "breakfast-room",
        "split": "train",
        "focus_world": 9.0,
        "pbrt_metadata_lights": True,
    },
    {"name": "living-room-2", "split": "train", "focus_world": 4.8},
    {"name": "modern-hall", "split": "train", "focus_world": 5.8},
    {"name": "staircase", "split": "train", "focus_world": 4.5},
    {"name": "veach-ajar", "split": "validation", "focus_world": 7.1},
    {"name": "coffee-maker", "split": "validation", "focus_world": 1.1},
    {"name": "bathroom2", "split": "test", "focus_world": 48.5},
    {
        "name": "living-room",
        "split": "test",
        "focus_world": 5.0,
        "pbrt_metadata_lights": True,
    },
    {"name": "kitchen", "split": "test", "focus_world": 5.8},
)


FILE_STEMS = {
    "bathroom": "bathroom",
    "breakfast-room": "breakfast_room",
    "living-room-2": "living_room_2",
    "modern-hall": "modern_hall",
    "staircase": "staircase",
    "veach-ajar": "veach_ajar",
    "coffee-maker": "coffee_maker",
    "bathroom2": "bathroom2",
    "living-room": "living_room",
    "kitchen": "kitchen",
}


CAPTURE_ALGORITHMS = {"B": "off", "C": "on"}
NOISY_SEEDS: tuple[int, ...] = (330001, 330002)
EXPECTED_SCENE_SPLIT_COUNTS = {"train": 5, "validation": 2, "test": 3}
CAPACITY_PILOT_SCENE = "bathroom"
CAPACITY_PILOT_POSE_IDS: tuple[str, ...] = ("p00", "p01")
# Portable default; reproduce the server setup explicitly with --devices 0,2.
VULKAN_DEVICE_INDICES: tuple[int, ...] = (0,)


@dataclass(frozen=True)
class PoseSpec:
    x_m: float = 0.0
    y_m: float = 0.0
    z_m: float = 0.0
    yaw: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0


POSES: tuple[PoseSpec, ...] = (
    PoseSpec(),
    # Keep the negative lateral probe conservative.  The authored
    # living-room camera is close to a thin lighting/geometry boundary and a
    # 6 cm shift can place only the left eye across it.
    PoseSpec(x_m=-0.025, yaw=-2.0),
    PoseSpec(x_m=0.060, yaw=2.0),
    PoseSpec(y_m=0.040, pitch=-1.5),
    PoseSpec(y_m=-0.040, pitch=1.5),
    PoseSpec(z_m=-0.080),
    # Do not move behind the source camera: several research scenes place the
    # authored camera directly against a wall.  A second forward offset keeps
    # the pose physical while still varying depth from p05.
    PoseSpec(z_m=-0.040),
    PoseSpec(yaw=-8.0),
    PoseSpec(yaw=8.0),
    PoseSpec(pitch=-5.0),
    PoseSpec(pitch=5.0),
    PoseSpec(roll=-2.5),
    PoseSpec(roll=2.5),
    PoseSpec(x_m=-0.050, z_m=-0.050, yaw=-5.0, pitch=-2.0),
    PoseSpec(x_m=0.050, z_m=-0.050, yaw=5.0, pitch=-2.0),
    PoseSpec(y_m=0.030, z_m=-0.060, yaw=3.0, pitch=3.0, roll=1.0),
)


def identity() -> Matrix:
    return [
        [1.0 if row == column else 0.0 for column in range(4)]
        for row in range(4)
    ]


def multiply(first: Matrix, second: Matrix) -> Matrix:
    return [
        [
            sum(first[row][index] * second[index][column] for index in range(4))
            for column in range(4)
        ]
        for row in range(4)
    ]


def from_column_major(values: Sequence[float]) -> Matrix:
    if len(values) != 16:
        raise ValueError("a matrix must contain sixteen values")
    return [
        [float(values[column * 4 + row]) for column in range(4)]
        for row in range(4)
    ]


def to_column_major(value: Matrix) -> list[float]:
    return [value[row][column] for column in range(4) for row in range(4)]


def translation(x: float, y: float, z: float) -> Matrix:
    result = identity()
    result[0][3], result[1][3], result[2][3] = x, y, z
    return result


def quaternion_rotation(value: Sequence[float]) -> Matrix:
    if len(value) != 4:
        raise ValueError("a quaternion must contain four values")
    x, y, z, w = (float(component) for component in value)
    length = math.sqrt(x * x + y * y + z * z + w * w)
    if length <= 1.0e-12:
        raise ValueError("zero-length quaternion")
    x, y, z, w = (component / length for component in (x, y, z, w))
    return [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 0.0],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), 0.0],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y), 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]


def rotation_x(degrees: float) -> Matrix:
    angle = math.radians(degrees)
    cosine, sine = math.cos(angle), math.sin(angle)
    return [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, cosine, -sine, 0.0],
        [0.0, sine, cosine, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]


def rotation_y(degrees: float) -> Matrix:
    angle = math.radians(degrees)
    cosine, sine = math.cos(angle), math.sin(angle)
    return [
        [cosine, 0.0, sine, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [-sine, 0.0, cosine, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]


def rotation_z(degrees: float) -> Matrix:
    angle = math.radians(degrees)
    cosine, sine = math.cos(angle), math.sin(angle)
    return [
        [cosine, -sine, 0.0, 0.0],
        [sine, cosine, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]


def pose(
    offset: Sequence[float],
    *,
    yaw: float = 0.0,
    pitch: float = 0.0,
    roll: float = 0.0,
) -> Matrix:
    rotation = multiply(rotation_y(yaw), multiply(rotation_x(pitch), rotation_z(roll)))
    return multiply(translation(*offset), rotation)


def rigid_inverse(value: Matrix) -> Matrix:
    result = identity()
    for row in range(3):
        for column in range(3):
            result[row][column] = value[column][row]
    origin = [value[row][3] for row in range(3)]
    for row in range(3):
        result[row][3] = -sum(
            result[row][index] * origin[index] for index in range(3)
        )
    return result


def rigidize_camera_world(value: Matrix) -> Matrix:
    """Strip exporter scale/shear noise while preserving camera pose.

    Several PBRT-to-glTF camera matrices are only approximately orthonormal.
    Tauray correctly requires unit-scale stereo cameras, so replays must carry
    a genuine rigid transform rather than the converter's numerical residue.
    """

    def column(index: int) -> list[float]:
        return [float(value[row][index]) for row in range(3)]

    def dot(first: Sequence[float], second: Sequence[float]) -> float:
        return sum(a * b for a, b in zip(first, second))

    def normalize(vector: Sequence[float]) -> list[float]:
        length = math.sqrt(dot(vector, vector))
        if not math.isfinite(length) or length <= 1.0e-12:
            raise ValueError("camera basis contains a zero or non-finite axis")
        return [component / length for component in vector]

    x_axis = normalize(column(0))
    source_y = column(1)
    y_axis = normalize(
        [
            source_y[index] - dot(source_y, x_axis) * x_axis[index]
            for index in range(3)
        ]
    )
    z_axis = normalize(
        [
            x_axis[1] * y_axis[2] - x_axis[2] * y_axis[1],
            x_axis[2] * y_axis[0] - x_axis[0] * y_axis[2],
            x_axis[0] * y_axis[1] - x_axis[1] * y_axis[0],
        ]
    )
    if dot(z_axis, column(2)) <= 0.0:
        raise ValueError("camera basis is reflected or left-handed")

    result = identity()
    for axis, basis in enumerate((x_axis, y_axis, z_axis)):
        for row in range(3):
            result[row][axis] = basis[row]
    for row in range(3):
        result[row][3] = float(value[row][3])
    return result


def node_matrix(node: dict[str, Any]) -> Matrix:
    if "matrix" in node:
        return from_column_major(node["matrix"])
    result = translation(*node.get("translation", [0.0, 0.0, 0.0]))
    result = multiply(
        result,
        quaternion_rotation(node.get("rotation", [0.0, 0.0, 0.0, 1.0])),
    )
    scale = node.get("scale", [1.0, 1.0, 1.0])
    scale_matrix = identity()
    for axis in range(3):
        scale_matrix[axis][axis] = float(scale[axis])
    return multiply(result, scale_matrix)


def camera_world_matrix(document: dict[str, Any]) -> tuple[int, Matrix]:
    camera_nodes = [
        index for index, node in enumerate(document.get("nodes", []))
        if "camera" in node
    ]
    if len(camera_nodes) != 1:
        raise RuntimeError(
            f"expected exactly one glTF camera node, found {len(camera_nodes)}"
        )
    camera_index = camera_nodes[0]
    parents: dict[int, int] = {}
    for parent_index, node in enumerate(document["nodes"]):
        for child in node.get("children", []):
            child_index = int(child)
            if child_index in parents:
                raise RuntimeError(f"glTF node {child_index} has multiple parents")
            parents[child_index] = parent_index
    chain = []
    current = camera_index
    while True:
        chain.append(current)
        if current not in parents:
            break
        current = parents[current]
    world = identity()
    for index in reversed(chain):
        world = multiply(world, node_matrix(document["nodes"][index]))
    return camera_index, rigidize_camera_world(world)


def projection(
    left_degrees: float,
    right_degrees: float,
    down_degrees: float,
    up_degrees: float,
    near: float,
    far: float,
) -> list[float]:
    left = math.tan(math.radians(left_degrees))
    right = math.tan(math.radians(right_degrees))
    down = math.tan(math.radians(down_degrees))
    up = math.tan(math.radians(up_degrees))
    width, height = right - left, up - down
    if not (width > 0.0 and height > 0.0 and 0.0 < near < far):
        raise ValueError("invalid FOV or clip range")
    value = [[0.0] * 4 for _ in range(4)]
    value[0][0] = 2.0 / width
    value[1][1] = 2.0 / height
    value[0][2] = (right + left) / width
    value[1][2] = (up + down) / height
    value[2][2] = far / (near - far)
    value[2][3] = near * far / (near - far)
    value[3][2] = -1.0
    return to_column_major(value)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def scene_path(scene_root: Path, name: str) -> Path:
    return (
        scene_root / "scenes" / name / "gltf"
        / f"{FILE_STEMS[name]}_extended.gltf"
    ).resolve()


def rig_frame(
    base_world: Matrix,
    head_pose: PoseSpec,
    *,
    units_per_meter: float,
    frame_id: str,
) -> dict[str, Any]:
    head_local = pose(
        (
            head_pose.x_m * units_per_meter,
            head_pose.y_m * units_per_meter,
            head_pose.z_m * units_per_meter,
        ),
        yaw=head_pose.yaw,
        pitch=head_pose.pitch,
        roll=head_pose.roll,
    )
    head_world = multiply(base_world, head_local)
    half_ipd = 0.063 * 0.5 * units_per_meter
    near = 0.05 * units_per_meter
    far = 100.0 * units_per_meter
    eye_specs = {
        "left": {
            "offset": (-half_ipd, 0.0, 0.0),
            "fov": (-55.0, 45.0, -48.0, 48.0),
        },
        "right": {
            "offset": (half_ipd, 0.0, 0.0),
            "fov": (-45.0, 55.0, -48.0, 48.0),
        },
    }
    frame: dict[str, Any] = {"id": frame_id}
    for eye, spec in eye_specs.items():
        eye_world = multiply(head_world, translation(*spec["offset"]))
        frame[eye] = {
            "projection": projection(*spec["fov"], near, far),
            "view": to_column_major(rigid_inverse(eye_world)),
        }
    return frame


def replay(
    *,
    base_world: Matrix,
    scene_name: str,
    pose_index: int,
    focus_world: float,
    warmup_frames: int,
) -> dict[str, Any]:
    units_per_meter = focus_world / 4.5
    pose_spec = POSES[pose_index]
    frames = [
        rig_frame(
            base_world,
            pose_spec,
            units_per_meter=units_per_meter,
            frame_id=(
                f"{scene_name}-p{pose_index:02d}-"
                + ("measure" if index == warmup_frames else f"warmup-{index:02d}")
            ),
        )
        for index in range(warmup_frames + 1)
    ]
    return {
        "schema": "tauray.stereo-camera-replay.v1",
        "matrix_layout": "glm_column_major_flattened",
        "clip_space": "vulkan_ndc_xy_minus1_1_z_0_1",
        "rig_id": "quest3-resolution-matched-synthetic-63mm-v1",
        "trajectory_id": f"{scene_name}-d1-static-p{pose_index:02d}",
        "data_classification": {
            "requested_tier": "D1",
            "measurement_source": "synthetic",
            "physical_headset_trace": False,
            "eye_texture_resolution": [1680, 1760],
            "fixed_ipd_meters": 0.063,
            "focus_distance_world": focus_world,
            "units_per_meter": units_per_meter,
            "claim_limit": (
                "Meta Quest 3 eye-texture resolution matched only; projection "
                "and pose are synthetic, not a measured OpenXR calibration"
            ),
        },
        "frames": frames,
    }


def profile(
    *,
    name: str,
    scene_root: Path,
    executable: Path,
    metrics_executable: Path,
    entries: list[dict[str, Any]],
    width: int,
    height: int,
    warmup_frames: int,
    reference_spp: int,
    reference_chunk_spp: int,
    seeds: list[int],
    adaptive_reference: bool,
    devices: tuple[int, ...] = VULKAN_DEVICE_INDICES,
) -> dict[str, Any]:
    adaptive_levels = [
        reference_spp,
        *(value for value in (8192, 16384) if value > reference_spp),
    ]
    return {
        "name": name,
        "scene_root": str(scene_root),
        "executable": str(executable),
        "metrics_executable": str(metrics_executable),
        "width": width,
        "height": height,
        "devices": list(devices),
        "warmup_frames": warmup_frames,
        "measurement_frames": 1,
        "seeds": seeds,
        "master_seed": 20260830,
        "split_seed": 20260830,
        "reference_spp": reference_spp,
        "reference_chunk_spp": reference_chunk_spp,
        "reference_seeds": [940001, 940002],
        "adaptive_reference": {
            "enabled": adaptive_reference,
            "levels": adaptive_levels,
            "minimum_psnr_asinh": 50.0,
            "maximum_p99_relative_error": 0.02,
            "pixel_stride": 16,
        },
        "capture_algorithms": list(CAPTURE_ALGORITHMS),
        "capture_headless_outputs": False,
        "capture_status_outputs": False,
        "request_exact_center": False,
        "data_classification": {
            "D1": (
                "synthetic fixed static head poses; Quest 3 eye-texture "
                "resolution matched; no measured headset trace"
            ),
            "D2": "not captured",
            "D3": "not captured",
        },
        "common_args": [
            "--max-ray-depth=8",
            "--restir.temporal-reuse=on",
            "--restir.canonical-samples=1",
            "--restir.spatial-samples=2",
            "--restir.shift-mapping-type=hybrid-shift",
        ],
        "scenes": entries,
    }


def parse_device_indices(value: str) -> tuple[int, ...]:
    try:
        indices = tuple(int(part) for part in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError("devices must be comma-separated integers") from error
    if not indices or any(index < 0 for index in indices) or len(set(indices)) != len(indices):
        raise argparse.ArgumentTypeError("devices must be unique non-negative indices")
    return indices


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scene-root",
        type=Path,
        default=Path(r"C:\code\scene\gltf-research-scenes"),
    )
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--tauray-exe", type=Path, required=True)
    parser.add_argument("--metrics-exe", type=Path, required=True)
    parser.add_argument("--reference-spp", type=int, default=4096)
    parser.add_argument("--reference-chunk-spp", type=int, default=8)
    parser.add_argument("--warmup-frames", type=int, default=16)
    parser.add_argument("--devices", type=parse_device_indices, default=VULKAN_DEVICE_INDICES,
                        help="Vulkan device indices, e.g. 0 or 0,2 (default: 0)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if len(POSES) != 16:
        raise RuntimeError("the D1-small contract requires exactly sixteen poses")
    scene_names = [str(scene["name"]) for scene in SCENES]
    if len(scene_names) != 10 or len(set(scene_names)) != len(scene_names):
        raise RuntimeError("the D1-small contract requires ten unique scenes")
    if "classroom" in scene_names:
        raise RuntimeError("classroom must be excluded from the D1-small corpus")
    scene_split_counts = {
        split: sum(scene["split"] == split for scene in SCENES)
        for split in EXPECTED_SCENE_SPLIT_COUNTS
    }
    if scene_split_counts != EXPECTED_SCENE_SPLIT_COUNTS:
        raise RuntimeError(
            "unexpected D1-small scene split counts: "
            f"{scene_split_counts!r}"
        )
    if args.reference_spp < 1 or args.reference_chunk_spp < 1:
        raise ValueError("reference SPP values must be positive")
    if args.reference_spp % args.reference_chunk_spp:
        raise ValueError("reference-chunk-spp must divide reference-spp")
    root = args.output_root.resolve()
    scene_root = args.scene_root.resolve()
    executable = args.tauray_exe.resolve()
    metrics_executable = args.metrics_exe.resolve()
    for path in (executable, metrics_executable):
        if not path.is_file():
            raise FileNotFoundError(path)

    entries: list[dict[str, Any]] = []
    scene_records: list[dict[str, Any]] = []
    replay_records: list[dict[str, Any]] = []
    for scene in SCENES:
        name = str(scene["name"])
        source = scene_path(scene_root, name)
        document = json.loads(source.read_text(encoding="utf-8"))
        camera_index, base_world = camera_world_matrix(document)
        scene_records.append(
            {
                "name": name,
                "split": scene["split"],
                "path": str(source),
                "sha256": sha256(source),
                "camera_node": camera_index,
                "base_camera_world": to_column_major(base_world),
                "focus_distance_world": scene["focus_world"],
                "units_per_meter": float(scene["focus_world"]) / 4.5,
                "pbrt_metadata_lights_restored": bool(
                    scene.get("pbrt_metadata_lights", False)
                ),
            }
        )
        for pose_index in range(len(POSES)):
            pose_id = f"p{pose_index:02d}"
            replay_path = root / "config" / "replays" / name / f"{pose_id}.json"
            write_json(
                replay_path,
                replay(
                    base_world=base_world,
                    scene_name=name,
                    pose_index=pose_index,
                    focus_world=float(scene["focus_world"]),
                    warmup_frames=args.warmup_frames,
                ),
            )
            replay_records.append(
                {
                    "scene": name,
                    "pose_id": pose_id,
                    "path": str(replay_path),
                    "sha256": sha256(replay_path),
                }
            )
            entries.append(
                {
                    "name": f"{name}-d1-{pose_id}",
                    "scene_family": name,
                    "split": scene["split"],
                    "pose_id": pose_id,
                    "pose_index": pose_index,
                    "data_tier": "D1-synthetic-static",
                    "rig_profile_id": (
                        "quest3-resolution-matched-synthetic-63mm-v1"
                    ),
                    "path": str(source),
                    "stereo_camera_replay": str(replay_path),
                    "reference_distance_world": scene["focus_world"],
                    "arguments": (
                        ["--gltf-pbrt-metadata-lights=on"]
                        if scene.get("pbrt_metadata_lights") else []
                    ),
                }
            )

    renderer = profile(
        name="stereo_oidn_quest3_d1_small_v1",
        scene_root=scene_root,
        executable=executable,
        metrics_executable=metrics_executable,
        entries=entries,
        width=1680,
        height=1760,
        warmup_frames=args.warmup_frames,
        reference_spp=args.reference_spp,
        reference_chunk_spp=args.reference_chunk_spp,
        seeds=list(NOISY_SEEDS),
        adaptive_reference=True,
        devices=args.devices,
    )
    renderer_path = root / "config" / "renderer.json"
    write_json(renderer_path, renderer)

    preflight_entries = [dict(entry) for entry in entries]
    preflight = profile(
        name="stereo_oidn_quest3_d1_small_v1_preflight",
        scene_root=scene_root,
        executable=executable,
        metrics_executable=metrics_executable,
        entries=preflight_entries,
        width=168,
        height=176,
        warmup_frames=1,
        reference_spp=1,
        reference_chunk_spp=1,
        seeds=[339999],
        adaptive_reference=False,
        devices=args.devices,
    )
    preflight_path = root / "config" / "renderer-preflight.json"
    write_json(preflight_path, preflight)

    capacity_pilot_entries = [
        dict(entry)
        for entry in entries
        if entry["scene_family"] == CAPACITY_PILOT_SCENE
        and entry["pose_id"] in CAPACITY_PILOT_POSE_IDS
    ]
    if len(capacity_pilot_entries) != len(CAPACITY_PILOT_POSE_IDS):
        raise RuntimeError("capacity pilot did not select every requested state")
    capacity_pilot = profile(
        name="stereo_oidn_quest3_d1_small_v1_capacity_pilot",
        scene_root=scene_root,
        executable=executable,
        metrics_executable=metrics_executable,
        entries=capacity_pilot_entries,
        width=1680,
        height=1760,
        warmup_frames=1,
        reference_spp=1,
        reference_chunk_spp=1,
        seeds=list(NOISY_SEEDS),
        adaptive_reference=False,
        devices=args.devices,
    )
    capacity_pilot_path = root / "config" / "renderer-capacity-pilot.json"
    write_json(capacity_pilot_path, capacity_pilot)

    samples_per_state = len(NOISY_SEEDS) * len(CAPTURE_ALGORITHMS)
    state_split_counts = {
        split: count * len(POSES) for split, count in scene_split_counts.items()
    }
    sample_split_counts = {
        split: count * samples_per_state
        for split, count in state_split_counts.items()
    }
    generation = {
        "schema": "tauray.stereo-oidn.quest3-d1-small-config.v1",
        "created_for": "Quest3-resolution D1-small Stereo OIDN training corpus",
        "dimensions_per_eye": [1680, 1760],
        "state_count": len(entries),
        "capture_algorithms": list(CAPTURE_ALGORITHMS),
        "reuse_modes": list(CAPTURE_ALGORITHMS.values()),
        "noisy_seeds": list(NOISY_SEEDS),
        "noisy_seed_count": len(NOISY_SEEDS),
        "samples_per_state": samples_per_state,
        "sample_count": len(entries) * samples_per_state,
        "scene_split_counts": scene_split_counts,
        "state_split_counts": state_split_counts,
        "sample_split_counts": sample_split_counts,
        "capacity_pilot": {
            "scene": CAPACITY_PILOT_SCENE,
            "pose_ids": list(CAPACITY_PILOT_POSE_IDS),
            "state_count": len(capacity_pilot_entries),
            "sample_count": len(capacity_pilot_entries) * samples_per_state,
            "reference_spp": 1,
        },
        "device_execution": {
            "vulkan_physical_device_indices": list(args.devices),
            "reference_strategy": "single multi-device Tauray process",
            "stereo_v21_strategy": "one concurrent single-device queue per GPU",
            "state_affinity": "all seeds and reuse modes for one state use one GPU",
        },
        "reference_seed_count": 2,
        "reference_spp": args.reference_spp,
        "reference_policy": {
            "initial_spp_per_seed": args.reference_spp,
            "escalation_spp": [8192, 16384],
            "decision_source": "reference-seed disagreement only",
            "minimum_psnr_asinh": 50.0,
            "maximum_p99_relative_error": 0.02,
            "pixel_stride": 16,
            "model_outputs_used": False,
            "refinement": "weighted independent supplemental chunks",
            "lower_spp_samples_reused": True,
        },
        "scenes": scene_records,
        "excluded_scenes": [
            {
                "name": "classroom",
                "reason": (
                    "explicitly excluded from the complete D1-small corpus"
                ),
            }
        ],
        "poses_meters": [pose.__dict__ for pose in POSES],
        "replays": replay_records,
        "profiles": {
            "capture": {
                "path": str(renderer_path),
                "sha256": sha256(renderer_path),
            },
            "preflight": {
                "path": str(preflight_path),
                "sha256": sha256(preflight_path),
            },
            "capacity_pilot": {
                "path": str(capacity_pilot_path),
                "sha256": sha256(capacity_pilot_path),
            },
        },
        "limitations": [
            "No physical Meta Quest 3/OpenXR trace was available.",
            "Only the requested 1680x1760 eye-texture resolution is Quest-3 matched.",
            "Projection, IPD and head poses are deterministic synthetic values.",
            "All selected glTF assets are static; this is D1 only.",
            "Classroom is intentionally excluded from every dataset split.",
            "Kitchen was used by prior overfit experiments and is not a pristine test scene.",
        ],
    }
    generation_path = root / "config" / "generation_manifest.json"
    write_json(generation_path, generation)
    print(renderer_path)
    print(preflight_path)
    print(capacity_pilot_path)
    print(generation_path)


if __name__ == "__main__":
    main()
