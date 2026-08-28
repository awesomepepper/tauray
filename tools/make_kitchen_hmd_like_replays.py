#!/usr/bin/env python3
"""Create clearly labelled synthetic D1/D2 rig replays for Kitchen.

The generated files exercise Tauray's tracked stereo-camera replay contract,
but they are not measurements from a physical headset.  D1 repeats a fixed
calibrated rig pose.  D2 adds a short, smooth head trajectory while the glTF
scene itself remains static.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Sequence


Matrix = list[list[float]]


def identity() -> Matrix:
    return [[1.0 if row == column else 0.0 for column in range(4)] for row in range(4)]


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
        raise ValueError("a matrix must contain 16 values")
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
        result[row][3] = -sum(result[row][index] * origin[index] for index in range(3))
    return result


def node_matrix(node: dict[str, Any]) -> Matrix:
    if "matrix" in node:
        return from_column_major(node["matrix"])
    result = translation(*node.get("translation", [0.0, 0.0, 0.0]))
    result = multiply(result, quaternion_rotation(node.get("rotation", [0.0, 0.0, 0.0, 1.0])))
    scale = node.get("scale", [1.0, 1.0, 1.0])
    scale_matrix = identity()
    for axis in range(3):
        scale_matrix[axis][axis] = float(scale[axis])
    return multiply(result, scale_matrix)


def camera_world_matrix(document: dict[str, Any]) -> tuple[int, Matrix]:
    camera_nodes = [index for index, node in enumerate(document.get("nodes", [])) if "camera" in node]
    if len(camera_nodes) != 1:
        raise RuntimeError(f"expected exactly one glTF camera node, found {len(camera_nodes)}")
    camera_index = camera_nodes[0]
    parents: dict[int, int] = {}
    for parent_index, node in enumerate(document["nodes"]):
        for child in node.get("children", []):
            if int(child) in parents:
                raise RuntimeError(f"glTF node {child} has multiple parents")
            parents[int(child)] = parent_index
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
    return camera_index, world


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
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def rig_frame(
    base_world: Matrix,
    head_local: Matrix,
    *,
    frame_id: str,
    scene_time: float | None,
) -> dict[str, Any]:
    head_world = multiply(base_world, head_local)
    # The non-horizontal 63.5 mm baseline, sub-millimetre depth offset and
    # small cant deliberately exercise the general replay path.  These values
    # are synthetic calibration parameters, not a named headset measurement.
    eye_specs = {
        "left": {
            "offset": (-0.03170, 0.00060, 0.0),
            "yaw": 0.30,
            "fov": (-50.0, 40.0, -31.0, 28.0),
            "clip": (0.05, 100.0),
        },
        "right": {
            "offset": (0.03180, -0.00060, 0.00020),
            "yaw": -0.25,
            "fov": (-41.0, 49.0, -30.0, 29.0),
            "clip": (0.05, 100.0),
        },
    }
    frame: dict[str, Any] = {"id": frame_id}
    if scene_time is not None:
        frame["scene_time_seconds"] = scene_time
    for eye, spec in eye_specs.items():
        eye_local = pose(spec["offset"], yaw=float(spec["yaw"]))
        eye_world = multiply(head_world, eye_local)
        fov = spec["fov"]
        near, far = spec["clip"]
        frame[eye] = {
            "projection": projection(*fov, near, far),
            "view": to_column_major(rigid_inverse(eye_world)),
        }
    return frame


def replay(
    *,
    base_world: Matrix,
    tier: str,
) -> dict[str, Any]:
    if tier == "d1":
        motions = [pose((0.0, 0.0, 0.0)) for _ in range(5)]
        times: list[float | None] = [None] * len(motions)
        trajectory = "kitchen-synthetic-fixed-rig-v1"
    elif tier == "d2":
        translations = (
            (0.000, 0.0000, 0.000),
            (0.002, 0.0010, -0.001),
            (0.005, 0.0020, -0.003),
            (0.008, 0.0035, -0.006),
            (0.010, 0.0050, -0.009),
        )
        rotations = (
            (0.00, 0.00, 0.00),
            (0.25, -0.10, 0.05),
            (0.55, -0.20, 0.12),
            (0.85, -0.15, 0.08),
            (1.10, 0.05, -0.02),
        )
        motions = [
            pose(offset, yaw=yaw, pitch=pitch, roll=roll)
            for offset, (yaw, pitch, roll) in zip(translations, rotations)
        ]
        times = [index / 90.0 for index in range(len(motions))]
        trajectory = "kitchen-synthetic-smooth-head-motion-90hz-v1"
    else:
        raise ValueError(tier)
    return {
        "schema": "tauray.stereo-camera-replay.v1",
        "matrix_layout": "glm_column_major_flattened",
        "clip_space": "vulkan_ndc_xy_minus1_1_z_0_1",
        "rig_id": "synthetic-asymmetric-hmd-like-rig-v1",
        "trajectory_id": trajectory,
        "data_classification": {
            "requested_tier": tier.upper(),
            "measurement_source": "synthetic",
            "physical_headset_trace": False,
            "scene_animation": False,
            "claim_limit": (
                "renderer and model plumbing evaluation only; not evidence of "
                "generalization to a measured HMD/runtime"
            ),
        },
        "frames": [
            rig_frame(
                base_world,
                motion,
                frame_id=f"{tier}-frame-{index:03d}",
                scene_time=times[index],
            )
            for index, motion in enumerate(motions)
        ],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scene",
        type=Path,
        default=Path(r"C:\code\scene\gltf-research-scenes\scenes\kitchen\gltf\kitchen_extended.gltf"),
    )
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--tauray-exe", type=Path, required=True)
    parser.add_argument("--metrics-exe", type=Path, required=True)
    parser.add_argument("--reference-spp", type=int, default=4096)
    parser.add_argument("--reference-chunk-spp", type=int, default=8)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    scene = args.scene.resolve()
    root = args.output_root.resolve()
    document = json.loads(scene.read_text(encoding="utf-8"))
    camera_index, base_world = camera_world_matrix(document)
    replay_paths: dict[str, Path] = {}
    replay_records = []
    for tier in ("d1", "d2"):
        path = root / "config" / f"kitchen-{tier}-synthetic-replay.json"
        write_json(path, replay(base_world=base_world, tier=tier))
        replay_paths[tier] = path
        replay_records.append({"tier": tier.upper(), "path": str(path), "sha256": sha256(path)})

    profile = {
        "name": "stereo_oidn_kitchen_d1_d2_synthetic_720p_eval",
        "scene_root": str(scene.parents[3]),
        "executable": str(args.tauray_exe.resolve()),
        "metrics_executable": str(args.metrics_exe.resolve()),
        "width": 1280,
        "height": 720,
        "warmup_frames": 2,
        "measurement_frames": 3,
        "seeds": [2701],
        "master_seed": 20260828,
        "reference_spp": args.reference_spp,
        "reference_chunk_spp": args.reference_chunk_spp,
        "reference_seeds": [930001, 930002],
        "capture_algorithms": ["B", "C"],
        "request_exact_center": False,
        "bootstrap_replicates": 200,
        "permutation_trials": 1000,
        "formal_gates": False,
        "data_classification": {
            "D1": "synthetic HMD-like fixed rig; no physical headset trace",
            "D2": "synthetic HMD-like head motion at 90 Hz; static Kitchen scene",
            "D3": "not captured",
        },
        "common_args": [
            "--max-ray-depth=8",
            "--restir.temporal-reuse=on",
            "--restir.canonical-samples=1",
            "--restir.spatial-samples=2",
            "--restir.shift-mapping-type=hybrid-shift",
        ],
        "scenes": [
            {
                "name": "kitchen-d1-synthetic-static",
                "path": str(scene),
                "stereo_camera_replay": str(replay_paths["d1"]),
                "arguments": [],
                "data_tier": "D1-synthetic",
            },
            {
                "name": "kitchen-d2-synthetic-motion-static-scene",
                "path": str(scene),
                "stereo_camera_replay": str(replay_paths["d2"]),
                "arguments": [],
                "data_tier": "D2-synthetic-head-motion-only",
            },
        ],
    }
    profile_path = root / "config" / "renderer.json"
    write_json(profile_path, profile)
    manifest = {
        "schema": "tauray.stereo-oidn.kitchen-synthetic-d1-d2-config.v1",
        "scene": {"path": str(scene), "sha256": sha256(scene), "camera_node": camera_index},
        "base_camera_world": to_column_major(base_world),
        "replays": replay_records,
        "profile": {"path": str(profile_path), "sha256": sha256(profile_path)},
        "limitations": [
            "No physical HMD or OpenXR runtime trace was available.",
            "Kitchen has no animation; D2 changes head pose only.",
            "Results are within-scene pose/rig-shift tests for Kitchen-overfit checkpoints.",
        ],
    }
    manifest_path = root / "config" / "generation_manifest.json"
    write_json(manifest_path, manifest)
    print(profile_path)
    print(manifest_path)


if __name__ == "__main__":
    main()
