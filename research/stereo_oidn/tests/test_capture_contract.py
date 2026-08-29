from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import stereo_oidn.preprocess as preprocess_module
from stereo_oidn.capture import (
    STAGE_SCHEMA,
    SYNCHRONOUS_AOVS,
    _validate_synchronous_stage,
    discover_capture,
)
from stereo_oidn.io import (
    CAPTURE_SCHEMA,
    DATASET_SCHEMA,
    PipelineError,
    read_manifest,
    write_manifest,
)


def stage_manifest() -> dict:
    files = {name: f"left/{name}/{name}_000004.exr" for name in SYNCHRONOUS_AOVS}
    files["surface_key"] = "left/surface_key/surface_key_000004.u32"
    return {
        "schema": STAGE_SCHEMA,
        "renderer": {
            "width": 19,
            "height": 17,
            "global_seed": 23,
            "stereo_reuse": False,
        },
        "capture": {"aovs": [{"name": name} for name in SYNCHRONOUS_AOVS]},
        "center_job": {"requested": True},
        "frames": [
            {
                "frame": 4,
                "cameras": {"left": {}, "right": {}},
                "files": {"left": dict(files), "right": dict(files)},
            }
        ],
    }


def test_synchronous_contract_accepts_shading_normal() -> None:
    _validate_synchronous_stage(
        stage_manifest(),
        path=Path("manifest.json"),
        algorithm="B",
        seed=23,
        width=19,
        height=17,
        frames=range(4, 5),
        center_requested=True,
    )


def test_synchronous_contract_rejects_ambiguous_normal_name() -> None:
    stage = stage_manifest()
    stage["capture"]["aovs"] = [
        {"name": "normal" if item["name"] == "shading_normal" else item["name"]}
        for item in stage["capture"]["aovs"]
    ]
    for eye in ("left", "right"):
        stage["frames"][0]["files"][eye]["normal"] = (
            stage["frames"][0]["files"][eye].pop("shading_normal")
        )
    with pytest.raises(PipelineError, match="AOV contract mismatch"):
        _validate_synchronous_stage(
            stage,
            path=Path("manifest.json"),
            algorithm="B",
            seed=23,
            width=19,
            height=17,
            frames=range(4, 5),
            center_requested=True,
        )


def test_synchronous_contract_rejects_wrong_reuse_cell() -> None:
    stage = stage_manifest()
    stage["renderer"]["stereo_reuse"] = True
    with pytest.raises(PipelineError, match="metadata does not match"):
        _validate_synchronous_stage(
            stage,
            path=Path("manifest.json"),
            algorithm="B",
            seed=23,
            width=19,
            height=17,
            frames=range(4, 5),
            center_requested=True,
        )


def test_synchronous_contract_binds_replay_frame_identity() -> None:
    stage = stage_manifest()
    stage["camera_sequence"] = {
        "schema": "tauray.stereo-camera-replay.v1",
        "frame_ids": [f"trace-{index}" for index in range(5)],
        "scene_time_seconds": [index / 90.0 for index in range(5)],
    }
    stage["frames"][0].update(
        {"camera_sequence_index": 4, "camera_sequence_id": "trace-4"}
    )
    _validate_synchronous_stage(
        stage,
        path=Path("manifest.json"),
        algorithm="B",
        seed=23,
        width=19,
        height=17,
        frames=range(4, 5),
        center_requested=True,
        camera_sequence_required=True,
    )
    stage["frames"][0]["camera_sequence_id"] = "trace-3"
    with pytest.raises(PipelineError, match="frame mapping is invalid"):
        _validate_synchronous_stage(
            stage,
            path=Path("manifest.json"),
            algorithm="B",
            seed=23,
            width=19,
            height=17,
            frames=range(4, 5),
            center_requested=True,
            camera_sequence_required=True,
        )


def test_planned_capture_uses_per_frame_replay_targets(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    replay = tmp_path / "trace.json"
    replay.write_text("{}", encoding="utf-8")
    profile = tmp_path / "profile.json"
    profile.write_text(
        json.dumps(
            {
                "name": "tracked-rig",
                "width": 19,
                "height": 17,
                "warmup_frames": 1,
                "measurement_frames": 2,
                "reference_spp": 8,
                "adaptive_reference": {
                    "enabled": True,
                    "levels": [8, 16],
                    "minimum_psnr_asinh": 47.0,
                    "maximum_p99_relative_error": 0.03,
                    "pixel_stride": 4,
                },
                "seeds": [23],
                "capture_algorithms": ["B", "C"],
                "request_exact_center": True,
                "scenes": [
                    {
                        "name": "scene",
                        "path": str(tmp_path / "scene.gltf"),
                        "stereo_camera_replay": str(replay),
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    manifest = discover_capture(
        profile,
        tmp_path / "experiment",
        repo=repo,
        planned=True,
    )
    scene = manifest["scenes"][0]
    assert manifest["reference_policy"] == {
        "levels": [8, 16],
        "minimum_psnr_asinh": 47.0,
        "maximum_p99_relative_error": 0.03,
        "pixel_stride": 4,
        "decision_source": "independent_reference_seed_disagreement",
        "model_outputs_used": False,
        "refinement": "weighted_independent_supplemental_chunks",
        "lower_spp_samples_reused": True,
    }
    assert manifest["adaptive_reference_report"]["planned"] is True
    assert scene["references"] == []
    assert set(scene["references_by_frame"]) == {"1", "2"}
    assert scene["camera_sequence"]["sha256"]
    assert len(manifest["samples"]) == 4
    for sample in manifest["samples"]:
        frame = str(sample["frame"])
        assert sample["references"] == scene["references_by_frame"][frame]


def test_preprocess_binds_dynamic_target_to_matching_frame(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    height, width = 3, 4

    def record(name: str) -> dict[str, object]:
        return {"path": name, "bytes": 1, "sha256": "0" * 64}

    references_by_frame = {
        str(frame): [
            [record(f"reference-{split}-frame-{frame}-eye-{eye}.raw")
             for eye in range(2)]
            for split in range(2)
        ]
        for frame in (1, 2)
    }
    samples = []
    for frame in (1, 2):
        for reuse in ("off", "on"):
            samples.append(
                {
                    "id": f"scene__s7__f{frame:06d}__reuse-{reuse}",
                    "scene": "scene",
                    "seed": 7,
                    "frame": frame,
                    "reuse": reuse,
                    "synchronous": True,
                    "camera_sequence_index": frame,
                    "camera_sequence_id": f"trace-{frame}",
                    "scene_time_seconds": frame / 90.0,
                }
            )
    capture_path = tmp_path / "capture.json"
    write_manifest(
        capture_path,
        {
            "schema": CAPTURE_SCHEMA,
            "dimensions": {"width": width, "height": height},
            "reference_spp": 8,
            "synchronous_stage": True,
            "scenes": [
                {
                    "name": "scene",
                    "references": [],
                    "references_by_frame": references_by_frame,
                    "offline_center": None,
                    "offline_center_by_frame": {},
                }
            ],
            "samples": samples,
        },
    )

    def load_pair(pair: object, *_args: object, **_kwargs: object) -> np.ndarray:
        name = str(pair)
        frame = 2 if "frame-2" in name else 1
        return np.full((2, 4, height, width), frame, np.float32)

    def load_sample(
        sample: dict[str, object], *_args: object, **_kwargs: object
    ) -> dict[str, object]:
        frame = int(sample["frame"])
        normal = np.zeros((2, 3, height, width), np.float32)
        normal[:, 2] = 1
        material = np.zeros((2, 4, height, width), np.float32)
        material[:, 1] = 0.5
        key = np.ones((2, 2, height, width), np.uint32)
        identity = np.eye(4, dtype=np.float64)
        cameras = [
            {
                "projection": identity,
                "inverse_projection": identity,
                "view": identity,
                "inverse_view": identity,
            }
            for _ in range(2)
        ]
        return {
            "beauty": np.full((2, 3, height, width), frame, np.float32),
            "albedo": np.ones((2, 3, height, width), np.float32),
            "shading_normal": normal,
            "flat_normal": normal,
            "depth": np.full((2, 1, height, width), 0.5, np.float32),
            "material": material,
            "confidence": np.ones((2, 1, height, width), np.float32),
            "surface_key": key,
            "cameras": cameras,
        }

    monkeypatch.setattr(preprocess_module, "_load_pair", load_pair)
    monkeypatch.setattr(
        preprocess_module, "_load_synchronous_sample", load_sample
    )
    output = tmp_path / "dataset"
    dataset_path = preprocess_module.preprocess_capture(
        capture_path, output, verify_hashes=False
    )
    dataset = read_manifest(dataset_path, DATASET_SCHEMA)
    archives_by_frame: dict[int, set[str]] = {}
    for sample in dataset["samples"]:
        frame = int(sample["frame"])
        assert sample["camera_sequence_index"] == frame
        assert sample["camera_sequence_id"] == f"trace-{frame}"
        assert sample["scene_time_seconds"] == pytest.approx(frame / 90.0)
        archives_by_frame.setdefault(int(sample["frame"]), set()).add(
            str(sample["static_archive"]["path"])
        )
    assert archives_by_frame[1] != archives_by_frame[2]
    for frame, paths in archives_by_frame.items():
        assert len(paths) == 1
        with np.load(output / next(iter(paths))) as archive:
            assert np.all(archive["target"] == frame)


def test_preprocess_on_only_poses_share_geometry_without_split_leakage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    height, width = 3, 4

    def record(name: str) -> dict[str, object]:
        return {"path": name, "bytes": 1, "sha256": "0" * 64}

    scenes = []
    samples = []
    for pose_index in range(2):
        capture_scene = f"room-d1-p{pose_index:02d}"
        scenes.append(
            {
                "name": capture_scene,
                "scene_family": "room",
                "split": "train",
                "references": [],
                "references_by_frame": {
                    "1": [
                        [record(f"{capture_scene}-reference-{seed}-eye-{eye}.raw")
                         for eye in range(2)]
                        for seed in range(2)
                    ]
                },
                "offline_center": None,
                "offline_center_by_frame": {},
            }
        )
        for seed in (17, 19):
            samples.append(
                {
                    "id": f"{capture_scene}__s{seed}__f000001__reuse-on",
                    "scene": capture_scene,
                    "scene_family": "room",
                    "split": "train",
                    "pose_id": f"p{pose_index:02d}",
                    "pose_index": pose_index,
                    "seed": seed,
                    "frame": 1,
                    "reuse": "on",
                    "synchronous": True,
                }
            )
    capture_path = tmp_path / "capture.json"
    write_manifest(
        capture_path,
        {
            "schema": CAPTURE_SCHEMA,
            "dimensions": {"width": width, "height": height},
            "reference_spp": 8,
            "reuse_modes": ["on"],
            "synchronous_stage": True,
            "scenes": scenes,
            "samples": samples,
        },
    )

    monkeypatch.setattr(
        preprocess_module,
        "_load_pair",
        lambda *_args, **_kwargs: np.ones(
            (2, 4, height, width), dtype=np.float32
        ),
    )

    def load_sample(
        sample: dict[str, object], *_args: object, **_kwargs: object
    ) -> dict[str, object]:
        normal = np.zeros((2, 3, height, width), np.float32)
        normal[:, 2] = 1
        material = np.zeros((2, 4, height, width), np.float32)
        material[:, 1] = 0.5
        identity = np.eye(4, dtype=np.float64)
        return {
            "beauty": np.full(
                (2, 3, height, width), int(sample["seed"]), np.float32
            ),
            "albedo": np.ones((2, 3, height, width), np.float32),
            "shading_normal": normal,
            "flat_normal": normal,
            "depth": np.full((2, 1, height, width), 0.5, np.float32),
            "material": material,
            "confidence": np.ones((2, 1, height, width), np.float32),
            "surface_key": np.ones((2, 2, height, width), np.uint32),
            "cameras": [
                {
                    "projection": identity,
                    "inverse_projection": identity,
                    "view": identity,
                    "inverse_view": identity,
                }
                for _ in range(2)
            ],
        }

    monkeypatch.setattr(preprocess_module, "_load_synchronous_sample", load_sample)
    output = tmp_path / "dataset"
    dataset_path = preprocess_module.preprocess_capture(
        capture_path, output, verify_hashes=False
    )
    dataset = read_manifest(dataset_path, DATASET_SCHEMA)

    assert dataset["reuse_modes"] == ["on"]
    assert dataset["split_policy"]["scene_assignment"] == {"room": "train"}
    assert len(dataset["samples"]) == 4
    assert {sample["scene"] for sample in dataset["samples"]} == {"room"}
    assert {sample["split"] for sample in dataset["samples"]} == {"train"}
    assert {sample["frame"] for sample in dataset["samples"]} == {0, 1}
    geometry_paths = {
        sample["geometry_archive"]["path"] for sample in dataset["samples"]
    }
    assert len(geometry_paths) == 2
