"""Renderer capture orchestration and capture-manifest discovery."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping

from .io import (
    CAPTURE_SCHEMA,
    PipelineError,
    file_record,
    provenance,
    read_json,
    read_manifest,
    verify_file_record,
    write_manifest,
)


CAPTURE_ALGORITHMS = {"B": "off", "C": "on"}
STAGE_SCHEMA = "tauray.stereo_oidn_capture.v1"
SYNCHRONOUS_AOVS = frozenset(
    {
        "beauty",
        "albedo",
        "shading_normal",
        "flat_normal",
        "depth",
        "material",
        "surface_key",
        "confidence",
    }
)
DEFAULT_AOVS = (
    "world-pos",
    "world-normal",
    "material",
    "surface-key",
    "albedo",
    "distance",
)


def _validate_synchronous_stage(
    stage: Mapping[str, Any],
    *,
    path: Path,
    algorithm: str,
    seed: int,
    width: int,
    height: int,
    frames: range,
    center_requested: bool,
    camera_sequence_required: bool = False,
) -> None:
    """Cross-check the renderer-owned manifest before accepting its files."""

    if stage.get("schema") != STAGE_SCHEMA:
        raise PipelineError(f"unexpected synchronous capture schema in {path}")
    renderer = stage.get("renderer", {})
    expected_reuse = CAPTURE_ALGORITHMS[algorithm] == "on"
    if (
        int(renderer.get("width", -1)) != width
        or int(renderer.get("height", -1)) != height
        or int(renderer.get("global_seed", -1)) != seed
        or bool(renderer.get("stereo_reuse")) != expected_reuse
    ):
        raise PipelineError(
            f"synchronous renderer metadata does not match profile/cell: {path}"
        )
    center = stage.get("center_job", {})
    if bool(center.get("requested")) != center_requested:
        raise PipelineError(
            f"synchronous center-request provenance does not match profile: {path}"
        )
    aovs = stage.get("capture", {}).get("aovs", [])
    declared = {str(item.get("name")) for item in aovs if isinstance(item, Mapping)}
    if declared != SYNCHRONOUS_AOVS:
        raise PipelineError(
            f"synchronous capture AOV contract mismatch in {path}: {sorted(declared)}"
        )
    entries = stage.get("frames", [])
    captured = {int(entry["frame"]) for entry in entries}
    if captured != set(frames):
        raise PipelineError(
            f"synchronous capture frame set does not match profile: {path}"
        )
    if camera_sequence_required:
        sequence = stage.get("camera_sequence")
        if not isinstance(sequence, Mapping) or sequence.get("schema") != (
            "tauray.stereo-camera-replay.v1"
        ):
            raise PipelineError(
                f"synchronous capture is missing camera-sequence provenance: {path}"
            )
        frame_ids = sequence.get("frame_ids")
        if not isinstance(frame_ids, list):
            raise PipelineError(
                f"synchronous camera-sequence frame IDs are invalid: {path}"
            )
        for entry in entries:
            source_index = int(entry.get("camera_sequence_index", -1))
            if (
                source_index != int(entry["frame"])
                or source_index < 0
                or source_index >= len(frame_ids)
                or str(entry.get("camera_sequence_id"))
                != str(frame_ids[source_index])
            ):
                raise PipelineError(
                    f"synchronous camera-sequence frame mapping is invalid: {path}"
                )
    for entry in entries:
        if set(entry.get("cameras", {})) != {"left", "right"}:
            raise PipelineError(f"synchronous capture camera pair is incomplete: {path}")
        for eye in ("left", "right"):
            if set(entry.get("files", {}).get(eye, {})) != SYNCHRONOUS_AOVS:
                raise PipelineError(
                    f"synchronous capture files are incomplete for {eye}: {path}"
                )


def _resolved_path(value: str | Path, *, base: Path, repo: Path) -> Path:
    expanded = str(value).replace("{repo}", str(repo))
    path = Path(expanded)
    if not path.is_absolute():
        path = base / path
    return path.resolve()


def renderer_profile_from_config(config_path: str | Path, repo: str | Path) -> Path:
    path = Path(config_path).resolve()
    config = read_json(path)
    if not isinstance(config, dict):
        raise PipelineError(f"configuration must be a JSON object: {path}")
    if "width" in config and "scenes" in config:
        return path
    renderer_profile = config.get("renderer_profile")
    if not renderer_profile:
        raise PipelineError(f"configuration has no renderer_profile: {path}")
    return _resolved_path(renderer_profile, base=path.parent, repo=Path(repo).resolve())


def _planned_file(path: Path, planned: bool, cache: dict[Path, dict[str, Any]]) -> dict[str, Any]:
    resolved = path.resolve()
    if resolved in cache:
        return cache[resolved]
    if planned:
        record = (
            {**file_record(resolved), "planned": True}
            if resolved.is_file()
            else {"path": str(resolved), "planned": True}
        )
    else:
        record = file_record(resolved)
    cache[resolved] = record
    return record


def discover_capture(
    profile_path: str | Path,
    experiment_root: str | Path,
    *,
    repo: str | Path,
    planned: bool = False,
    scene_root: str | Path | None = None,
) -> dict[str, Any]:
    """Build the canonical capture manifest from an existing runner output."""

    profile_source = Path(profile_path).resolve()
    profile = read_json(profile_source)
    if not isinstance(profile, dict):
        raise PipelineError("renderer profile must be a JSON object")
    root = Path(experiment_root).resolve()
    repo_path = Path(repo).resolve()
    scene_root_value = scene_root or profile.get(
        "scene_root", repo_path.parent / "scene"
    )
    scene_root_path = _resolved_path(
        scene_root_value, base=profile_source.parent, repo=repo_path
    )
    cache: dict[Path, dict[str, Any]] = {}
    width = int(profile["width"])
    height = int(profile["height"])
    warmup = int(profile["warmup_frames"])
    total = warmup + int(profile["measurement_frames"])
    aov_names = tuple(profile.get("prepare_aovs", DEFAULT_AOVS))
    algorithms = profile.get("capture_algorithms", list(CAPTURE_ALGORITHMS))
    unsupported = [name for name in algorithms if name not in CAPTURE_ALGORITHMS]
    if unsupported:
        raise PipelineError(f"unsupported stereo OIDN capture algorithms: {unsupported}")
    adaptive_enabled = bool(
        profile.get("adaptive_reference", {}).get("enabled", False)
    )
    adaptive_report_path = root / "adaptive_reference_report.json"
    adaptive_report: dict[str, Any] | None = None
    planned_adaptive_policy: dict[str, Any] | None = None
    reference_spp_by_state: dict[tuple[str, int | None], int] = {}
    if adaptive_enabled:
        adaptive_profile = profile["adaptive_reference"]
        planned_adaptive_policy = {
            "levels": [int(value) for value in adaptive_profile["levels"]],
            "minimum_psnr_asinh": float(
                adaptive_profile.get("minimum_psnr_asinh", 50.0)
            ),
            "maximum_p99_relative_error": float(
                adaptive_profile.get("maximum_p99_relative_error", 0.02)
            ),
            "pixel_stride": int(adaptive_profile.get("pixel_stride", 16)),
            "decision_source": "independent_reference_seed_disagreement",
            "model_outputs_used": False,
            "refinement": "weighted_independent_supplemental_chunks",
            "lower_spp_samples_reused": True,
        }
    if adaptive_enabled and not planned:
        adaptive_report = read_json(adaptive_report_path)
        if (
            adaptive_report.get("schema")
            != "tauray.stereo-oidn.adaptive-reference.v1"
            or not adaptive_report.get("complete")
        ):
            raise PipelineError(
                f"adaptive reference report is incomplete: {adaptive_report_path}"
            )
        for state in adaptive_report.get("states", []):
            key = (
                str(state["scene"]),
                int(state["frame"]) if state.get("frame") is not None else None,
            )
            if key in reference_spp_by_state:
                raise PipelineError(f"duplicate adaptive reference state: {key}")
            reference_spp_by_state[key] = int(state["final_spp_per_seed"])
        expected_reference_states = {
            (str(scene["name"]), frame)
            for scene in profile["scenes"]
            for frame in (
                range(warmup, total)
                if scene.get("stereo_camera_replay") is not None
                else (None,)
            )
        }
        if set(reference_spp_by_state) != expected_reference_states:
            raise PipelineError(
                "adaptive reference report does not cover every captured state"
            )

    synchronous_manifests: dict[tuple[str, int, str], tuple[Path, dict[str, Any]]] = {}
    if not planned:
        for scene in profile["scenes"]:
            scene_name = str(scene["name"])
            for seed_value in profile["seeds"]:
                seed = int(seed_value)
                for algorithm in algorithms:
                    stage_path = (
                        root / "runs" / scene_name / str(seed) / str(algorithm)
                        / "oidn-capture" / "manifest.json"
                    )
                    if stage_path.is_file():
                        stage = read_json(stage_path)
                        _validate_synchronous_stage(
                            stage,
                            path=stage_path,
                            algorithm=str(algorithm),
                            seed=seed,
                            width=width,
                            height=height,
                            frames=range(warmup, total),
                            center_requested=bool(
                                profile.get("request_exact_center", False)
                            ),
                            camera_sequence_required=(
                                scene.get("stereo_camera_replay") is not None
                            ),
                        )
                        synchronous_manifests[(scene_name, seed, str(algorithm))] = (
                            stage_path,
                            stage,
                        )
        expected_stage_count = (
            len(profile["scenes"]) * len(profile["seeds"]) * len(algorithms)
        )
        if synchronous_manifests and len(synchronous_manifests) != expected_stage_count:
            raise PipelineError(
                "partial synchronous capture set; every scene/seed/reuse cell is required"
            )

    scenes: list[dict[str, Any]] = []
    references_by_scene_frame: dict[
        tuple[str, int], list[list[dict[str, Any]]]
    ] = {}
    for scene_config in profile["scenes"]:
        scene_name = str(scene_config["name"])
        prepared = root / "prepared" / scene_name
        replay_dataset = scene_config.get("stereo_camera_replay") is not None
        camera_sequence: dict[str, Any] | None = None
        if replay_dataset:
            replay_text = str(scene_config["stereo_camera_replay"]).replace(
                "{repo}", str(repo_path)
            ).replace("{scene_root}", str(scene_root_path))
            replay_path = Path(replay_text)
            if not replay_path.is_absolute():
                replay_path = profile_source.parent / replay_path
            camera_sequence = _planned_file(
                replay_path.resolve(), planned, cache
            )
        if replay_dataset:
            references: list[list[dict[str, Any]]] = []
            for frame in range(warmup, total):
                references_by_scene_frame[(scene_name, frame)] = [
                    [
                        _planned_file(
                            prepared
                            / f"reference-{split}"
                            / f"frame_{frame:06d}"
                            / f"eye_{eye}_0.raw",
                            planned,
                            cache,
                        )
                        for eye in range(2)
                    ]
                    for split in range(2)
                ]
        else:
            references = [
                [
                    _planned_file(
                        prepared / f"reference-{split}" / f"eye_{eye}_0.raw",
                        planned,
                        cache,
                    )
                    for eye in range(2)
                ]
                for split in range(2)
            ]
        aovs = {
            name: [
                _planned_file(
                    prepared / "aov" / name / f"eye_{eye}_0.raw",
                    planned,
                    cache,
                )
                for eye in range(2)
            ]
            for name in aov_names
        } if not synchronous_manifests else {}
        cameras = [
            _planned_file(
                prepared / "aov" / "world-pos" / f"camera{eye}.json",
                planned,
                cache,
            )
            for eye in range(2)
        ] if not synchronous_manifests else []
        center_aovs: dict[str, Any] = {}
        center_camera: dict[str, Any] | None = None
        if bool(profile.get("capture_center_aovs", False)):
            center_aovs = {
                name: _planned_file(
                    prepared / "center-aov" / name / "eye_0_0.raw",
                    planned,
                    cache,
                )
                for name in aov_names
            }
            center_camera = _planned_file(
                prepared / "center-aov" / "world-pos" / "camera.json",
                planned,
                cache,
            )
        offline_center: dict[str, Any] | None = None
        offline_center_by_frame: dict[str, dict[str, Any]] = {}
        if bool(profile.get("request_exact_center", False)):
            center_manifest_path = prepared / "center-job" / "manifest.json"
            if planned:
                offline_center = {
                    "manifest": _planned_file(center_manifest_path, True, cache)
                }
            else:
                center_manifest = read_json(center_manifest_path)
                center_schema = center_manifest.get("schema")
                if center_schema not in (
                    "tauray.stereo-oidn.center-capture.v1",
                    "tauray.stereo-oidn.center-capture.v2",
                ):
                    raise PipelineError(
                        f"unexpected offline center schema: {center_manifest_path}"
                    )
                if center_schema.endswith(".v1"):
                    offline_center = {
                        "manifest": _planned_file(center_manifest_path, False, cache),
                        "camera": _planned_file(
                            center_manifest_path.parent / center_manifest["camera"],
                            False,
                            cache,
                        ),
                        "aovs": {
                            name: _planned_file(
                                center_manifest_path.parent / path, False, cache
                            )
                            for name, path in center_manifest["aovs"].items()
                        },
                        "coordinate_system": center_manifest["coordinate_system"],
                    }
                else:
                    for entry in center_manifest.get("frames", []):
                        frame = int(entry["frame"])
                        offline_center_by_frame[str(frame)] = {
                            "manifest": _planned_file(
                                center_manifest_path, False, cache
                            ),
                            "camera": _planned_file(
                                center_manifest_path.parent / entry["camera"],
                                False,
                                cache,
                            ),
                            "aovs": {
                                name: _planned_file(
                                    center_manifest_path.parent / path,
                                    False,
                                    cache,
                                )
                                for name, path in entry["aovs"].items()
                            },
                            "coordinate_system": center_manifest[
                                "coordinate_system"
                            ],
                            "frame_id": entry["frame_id"],
                            "scene_time_seconds": entry.get(
                                "scene_time_seconds"
                            ),
                        }
        scenes.append(
            {
                "name": scene_name,
                "scene_family": str(
                    scene_config.get("scene_family", scene_name)
                ),
                "split": scene_config.get("split"),
                "pose_id": scene_config.get("pose_id"),
                "pose_index": scene_config.get("pose_index"),
                "data_tier": scene_config.get("data_tier"),
                "rig_profile_id": scene_config.get("rig_profile_id"),
                "zero_disparity_distance": (
                    float(scene_config["zero_disparity_distance"])
                    if "zero_disparity_distance" in scene_config
                    else None
                ),
                "references": references,
                "references_by_frame": {
                    str(frame): references_by_scene_frame[(scene_name, frame)]
                    for frame in range(warmup, total)
                    if (scene_name, frame) in references_by_scene_frame
                },
                "reference_spp": (
                    reference_spp_by_state.get(
                        (scene_name, None), int(profile["reference_spp"])
                    )
                    if not replay_dataset else None
                ),
                "reference_spp_by_frame": (
                    {
                        str(frame): reference_spp_by_state.get(
                            (scene_name, frame), int(profile["reference_spp"])
                        )
                        for frame in range(warmup, total)
                    }
                    if replay_dataset else {}
                ),
                "aovs": aovs,
                "cameras": cameras,
                "center_aovs": center_aovs,
                "center_camera": center_camera,
                "offline_center": offline_center,
                "offline_center_by_frame": offline_center_by_frame,
                "camera_sequence": camera_sequence,
                "geometry": (
                    _planned_file(prepared / "geometry.bin", planned, cache)
                    if not synchronous_manifests else None
                ),
            }
        )

    samples: list[dict[str, Any]] = []
    for scene in profile["scenes"]:
        scene_name = str(scene["name"])
        for seed_value in profile["seeds"]:
            seed = int(seed_value)
            for frame in range(warmup, total):
                for algorithm in algorithms:
                    reuse = CAPTURE_ALGORITHMS[str(algorithm)]
                    directory = root / "runs" / scene_name / str(seed) / str(algorithm)
                    sample_id = (
                        f"{scene_name}__s{seed}__f{frame:06d}__reuse-{reuse}"
                    )
                    sample: dict[str, Any] = {
                        "id": sample_id,
                        "scene": scene_name,
                        "scene_family": str(
                            scene.get("scene_family", scene_name)
                        ),
                        "split": scene.get("split"),
                        "pose_id": scene.get("pose_id"),
                        "pose_index": scene.get("pose_index"),
                        "data_tier": scene.get("data_tier"),
                        "rig_profile_id": scene.get("rig_profile_id"),
                        "seed": seed,
                        "frame": frame,
                        "reuse": reuse,
                        "algorithm": str(algorithm),
                    }
                    dynamic_references = references_by_scene_frame.get(
                        (scene_name, frame)
                    )
                    if dynamic_references is not None:
                        sample["references"] = dynamic_references
                    reference_frame = (
                        frame
                        if scene.get("stereo_camera_replay") is not None
                        else None
                    )
                    sample["reference_spp"] = reference_spp_by_state.get(
                        (scene_name, reference_frame),
                        int(profile["reference_spp"]),
                    )
                    stage_entry = synchronous_manifests.get(
                        (scene_name, seed, str(algorithm))
                    )
                    if stage_entry is not None:
                        stage_path, stage = stage_entry
                        frame_entries = {
                            int(entry["frame"]): entry for entry in stage.get("frames", [])
                        }
                        if frame not in frame_entries:
                            raise PipelineError(
                                f"synchronous capture {stage_path} has no frame {frame}"
                            )
                        entry = frame_entries[frame]
                        files: dict[str, dict[str, Any]] = {}
                        for eye in ("left", "right"):
                            files[eye] = {
                                name: _planned_file(
                                    stage_path.parent / relative,
                                    False,
                                    cache,
                                )
                                for name, relative in entry["files"][eye].items()
                            }
                        sample.update(
                            {
                                "synchronous": True,
                                "stage_manifest": _planned_file(
                                    stage_path, False, cache
                                ),
                                "files": files,
                                "cameras": entry["cameras"],
                                "ipd": float(entry["ipd"]),
                                "stage_renderer": stage["renderer"],
                                "center_job": stage.get("center_job", {}),
                            }
                        )
                        sequence = stage.get("camera_sequence")
                        if isinstance(sequence, Mapping):
                            source_index = int(entry["camera_sequence_index"])
                            scene_times = sequence.get("scene_time_seconds", [])
                            sample["camera_sequence_index"] = source_index
                            sample["camera_sequence_id"] = str(
                                entry["camera_sequence_id"]
                            )
                            sample["scene_time_seconds"] = (
                                scene_times[source_index]
                                if source_index < len(scene_times)
                                else None
                            )
                    else:
                        sample["color"] = [
                            _planned_file(
                                directory / f"eye_{eye}_{frame}.raw",
                                planned,
                                cache,
                            )
                            for eye in range(2)
                        ]
                    samples.append(sample)
    value = {
        "schema": CAPTURE_SCHEMA,
        "planned": planned,
        "profile": file_record(profile_source) if not planned else {"path": str(profile_source)},
        "renderer_manifest": (
            _planned_file(root / "manifest.json", planned, cache)
        ),
        "experiment_root": str(root),
        "dimensions": {"width": width, "height": height},
        "reference_spp": int(profile["reference_spp"]),
        "reference_policy": (
            adaptive_report.get("policy")
            if adaptive_report is not None
            else planned_adaptive_policy
            if planned_adaptive_policy is not None
            else {
                "levels": [int(profile["reference_spp"])],
                "decision_source": "fixed",
                "model_outputs_used": False,
            }
        ),
        "adaptive_reference_report": (
            file_record(adaptive_report_path)
            if adaptive_report is not None
            else _planned_file(adaptive_report_path, True, cache)
            if planned_adaptive_policy is not None and planned
            else None
        ),
        "reuse_modes": [
            CAPTURE_ALGORITHMS[str(algorithm)] for algorithm in algorithms
        ],
        "synchronous_stage": bool(synchronous_manifests),
        "scenes": scenes,
        "samples": samples,
        "provenance": provenance(repo),
    }
    return value


def _manifest_file_records(value: object) -> list[Mapping[str, Any]]:
    records: list[Mapping[str, Any]] = []
    if isinstance(value, Mapping):
        if {"path", "bytes", "sha256"}.issubset(value):
            records.append(value)
        for item in value.values():
            records.extend(_manifest_file_records(item))
    elif isinstance(value, list):
        for item in value:
            records.extend(_manifest_file_records(item))
    return records


def _sealed_capture_is_current(
    manifest_path: Path,
    *,
    planned: bool,
    profile_path: Path,
    renderer_manifest_path: Path,
) -> bool:
    """Return true only when a sealed hand-off still describes current files."""

    if not manifest_path.is_file():
        return False
    try:
        manifest = read_manifest(manifest_path, CAPTURE_SCHEMA)
        if bool(manifest.get("planned")) != planned:
            return False
        profile_record = manifest.get("profile")
        renderer_record = manifest.get("renderer_manifest")
        if not isinstance(profile_record, Mapping) or not isinstance(
            renderer_record, Mapping
        ):
            return False
        if Path(str(profile_record["path"])).resolve() != profile_path.resolve():
            return False
        if (
            Path(str(renderer_record["path"])).resolve()
            != renderer_manifest_path.resolve()
        ):
            return False
        records = _manifest_file_records(manifest)
        if not records:
            return False
        for record in records:
            verify_file_record(record, manifest_path.parent)
        return True
    except (KeyError, OSError, PipelineError, TypeError, ValueError):
        return False


def run_capture(
    config_path: str | Path,
    *,
    repo: str | Path,
    output_root: str | Path,
    executable: str | Path | None = None,
    metrics_executable: str | Path | None = None,
    scene_root: str | Path | None = None,
    dry_run: bool = False,
) -> Path:
    """Invoke the compatible Tauray runner and return its sealed manifest."""

    repo_path = Path(repo).resolve()
    profile_path = renderer_profile_from_config(config_path, repo_path)
    profile = read_json(profile_path)
    experiment_root = Path(output_root).resolve() / str(profile["name"])
    runner = repo_path / "tools" / "run_stereo_v21_experiment.py"
    if not runner.is_file():
        raise PipelineError(f"capture runner is missing: {runner}")
    command = [
        sys.executable,
        str(runner),
        "capture",
        "--profile",
        str(profile_path),
        "--output-root",
        str(Path(output_root).resolve()),
        "--keep-raw",
        "all",
    ]
    for option, value in (
        ("--exe", executable),
        ("--metrics-exe", metrics_executable),
        ("--scene-root", scene_root),
    ):
        if value is not None:
            command.extend((option, str(Path(value).resolve())))
    if dry_run:
        command.append("--dry-run")
    completed = subprocess.run(command, cwd=repo_path, check=False)
    if completed.returncode != 0:
        raise PipelineError(f"renderer capture failed with exit code {completed.returncode}")
    manifest_path = experiment_root / "stereo_oidn_capture_manifest.json"
    # Reuse the sealed envelope only after checking the dry-run state, both
    # source manifests, and every hashed file it names.  This keeps a true
    # no-op capture byte-stable while preventing a dry-run plan or stale stage
    # output from surviving a real renderer invocation.
    if _sealed_capture_is_current(
        manifest_path,
        planned=dry_run,
        profile_path=profile_path,
        renderer_manifest_path=experiment_root / "manifest.json",
    ):
        return manifest_path
    manifest = discover_capture(
        profile_path,
        experiment_root,
        repo=repo_path,
        planned=dry_run,
        scene_root=scene_root,
    )
    write_manifest(manifest_path, manifest)
    return manifest_path


__all__ = [
    "CAPTURE_ALGORITHMS",
    "DEFAULT_AOVS",
    "discover_capture",
    "renderer_profile_from_config",
    "run_capture",
]
