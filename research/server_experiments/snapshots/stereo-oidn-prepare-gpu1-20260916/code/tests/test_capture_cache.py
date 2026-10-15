from __future__ import annotations

import argparse
import importlib.util
import json
import struct
import subprocess
from pathlib import Path

import pytest

from stereo_oidn import capture
from stereo_oidn.io import CAPTURE_SCHEMA, read_manifest, write_manifest


REPO = Path(__file__).resolve().parents[3]
RUNNER_PATH = REPO / "tools" / "run_stereo_v21_experiment.py"
SPEC = importlib.util.spec_from_file_location("stereo_v21_experiment_runner", RUNNER_PATH)
assert SPEC is not None and SPEC.loader is not None
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


def test_prepared_cache_binds_command_inputs_and_output_hashes(tmp_path: Path) -> None:
    directory = tmp_path / "prepared"
    directory.mkdir()
    left = directory / "eye_0_0.raw"
    right = directory / "eye_1_0.raw"
    left.write_bytes(b"left")
    right.write_bytes(b"rght")
    complete = directory / "complete.json"
    command = ["tauray", "--preset=reference"]
    runner.write_prepared_complete(
        complete,
        kind="reference-0",
        directory=directory,
        command=command,
        input_fingerprint="inputs-a",
        outputs=[left, right],
    )

    assert runner.prepared_cache_valid(
        complete,
        directory=directory,
        command=command,
        input_fingerprint="inputs-a",
        outputs=[left, right],
    )
    left.write_bytes(b"LEFT")  # same byte count, different content
    assert not runner.prepared_cache_valid(
        complete,
        directory=directory,
        command=command,
        input_fingerprint="inputs-a",
        outputs=[left, right],
    )
    left.write_bytes(b"left")
    assert not runner.prepared_cache_valid(
        complete,
        directory=directory,
        command=[*command, "--changed"],
        input_fingerprint="inputs-a",
        outputs=[left, right],
    )
    assert not runner.prepared_cache_valid(
        complete,
        directory=directory,
        command=command,
        input_fingerprint="inputs-b",
        outputs=[left, right],
    )


def test_reference_chunking_accumulates_and_rejects_nonfinite_cache(
    tmp_path: Path,
) -> None:
    experiment = runner.Experiment.__new__(runner.Experiment)
    experiment.root = tmp_path / "experiment"
    experiment.width = 2
    experiment.height = 2
    experiment.exe = tmp_path / "tauray.exe"
    experiment.dry_run = False
    experiment.config = {
        "reference_spp": 8,
        "reference_chunk_spp": 2,
        "reference_seeds": [11, 13],
    }
    experiment.common_args = lambda scene, frames: [
        "--accumulation=off",
        "scene.gltf",
    ]
    experiment.prepared_input_fingerprint = lambda scene: "reference-inputs"
    commands: list[list[str]] = []

    def simulate_reference(command: list[str], log: Path) -> None:
        commands.append(command)
        pixels = struct.pack("<16f", *([1.0] * 16))
        for output in experiment.reference_pair({"name": "scene"}, 0):
            output.write_bytes(pixels)

    experiment.execute = simulate_reference
    scene = {"name": "scene"}
    experiment.prepare_reference(scene, 0)

    command = commands[0]
    assert "--samples-per-pixel=2" in command
    assert "--warmup-frames=3" in command
    assert command.index("--accumulation=on") > command.index(
        "--accumulation=off"
    )
    outputs = experiment.reference_pair(scene, 0)
    assert all(runner.finite_raw(path, 2, 2) for path in outputs)

    # A hash-consistent cache marker must not bless NaN reference targets.
    outputs[0].write_bytes(struct.pack("<16f", float("nan"), *([1.0] * 15)))
    directory = experiment.prepared_dir(scene) / "reference-0"
    runner.write_prepared_complete(
        directory / "complete.json",
        kind="reference-0",
        directory=directory,
        command=command,
        input_fingerprint="reference-inputs",
        outputs=outputs,
    )
    experiment.prepare_reference(scene, 0)
    assert len(commands) == 2
    assert all(runner.finite_raw(path, 2, 2) for path in outputs)


def test_adaptive_reference_audit_uses_only_independent_seed_disagreement(
    tmp_path: Path,
) -> None:
    experiment = runner.Experiment.__new__(runner.Experiment)
    experiment.root = tmp_path / "experiment"
    experiment.width = 2
    experiment.height = 2
    experiment.config = {
        "adaptive_reference": {
            "minimum_psnr_asinh": 40.0,
            "maximum_p99_relative_error": 0.05,
            "pixel_stride": 1,
        }
    }
    scene = {"name": "scene"}

    def write_split(split: int, multiplier: float) -> None:
        luminance = [0.5, 1.0, 2.0, 4.0]
        for eye, output in enumerate(experiment.reference_pair(scene, split)):
            output.parent.mkdir(parents=True, exist_ok=True)
            values = []
            for value in luminance:
                channel = value * multiplier * (1.0 + eye * 0.1)
                values.extend((channel, channel, channel, 1.0))
            output.write_bytes(struct.pack("<16f", *values))

    write_split(0, 1.0)
    write_split(1, 1.0001)
    quiet = experiment._reference_disagreement(scene, None, 4096)
    assert quiet["passed"] is True
    assert quiet["reference_spp_per_seed"] == 4096

    write_split(1, 2.0)
    noisy = experiment._reference_disagreement(scene, None, 4096)
    assert noisy["passed"] is False
    assert noisy["estimated_mean_psnr_asinh"] < quiet[
        "estimated_mean_psnr_asinh"
    ]


def test_adaptive_reference_refinement_reuses_lower_spp_samples(
    tmp_path: Path,
) -> None:
    experiment = runner.Experiment.__new__(runner.Experiment)
    experiment.root = tmp_path / "experiment"
    experiment.width = 2
    experiment.height = 2
    experiment.exe = tmp_path / "tauray.exe"
    experiment.dry_run = False
    experiment.master_seed = 31
    experiment.config = {
        "reference_spp": 4,
        "reference_chunk_spp": 2,
        "reference_seeds": [11, 13],
    }
    experiment.common_args = lambda scene, frames: [
        "--accumulation=off",
        "scene.gltf",
    ]
    experiment.prepared_input_fingerprint = lambda scene: "reference-inputs"
    commands: list[list[str]] = []

    def simulate_reference(command: list[str], log: Path) -> None:
        commands.append(command)
        prefix = Path(
            next(
                value.split("=", 1)[1]
                for value in command
                if value.startswith("--headless=")
            )
        )
        if "spp-4-to-8" in str(prefix):
            value = 3.0
        elif "spp-8-to-16" in str(prefix):
            value = 5.0
        else:
            value = 1.0
        for eye in range(2):
            output = Path(f"{prefix}{eye}_0.raw")
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(struct.pack("<16f", *([value] * 16)))

    experiment.execute = simulate_reference
    scene = {"name": "scene"}
    levels = (4, 8, 16)

    experiment._ensure_adaptive_reference_spp(scene, 0, None, 8, levels)
    outputs = experiment.reference_pair(scene, 0)
    assert struct.unpack("<f", outputs[0].read_bytes()[:4])[0] == pytest.approx(2.0)
    assert experiment._cached_reference_spp(scene, 0, None, levels) == 8
    marker = runner.load_json(outputs[0].parent / "complete.json")
    assert [stream["spp"] for stream in marker["metadata"]["reference_streams"]] == [
        4,
        4,
    ]

    experiment._ensure_adaptive_reference_spp(scene, 0, None, 16, levels)
    assert struct.unpack("<f", outputs[0].read_bytes()[:4])[0] == pytest.approx(3.5)
    assert experiment._cached_reference_spp(scene, 0, None, levels) == 16
    assert len(commands) == 3

    experiment._ensure_adaptive_reference_spp(scene, 0, None, 16, levels)
    assert len(commands) == 3


def test_center_aov_single_camera_prefix_matches_manifest_output(tmp_path: Path) -> None:
    experiment = runner.Experiment.__new__(runner.Experiment)
    experiment.root = tmp_path / "experiment"
    experiment.width = 2
    experiment.height = 2
    experiment.exe = tmp_path / "tauray.exe"
    experiment.dry_run = False
    center = experiment.root / "prepared" / "scene" / "center-job"
    experiment.center_job_dir = lambda scene: center
    experiment.common_args = lambda scene, frames, camera_count=2: []
    experiment.prepared_input_fingerprint = lambda scene: "center-inputs"
    commands: list[list[str]] = []

    def simulate_single_camera_headless(command: list[str], log: Path) -> None:
        commands.append(command)
        prefix = Path(next(value.split("=", 1)[1] for value in command if value.startswith("--headless=")))
        # Tauray appends only the frame number when camera_count=1.
        Path(f"{prefix}0.raw").write_bytes(
            b"\0" * (experiment.width * experiment.height * 16)
        )

    experiment.execute = simulate_single_camera_headless
    experiment.prepare_center_aov({"name": "scene"}, "albedo")

    directory = center / "aov" / "albedo"
    expected = directory / "eye_0_0.raw"
    assert f"--headless={directory / 'eye_0_'}" in commands[0]
    assert expected.is_file()
    marker = runner.load_json(directory / "complete.json")
    assert [record["path"] for record in marker["outputs"]] == ["eye_0_0.raw"]


def _experiment_args(
    profile: Path, executable: Path, metrics: Path, output_root: Path
) -> argparse.Namespace:
    return argparse.Namespace(
        profile=str(profile),
        scene_root=None,
        exe=str(executable),
        metrics_exe=str(metrics),
        output_root=str(output_root),
        keep_raw="all",
        dry_run=False,
    )


def test_root_fingerprint_tracks_gltf_tree_and_explicit_resources(
    tmp_path: Path,
) -> None:
    assets = tmp_path / "scene"
    assets.mkdir()
    buffer = assets / "mesh.bin"
    texture = assets / "base.png"
    environment = assets / "light.hdr"
    metadata_environment = assets / "metadata-light.pfm"
    buffer.write_bytes(b"mesh-a")
    texture.write_bytes(b"image-a")
    environment.write_bytes(b"light-a")
    metadata_environment.write_bytes(b"metadata-light-a")
    scene = assets / "scene.gltf"
    scene.write_text(
        json.dumps(
            {
                "asset": {"version": "2.0"},
                "buffers": [{"uri": "mesh.bin", "byteLength": 6}],
                "images": [{"uri": "base.png"}],
                "extras": {
                    "pbrt": {
                        "light_sources": [
                            {
                                "pbrt": "infinite",
                                "source": "metadata-light.pfm",
                            }
                        ]
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    executable = tmp_path / "tauray.exe"
    metrics = tmp_path / "metrics.exe"
    executable.write_bytes(b"tauray")
    metrics.write_bytes(b"metrics")
    profile = tmp_path / "profile.json"
    profile.write_text(
        json.dumps(
            {
                "name": "cache-test",
                "width": 2,
                "height": 2,
                "warmup_frames": 0,
                "measurement_frames": 1,
                "seeds": [1],
                "reference_spp": 1,
                "reference_seeds": [2, 3],
                "scenes": [
                    {
                        "name": "gltf",
                        "path": str(scene),
                        "zero_disparity_distance": 1,
                        "arguments": [f"--envmap={environment}"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    output_root = tmp_path / "output"
    args = _experiment_args(profile, executable, metrics, output_root)
    first = runner.Experiment(args)
    first.initialize_manifest()
    fingerprint = runner.load_json(first.manifest_path())["fingerprint"]
    tree_paths = {
        record["path"]
        for record in fingerprint["scene_inputs"][0]["dependency_tree"]
    }
    explicit_paths = {
        record["path"]
        for record in fingerprint["scene_inputs"][0]["explicit_resources"]
    }
    assert str(buffer.resolve()) in tree_paths
    assert str(texture.resolve()) in tree_paths
    assert str(metadata_environment.resolve()) in tree_paths
    assert str(environment.resolve()) in explicit_paths

    buffer.write_bytes(b"mesh-b")  # same size must still invalidate the run root
    second = runner.Experiment(args)
    with pytest.raises(runner.ExperimentError, match="different renderer or configuration"):
        second.initialize_manifest()


def test_capture_rebuilds_stale_planned_outer_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    (repo / "tools").mkdir(parents=True)
    (repo / "tools" / "run_stereo_v21_experiment.py").write_text(
        "# runner placeholder\n", encoding="utf-8"
    )
    renderer_profile = tmp_path / "renderer.json"
    renderer_profile.write_text(json.dumps({"name": "capture-test"}), encoding="utf-8")
    pipeline_config = tmp_path / "pipeline.json"
    pipeline_config.write_text(
        json.dumps({"renderer_profile": str(renderer_profile)}), encoding="utf-8"
    )
    experiment_root = tmp_path / "outputs" / "capture-test"
    experiment_root.mkdir(parents=True)
    outer = experiment_root / "stereo_oidn_capture_manifest.json"
    write_manifest(
        outer,
        {"schema": CAPTURE_SCHEMA, "planned": True, "generation": 0},
    )
    monkeypatch.setattr(
        capture.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(args[0], 0),
    )
    calls: list[bool] = []

    def rediscover(*args: object, planned: bool = False, **kwargs: object) -> dict:
        calls.append(planned)
        return {
            "schema": CAPTURE_SCHEMA,
            "planned": planned,
            "generation": len(calls),
        }

    monkeypatch.setattr(capture, "discover_capture", rediscover)
    result = capture.run_capture(
        pipeline_config,
        repo=repo,
        output_root=tmp_path / "outputs",
        dry_run=False,
    )
    assert result == outer
    rebuilt = read_manifest(result, CAPTURE_SCHEMA)
    assert rebuilt["planned"] is False
    assert rebuilt["generation"] == 1
    assert calls == [False]
