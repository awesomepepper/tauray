#!/usr/bin/env python3
"""Run the reproducible Tauray Stereo ReSTIR v2.1 consistency experiment."""

from __future__ import annotations

import argparse
import array
import csv
import hashlib
import json
import math
import os
import random
import re
import shutil
import statistics
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence
from urllib.parse import unquote, urlparse


SCHEMA = "tauray.stereo-v21-experiment.manifest.v1"
PREPARED_CACHE_SCHEMA = "tauray.stereo-v21.prepared-cache.v1"
ALGORITHMS = {
    "A": "independent-restir",
    "B": "stereo-restir-v2.1-reuse-off",
    "C": "stereo-restir-v2.1-reuse-on",
}
REGIONS = (
    "all",
    "interior",
    "boundary",
    "z_lt_d",
    "z_eq_d",
    "z_gt_d",
    "diffuse",
    "glossy",
    "fusion_valid",
    "source_selected",
    "reciprocal",
    "fallback",
)


class ExperimentError(RuntimeError):
    pass


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_json(value: object) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ExperimentError(f"cannot read JSON {path}: {error}") from error


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def replace_tokens(value: str, repo: Path, scene_root: Path) -> str:
    return value.replace("{repo}", str(repo)).replace(
        "{scene_root}", str(scene_root)
    )


def safe_remove_tree(path: Path, experiment_root: Path) -> None:
    resolved = path.resolve()
    root = experiment_root.resolve()
    try:
        resolved.relative_to(root)
    except ValueError as error:
        raise ExperimentError(
            f"refusing to remove path outside experiment root: {resolved}"
        ) from error
    if resolved == root:
        raise ExperimentError("refusing to remove the experiment root")
    if path.exists():
        shutil.rmtree(path)


def expected_raw(path: Path, width: int, height: int) -> bool:
    return path.is_file() and path.stat().st_size == width * height * 16


def finite_raw(path: Path, width: int, height: int) -> bool:
    """Validate every FP32 component of a Tauray RGBA RAW image."""

    if not expected_raw(path, width, height):
        return False
    try:
        with path.open("rb") as source:
            while block := source.read(1024 * 1024):
                values = array.array("f")
                values.frombytes(block)
                if sys.byteorder != "little":
                    values.byteswap()
                if any(not math.isfinite(value) for value in values):
                    return False
    except (OSError, ValueError):
        return False
    return True


def expected_status(path: Path, width: int, height: int) -> bool:
    return path.is_file() and path.stat().st_size == width * height * 4


def output_file_records(paths: Sequence[Path], directory: Path) -> list[dict[str, Any]]:
    """Return deterministic, relocation-safe records for prepared outputs."""

    root = directory.resolve()
    records: list[dict[str, Any]] = []
    for path in paths:
        resolved = path.resolve()
        try:
            relative = resolved.relative_to(root).as_posix()
        except ValueError as error:
            raise ExperimentError(
                f"prepared output escapes its cache directory: {resolved}"
            ) from error
        records.append(
            {
                "path": relative,
                "size": resolved.stat().st_size,
                "sha256": sha256_file(resolved),
            }
        )
    return sorted(records, key=lambda item: str(item["path"]))


def prepared_cache_valid(
    complete: Path,
    *,
    directory: Path,
    command: Sequence[str],
    input_fingerprint: str,
    outputs: Sequence[Path],
) -> bool:
    """Validate a prepared cache without trusting its completion marker."""

    if not complete.is_file():
        return False
    try:
        marker = load_json(complete)
        if (
            marker.get("schema") != PREPARED_CACHE_SCHEMA
            or marker.get("command_sha256") != sha256_json(list(command))
            or marker.get("input_fingerprint") != input_fingerprint
        ):
            return False
        expected = {
            path.resolve().relative_to(directory.resolve()).as_posix(): path.resolve()
            for path in outputs
        }
        records = marker.get("outputs")
        if not isinstance(records, list) or len(records) != len(expected):
            return False
        indexed = {
            str(record.get("path")): record
            for record in records
            if isinstance(record, Mapping)
        }
        if set(indexed) != set(expected):
            return False
        for relative, path in expected.items():
            record = indexed[relative]
            if (
                not path.is_file()
                or path.stat().st_size != int(record["size"])
                or sha256_file(path) != str(record["sha256"])
            ):
                return False
        return True
    except (ExperimentError, KeyError, OSError, TypeError, ValueError):
        return False


def write_prepared_complete(
    complete: Path,
    *,
    kind: str,
    directory: Path,
    command: Sequence[str],
    input_fingerprint: str,
    outputs: Sequence[Path],
    metadata: Mapping[str, Any] | None = None,
) -> None:
    value = {
        "schema": PREPARED_CACHE_SCHEMA,
        "kind": kind,
        "completed_utc": utc_now(),
        "command_sha256": sha256_json(list(command)),
        "input_fingerprint": input_fingerprint,
        "outputs": output_file_records(outputs, directory),
    }
    if metadata:
        value["metadata"] = dict(metadata)
    write_json(complete, value)


def sequence_files(
    directory: Path, prefix: str, frames: Iterable[int]
) -> list[Path]:
    return [
        directory / f"{prefix}{eye}_{frame}.raw"
        for eye in range(2)
        for frame in frames
    ]


class Experiment:
    def __init__(self, args: argparse.Namespace):
        self.repo = Path(__file__).resolve().parents[1]
        profile_path = Path(args.profile)
        if not profile_path.is_file():
            direct = self.repo / "data" / "experiments" / f"{args.profile}.json"
            legacy = (
                self.repo / "data" / "experiments"
                / f"stereo_v21_{args.profile}.json"
            )
            profile_path = direct if direct.is_file() else legacy
        self.profile_path = profile_path.resolve()
        self.config: dict[str, Any] = load_json(self.profile_path)
        self.name = str(self.config["name"])
        self.scene_root = Path(
            args.scene_root
            or self.config.get("scene_root")
            or self.repo.parent / "scene"
        ).resolve()
        self.exe = Path(args.exe or self.config.get("executable", "")).resolve()
        self.metrics_exe = Path(
            args.metrics_exe or self.config.get("metrics_executable", "")
        ).resolve()
        output_root = Path(args.output_root or self.repo / "result" / "stereo-v21")
        self.root = (output_root / self.name).resolve()
        self.keep_raw = args.keep_raw
        self.dry_run = bool(args.dry_run)
        self.width = int(self.config["width"])
        self.height = int(self.config["height"])
        self.warmup = int(self.config["warmup_frames"])
        self.measurement = int(self.config["measurement_frames"])
        self.total_frames = self.warmup + self.measurement
        self.master_seed = int(self.config.get("master_seed", 20260724))
        raw_device_indices = self.config.get("devices", [0])
        if (
            not isinstance(raw_device_indices, list)
            or not raw_device_indices
            or any(
                not isinstance(value, int) or isinstance(value, bool) or value < 0
                for value in raw_device_indices
            )
            or len(set(raw_device_indices)) != len(raw_device_indices)
        ):
            raise ExperimentError(
                "devices must be a non-empty list of unique non-negative "
                "Vulkan physical-device indices"
            )
        self.device_indices = tuple(raw_device_indices)
        self._manifest_lock = threading.Lock()
        self._scene_input_cache: dict[str, dict[str, Any]] = {}
        self._validate_config()

    def _validate_config(self) -> None:
        if self.width < 2 or self.height < 2:
            raise ExperimentError("width and height must be at least two")
        if self.warmup < 0 or self.measurement < 1:
            raise ExperimentError("invalid warmup/measurement frame count")
        reference_spp = int(self.config["reference_spp"])
        reference_chunk_spp = int(
            self.config.get("reference_chunk_spp", reference_spp)
        )
        if (
            reference_spp < 1
            or reference_chunk_spp < 1
            or reference_chunk_spp > reference_spp
            or reference_spp % reference_chunk_spp != 0
        ):
            raise ExperimentError(
                "reference_chunk_spp must be a positive divisor of reference_spp"
            )
        adaptive = self.config.get("adaptive_reference", {})
        if bool(adaptive.get("enabled", False)):
            levels = tuple(int(value) for value in adaptive.get("levels", ()))
            if (
                not levels
                or levels[0] != reference_spp
                or tuple(sorted(set(levels))) != levels
                or any(value % reference_chunk_spp for value in levels)
            ):
                raise ExperimentError(
                    "adaptive reference levels must be unique, increasing, start "
                    "at reference_spp, and be divisible by reference_chunk_spp"
                )
            minimum_psnr = float(adaptive.get("minimum_psnr_asinh", 50.0))
            maximum_p99 = float(
                adaptive.get("maximum_p99_relative_error", 0.02)
            )
            pixel_stride = int(adaptive.get("pixel_stride", 16))
            if minimum_psnr <= 0.0 or maximum_p99 <= 0.0 or pixel_stride < 1:
                raise ExperimentError("invalid adaptive reference thresholds")
        if not self.exe.is_file():
            raise ExperimentError(f"Tauray executable not found: {self.exe}")
        if not self.metrics_exe.is_file():
            raise ExperimentError(
                f"metrics executable not found: {self.metrics_exe}"
            )
        names: set[str] = set()
        reserved_options = {
            "--renderer", "--preset", "--rng-seed", "--samples-per-pixel",
            "--headless", "--display", "--width", "--height", "--frames",
            "--devices",
            "--camera-grid", "--camera-grid-roll",
            "--camera-recentering-distance", "--accumulation", "--denoiser",
            "--stereo-camera-replay", "--stereo-camera-replay-frame",
            "--stereo-camera-replay-center",
            "--animation", "--replay",
            "--taa.sequence-length", "--tonemap", "--exposure", "--filetype",
            "--timing", "--timing-output",
            "--stereo-restir-v21.stereo-reuse",
            "--stereo-restir-v21.stats-output",
            "--stereo-restir-v21.status-output",
            "--stereo-oidn.capture-directory",
            "--stereo-oidn.capture-frames",
            "--stereo-oidn.capture-center",
        }
        common_values = list(self.config.get("common_args", []))
        for scene in self.config["scenes"]:
            name = str(scene["name"])
            if name in names:
                raise ExperimentError(f"duplicate scene name: {name}")
            names.add(name)
            path = self.scene_path(scene)
            if not path.is_file():
                raise ExperimentError(f"scene not found: {path}")
            replay = self.scene_replay_path(scene)
            if replay is not None:
                if not replay.is_file():
                    raise ExperimentError(f"stereo camera replay not found: {replay}")
                replay_json = load_json(replay)
                if replay_json.get("schema") != "tauray.stereo-camera-replay.v1":
                    raise ExperimentError(
                        f"unsupported stereo camera replay schema: {replay}"
                    )
                frames = replay_json.get("frames")
                if not isinstance(frames, list) or len(frames) < self.total_frames:
                    raise ExperimentError(
                        f"stereo camera replay must contain at least "
                        f"{self.total_frames} frames: {replay}"
                    )
                animation_name = scene.get("animation")
                if animation_name is not None:
                    if not isinstance(animation_name, str) or not animation_name:
                        raise ExperimentError(
                            f"scene {name} animation must be a non-empty name"
                        )
                    if any(
                        not isinstance(frame, Mapping)
                        or not isinstance(frame.get("scene_time_seconds"), (int, float))
                        for frame in frames[: self.total_frames]
                    ):
                        raise ExperimentError(
                            f"animated scene {name} requires scene_time_seconds "
                            "on every used replay frame"
                        )
                if bool(self.config.get("request_exact_center", False)) and any(
                    not isinstance(frame, Mapping) or "center" not in frame
                    for frame in frames[: self.total_frames]
                ):
                    raise ExperimentError(
                        f"exact-center capture requires center matrices on every "
                        f"used replay frame: {replay}"
                    )
            elif "zero_disparity_distance" not in scene:
                raise ExperimentError(
                    f"scene {name} requires zero_disparity_distance when no "
                    "stereo_camera_replay is supplied"
                )
            for value in (*common_values, *scene.get("arguments", [])):
                option = str(value).split("=", 1)[0].strip().lower()
                if option in reserved_options:
                    raise ExperimentError(
                        f"{option} is controlled by the experiment runner and "
                        "cannot appear in common_args/scene arguments"
                    )

    def scene_path(self, scene: Mapping[str, Any]) -> Path:
        return Path(
            replace_tokens(str(scene["path"]), self.repo, self.scene_root)
        ).resolve()

    def scene_args(self, scene: Mapping[str, Any]) -> list[str]:
        return [
            replace_tokens(str(value), self.repo, self.scene_root)
            for value in scene.get("arguments", [])
        ]

    def scene_replay_path(self, scene: Mapping[str, Any]) -> Path | None:
        value = scene.get("stereo_camera_replay")
        if value is None:
            return None
        return Path(
            replace_tokens(str(value), self.repo, self.scene_root)
        ).resolve()

    @staticmethod
    def _json_uris(value: object) -> Iterable[str]:
        if isinstance(value, Mapping):
            for key, item in value.items():
                # Converted PBRT glTFs keep infinite-light images in
                # extras.pbrt.light_sources[].source rather than a glTF URI.
                # Hash any resolvable source path as part of the scene tree.
                if key in ("uri", "source") and isinstance(item, str):
                    yield item
                yield from Experiment._json_uris(item)
        elif isinstance(value, list):
            for item in value:
                yield from Experiment._json_uris(item)

    def _resolve_resource(
        self, value: str, *, bases: Sequence[Path]
    ) -> Path | None:
        candidate_text = unquote(value.strip().strip('"').strip("'"))
        if not candidate_text:
            return None
        direct = Path(candidate_text)
        parsed = urlparse(candidate_text)
        if direct.drive:
            candidate = direct
        elif parsed.scheme in ("", "file"):
            candidate = Path(parsed.path if parsed.scheme == "file" else candidate_text)
        else:
            return None
        candidates = [candidate] if candidate.is_absolute() else [
            base / candidate for base in bases
        ]
        for path in candidates:
            try:
                resolved = path.resolve()
            except OSError:
                continue
            if resolved.is_file():
                return resolved
        return None

    def _scene_dependencies(self, entry: Path) -> list[Path]:
        """Discover the local resource tree used by common Tauray scene formats.

        This follows glTF URIs and file-like references in text scene assets
        instead of hashing an entire, potentially multi-gigabyte scene root.
        The traversal is deterministic and includes nested PBRT/OBJ/MTL/XML
        references while avoiding remote/data URIs.
        """

        text_suffixes = {".pbrt", ".obj", ".mtl", ".xml"}
        pending = [entry.resolve()]
        discovered: set[Path] = set()
        while pending:
            current = pending.pop()
            if current in discovered:
                continue
            discovered.add(current)
            suffix = current.suffix.lower()
            references: list[str] = []
            if suffix == ".gltf":
                try:
                    references.extend(self._json_uris(load_json(current)))
                except ExperimentError:
                    raise
            elif suffix in text_suffixes:
                try:
                    text = current.read_text(encoding="utf-8", errors="replace")
                except OSError as error:
                    raise ExperimentError(
                        f"cannot inspect scene dependency file {current}: {error}"
                    ) from error
                references.extend(re.findall(r'"([^"\r\n]+)"', text))
                # OBJ/MTL resource references are commonly unquoted.
                references.extend(
                    re.findall(
                        r"(?<!\S)([^\s\"']+\.(?:pbrt|gltf|glb|bin|png|jpg|jpeg|"
                        r"exr|hdr|ktx2?|dds|bmp|tga|tiff?|webp|ply|obj|mtl|xml|"
                        r"dae|fbx|abc|vdb|vol|ies))(?!\S)",
                        text,
                        flags=re.IGNORECASE,
                    )
                )
            for reference in references:
                dependency = self._resolve_resource(
                    reference, bases=(current.parent, self.repo, self.scene_root)
                )
                if dependency is not None and dependency not in discovered:
                    pending.append(dependency)
        return sorted(discovered, key=lambda path: path.as_posix().lower())

    def _explicit_resource_paths(
        self, scene: Mapping[str, Any], entry: Path
    ) -> list[Path]:
        values = [
            replace_tokens(str(value), self.repo, self.scene_root)
            for value in (
                *self.config.get("common_args", []),
                *scene.get("arguments", []),
            )
        ]
        resources: set[Path] = set()
        for argument in values:
            if "=" not in argument:
                continue
            _, value = argument.split("=", 1)
            resource = self._resolve_resource(
                value, bases=(self.repo, entry.parent, self.scene_root)
            )
            if resource is not None:
                resources.add(resource)
        return sorted(resources, key=lambda path: path.as_posix().lower())

    @staticmethod
    def _input_file_record(path: Path) -> dict[str, Any]:
        resolved = path.resolve()
        return {
            "path": str(resolved),
            "size": resolved.stat().st_size,
            "sha256": sha256_file(resolved),
        }

    def scene_input_record(self, scene: Mapping[str, Any]) -> dict[str, Any]:
        name = str(scene["name"])
        cached = self._scene_input_cache.get(name)
        if cached is not None:
            return cached
        entry = self.scene_path(scene)
        dependency_tree = self._scene_dependencies(entry)
        explicit_resources = self._explicit_resource_paths(scene, entry)
        replay = self.scene_replay_path(scene)
        if replay is not None:
            explicit_resources = sorted(
                {*explicit_resources, replay},
                key=lambda path: path.as_posix().lower(),
            )
        record = {
            "name": name,
            "entry": self._input_file_record(entry),
            "dependency_tree": [
                self._input_file_record(path)
                for path in dependency_tree
                if path != entry
            ],
            "explicit_resources": [
                self._input_file_record(path)
                for path in explicit_resources
                if path not in dependency_tree
            ],
        }
        self._scene_input_cache[name] = record
        return record

    def prepared_input_fingerprint(self, scene: Mapping[str, Any]) -> str:
        return sha256_json(
            {
                "profile_sha256": sha256_file(self.profile_path),
                "tauray_sha256": sha256_file(self.exe),
                "scene_input": self.scene_input_record(scene),
            }
        )

    def common_args(
        self,
        scene: Mapping[str, Any],
        frames: int,
        camera_count: int = 2,
        replay_frame: int | None = None,
        replay_center: bool = False,
        filetype: str = "raw",
        devices: Sequence[int] | None = None,
    ) -> list[str]:
        ipd = float(self.config.get("ipd", 0.064))
        selected_devices = self.device_indices if devices is None else tuple(devices)
        if not selected_devices:
            raise ExperimentError("a render command must select at least one GPU")
        result = [
            "--display=headless",
            "--devices=" + ",".join(str(index) for index in selected_devices),
            f"--width={self.width}",
            f"--height={self.height}",
            f"--frames={frames}",
            "--force-double-sided=on",
            "--tonemap=linear",
            "--exposure=1",
            f"--filetype={filetype}",
            "--accumulation=off",
            "--denoiser=none",
            "--taa.sequence-length=1",
        ]
        if scene.get("animation") is not None:
            result.extend(
                (f"--animation={scene['animation']}", "--replay=on")
            )
        replay = self.scene_replay_path(scene)
        if replay is not None:
            result.append(f"--stereo-camera-replay={replay}")
            if replay_frame is not None:
                result.append(f"--stereo-camera-replay-frame={replay_frame}")
            if replay_center:
                result.append("--stereo-camera-replay-center=on")
            # Retained as descriptive renderer metadata only; actual geometry
            # is always taken from the replay matrices.
            if "zero_disparity_distance" in scene:
                result.append(
                    "--camera-recentering-distance="
                    f"{float(scene['zero_disparity_distance'])}"
                )
        else:
            distance = float(scene["zero_disparity_distance"])
            result.extend(
                (
                    f"--camera-grid={camera_count},1,"
                    f"{ipd if camera_count == 2 else 0},0",
                    "--camera-grid-roll=0",
                    f"--camera-recentering-distance={distance}",
                )
            )
        result.extend(str(value) for value in self.config.get("common_args", []))
        result.extend(self.scene_args(scene))
        result.append(str(self.scene_path(scene)))
        return result

    def manifest_path(self) -> Path:
        return self.root / "manifest.json"

    def initialize_manifest(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        current = load_json(self.manifest_path()) if self.manifest_path().is_file() else {}
        fingerprint = {
            "profile": self.name,
            "profile_path": str(self.profile_path),
            "profile_sha256": sha256_file(self.profile_path),
            "tauray": str(self.exe),
            "tauray_sha256": sha256_file(self.exe),
            "metrics": str(self.metrics_exe),
            "metrics_sha256": sha256_file(self.metrics_exe),
            "scene_inputs": [
                self.scene_input_record(scene) for scene in self.config["scenes"]
            ],
        }
        if current and current.get("fingerprint") != fingerprint:
            previous = current.get("fingerprint", {})
            render_keys = (
                "profile",
                "profile_path",
                "profile_sha256",
                "tauray",
                "tauray_sha256",
                "scene_inputs",
            )
            if any(previous.get(key) != fingerprint[key] for key in render_keys):
                raise ExperimentError(
                    "existing experiment uses a different renderer or "
                    "configuration; select another --output-root or remove "
                    "that profile directory"
                )
            completed_metrics = [
                self.metrics_path(scene, int(seed))
                for scene in self.config["scenes"]
                for seed in self.config["seeds"]
                if self.metrics_path(scene, int(seed)).is_file()
            ]
            if completed_metrics:
                raise ExperimentError(
                    "analysis executable changed after metrics were produced; "
                    "select another --output-root or remove the completed "
                    "per-seed metric JSON files"
                )
            current.setdefault("analysis_binary_history", []).append(
                {
                    "replaced_utc": utc_now(),
                    "metrics": previous.get("metrics"),
                    "metrics_sha256": previous.get("metrics_sha256"),
                }
            )
            current["fingerprint"] = fingerprint
        if not current:
            current = {
                "schema": SCHEMA,
                "created_utc": utc_now(),
                "fingerprint": fingerprint,
                "profile": self.config,
                "commands": [],
            }
        # A cache-only invocation must not perturb the renderer manifest hash;
        # commands and configuration changes already carry their own times.
        current.setdefault("last_opened_utc", utc_now())
        write_json(self.manifest_path(), current)

    def record_command(
        self,
        command: Sequence[str],
        log: Path,
        started: str,
        returncode: int,
    ) -> None:
        with self._manifest_lock:
            manifest = load_json(self.manifest_path())
            manifest["commands"].append(
                {
                    "started_utc": started,
                    "finished_utc": utc_now(),
                    "command": list(command),
                    "log": str(log),
                    "returncode": returncode,
                }
            )
            write_json(self.manifest_path(), manifest)

    def execute(self, command: Sequence[str], log: Path) -> None:
        log.parent.mkdir(parents=True, exist_ok=True)
        printable = subprocess.list2cmdline(list(command))
        print(printable, flush=True)
        if self.dry_run:
            log.write_text(printable + "\n", encoding="utf-8")
            return
        started = utc_now()
        completed = subprocess.run(
            list(command),
            cwd=self.repo,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            errors="replace",
            check=False,
        )
        log.write_text(
            printable + "\n\n" + completed.stdout,
            encoding="utf-8",
            errors="replace",
        )
        self.record_command(command, log, started, completed.returncode)
        if completed.returncode != 0:
            raise ExperimentError(
                f"command failed with exit code {completed.returncode}; see {log}"
            )

    def prepared_dir(self, scene: Mapping[str, Any]) -> Path:
        return self.root / "prepared" / str(scene["name"])

    def reference_pair(
        self,
        scene: Mapping[str, Any],
        split: int,
        frame: int | None = None,
    ) -> list[Path]:
        directory = self.prepared_dir(scene) / f"reference-{split}"
        if frame is not None:
            directory /= f"frame_{frame:06d}"
        return [directory / f"eye_{eye}_0.raw" for eye in range(2)]

    def prepare_reference(
        self,
        scene: Mapping[str, Any],
        split: int,
        frame: int | None = None,
        *,
        reference_spp: int | None = None,
    ) -> None:
        if self.scene_replay_path(scene) is not None and frame is None:
            for replay_frame in range(self.warmup, self.total_frames):
                self.prepare_reference(
                    scene,
                    split,
                    replay_frame,
                    reference_spp=reference_spp,
                )
            return
        spp = int(reference_spp or self.config["reference_spp"])
        directory, outputs, command = self._reference_job(
            scene, split, frame, spp
        )
        complete = directory / "complete.json"
        input_fingerprint = self.prepared_input_fingerprint(scene)
        if prepared_cache_valid(
            complete,
            directory=directory,
            command=command,
            input_fingerprint=input_fingerprint,
            outputs=outputs,
        ) and all(finite_raw(path, self.width, self.height) for path in outputs):
            return
        safe_remove_tree(directory, self.root)
        directory.mkdir(parents=True)
        self.execute(command, directory / "render.log")
        if self.dry_run:
            return
        if not all(expected_raw(path, self.width, self.height) for path in outputs):
            raise ExperimentError(f"reference output is incomplete: {directory}")
        if not all(finite_raw(path, self.width, self.height) for path in outputs):
            raise ExperimentError(
                f"reference output contains non-finite values: {directory}"
            )
        write_prepared_complete(
            complete,
            kind=f"reference-{split}" +
                (f"-frame-{frame}" if frame is not None else ""),
            directory=directory,
            command=command,
            input_fingerprint=input_fingerprint,
            outputs=outputs,
            metadata={
                "reference_spp": spp,
                "reference_seed_index": split,
                "construction": "direct",
                "reference_streams": [
                    {
                        "seed": int(
                            self.config.get(
                                "reference_seeds", [900001, 900002]
                            )[split]
                        ),
                        "spp": spp,
                    }
                ],
            },
        )

    def _reference_job(
        self,
        scene: Mapping[str, Any],
        split: int,
        frame: int | None,
        reference_spp: int,
    ) -> tuple[Path, list[Path], list[str]]:
        directory = self.prepared_dir(scene) / f"reference-{split}"
        if frame is not None:
            directory /= f"frame_{frame:06d}"
        outputs = self.reference_pair(scene, split, frame)
        prefix = directory / "eye_"
        seeds = self.config.get("reference_seeds", [900001, 900002])
        if split < 0 or split >= len(seeds):
            raise ExperimentError(f"missing reference seed index {split}")
        command = self._reference_command(
            scene,
            frame,
            reference_spp,
            int(seeds[split]),
            prefix,
        )
        return directory, outputs, command

    def _reference_command(
        self,
        scene: Mapping[str, Any],
        frame: int | None,
        reference_spp: int,
        seed: int,
        prefix: Path,
    ) -> list[str]:
        chunk_spp = int(self.config.get("reference_chunk_spp", reference_spp))
        if reference_spp < 1 or reference_spp % chunk_spp:
            raise ExperimentError(
                f"reference SPP {reference_spp} is not divisible by {chunk_spp}"
            )
        chunk_count = reference_spp // chunk_spp
        common = (
            self.common_args(scene, 1)
            if frame is None
            else self.common_args(scene, 1, replay_frame=frame)
        )
        command = [
            str(self.exe),
            "--preset=reference",
            f"--samples-per-pixel={chunk_spp}",
            "--film=point",
            f"--rng-seed={seed}",
            f"--headless={prefix}",
        ] + common
        if chunk_count > 1:
            # Accumulate all but the final chunk without presenting or saving
            # them. Tauray's static headless path preserves this explicitly
            # requested warmup accumulation and emits only the final total.
            command[-1:-1] = [
                f"--warmup-frames={chunk_count - 1}",
                "--accumulation=on",
            ]
        return command

    def _cached_reference_spp(
        self,
        scene: Mapping[str, Any],
        split: int,
        frame: int | None,
        levels: Sequence[int],
    ) -> int | None:
        directory = self.prepared_dir(scene) / f"reference-{split}"
        if frame is not None:
            directory /= f"frame_{frame:06d}"
        complete = directory / "complete.json"
        outputs = self.reference_pair(scene, split, frame)
        input_fingerprint = self.prepared_input_fingerprint(scene)
        if not complete.is_file():
            return None
        try:
            marker = load_json(complete)
            spp = int(marker.get("metadata", {}).get("reference_spp", 0))
            if (
                marker.get("schema") != PREPARED_CACHE_SCHEMA
                or marker.get("input_fingerprint") != input_fingerprint
                or spp not in levels
            ):
                return None
            expected = {
                path.resolve().relative_to(directory.resolve()).as_posix(): path
                for path in outputs
            }
            records = marker.get("outputs")
            if not isinstance(records, list):
                return None
            indexed = {
                str(record.get("path")): record
                for record in records
                if isinstance(record, Mapping)
            }
            if set(indexed) != set(expected):
                return None
            for relative, path in expected.items():
                record = indexed[relative]
                if (
                    not path.is_file()
                    or path.stat().st_size != int(record["size"])
                    or sha256_file(path) != str(record["sha256"])
                    or not finite_raw(path, self.width, self.height)
                ):
                    return None
            return spp
        except (ExperimentError, KeyError, OSError, TypeError, ValueError):
            return None

    def _supplemental_reference_seed(
        self,
        scene: Mapping[str, Any],
        split: int,
        frame: int | None,
        current_spp: int,
        target_spp: int,
    ) -> int:
        base_seed = int(
            self.config.get("reference_seeds", [900001, 900002])[split]
        )
        identity = (
            f"{self.master_seed}:{scene['name']}:{split}:{frame}:"
            f"{base_seed}:{current_spp}:{target_spp}"
        ).encode("utf-8")
        seed = int.from_bytes(hashlib.sha256(identity).digest()[:4], "little")
        return seed or 1

    def _prepare_reference_supplement(
        self,
        scene: Mapping[str, Any],
        split: int,
        frame: int | None,
        current_spp: int,
        target_spp: int,
    ) -> tuple[list[Path], int]:
        delta_spp = target_spp - current_spp
        if delta_spp <= 0:
            raise ExperimentError("reference supplement must add positive SPP")
        main_directory = self.prepared_dir(scene) / f"reference-{split}"
        if frame is not None:
            main_directory /= f"frame_{frame:06d}"
        directory = (
            main_directory / "supplements"
            / f"spp-{current_spp}-to-{target_spp}"
        )
        outputs = [directory / f"eye_{eye}_0.raw" for eye in range(2)]
        seed = self._supplemental_reference_seed(
            scene, split, frame, current_spp, target_spp
        )
        command = self._reference_command(
            scene, frame, delta_spp, seed, directory / "eye_"
        )
        complete = directory / "complete.json"
        input_fingerprint = self.prepared_input_fingerprint(scene)
        if prepared_cache_valid(
            complete,
            directory=directory,
            command=command,
            input_fingerprint=input_fingerprint,
            outputs=outputs,
        ) and all(finite_raw(path, self.width, self.height) for path in outputs):
            return outputs, seed
        safe_remove_tree(directory, self.root)
        directory.mkdir(parents=True)
        self.execute(command, directory / "render.log")
        if not all(expected_raw(path, self.width, self.height) for path in outputs):
            raise ExperimentError(
                f"reference supplement is incomplete: {directory}"
            )
        if not all(finite_raw(path, self.width, self.height) for path in outputs):
            raise ExperimentError(
                f"reference supplement contains non-finite values: {directory}"
            )
        write_prepared_complete(
            complete,
            kind="reference-supplement",
            directory=directory,
            command=command,
            input_fingerprint=input_fingerprint,
            outputs=outputs,
            metadata={
                "seed": seed,
                "spp": delta_spp,
                "from_spp": current_spp,
                "to_spp": target_spp,
            },
        )
        return outputs, seed

    @staticmethod
    def _merge_reference_file(
        current: Path,
        supplement: Path,
        output: Path,
        current_spp: int,
        supplement_spp: int,
    ) -> None:
        if current.stat().st_size != supplement.stat().st_size:
            raise ExperimentError(
                f"reference merge size mismatch: {current}, {supplement}"
            )
        total_spp = current_spp + supplement_spp
        temporary = output.with_name(output.name + ".merge.tmp")
        with (
            current.open("rb") as old_source,
            supplement.open("rb") as new_source,
            temporary.open("wb") as destination,
        ):
            while True:
                old_bytes = old_source.read(1024 * 1024)
                new_bytes = new_source.read(1024 * 1024)
                if not old_bytes and not new_bytes:
                    break
                if len(old_bytes) != len(new_bytes) or len(old_bytes) % 4:
                    raise ExperimentError(
                        f"reference merge block mismatch: {current}, {supplement}"
                    )
                old_values = array.array("f")
                new_values = array.array("f")
                old_values.frombytes(old_bytes)
                new_values.frombytes(new_bytes)
                if sys.byteorder != "little":
                    old_values.byteswap()
                    new_values.byteswap()
                for index in range(len(old_values)):
                    old_values[index] = (
                        old_values[index] * current_spp
                        + new_values[index] * supplement_spp
                    ) / total_spp
                if sys.byteorder != "little":
                    old_values.byteswap()
                destination.write(old_values.tobytes())
        os.replace(temporary, output)

    def _ensure_adaptive_reference_spp(
        self,
        scene: Mapping[str, Any],
        split: int,
        frame: int | None,
        target_spp: int,
        levels: Sequence[int],
    ) -> None:
        current_spp = self._cached_reference_spp(
            scene, split, frame, levels
        )
        if current_spp is None:
            self.prepare_reference(
                scene, split, frame, reference_spp=int(levels[0])
            )
            current_spp = int(levels[0])
        if current_spp > target_spp:
            return
        while current_spp < target_spp:
            level_index = levels.index(current_spp)
            next_spp = int(levels[level_index + 1])
            if next_spp > target_spp:
                raise ExperimentError(
                    f"target reference SPP is not an adaptive level: {target_spp}"
                )
            main_directory = self.prepared_dir(scene) / f"reference-{split}"
            if frame is not None:
                main_directory /= f"frame_{frame:06d}"
            main_outputs = self.reference_pair(scene, split, frame)
            old_marker = load_json(main_directory / "complete.json")
            old_streams = list(
                old_marker.get("metadata", {}).get("reference_streams", [])
            )
            supplement_outputs, supplement_seed = (
                self._prepare_reference_supplement(
                    scene, split, frame, current_spp, next_spp
                )
            )
            supplement_spp = next_spp - current_spp
            temporary_outputs = [
                path.with_name(path.name + ".next") for path in main_outputs
            ]
            for current, supplement, temporary in zip(
                main_outputs, supplement_outputs, temporary_outputs
            ):
                self._merge_reference_file(
                    current,
                    supplement,
                    temporary,
                    current_spp,
                    supplement_spp,
                )
            for temporary, output in zip(temporary_outputs, main_outputs):
                os.replace(temporary, output)
            composition = [
                "weighted-independent-reference-merge",
                str(scene["name"]),
                str(split),
                str(frame),
                str(current_spp),
                str(next_spp),
                str(supplement_seed),
            ]
            write_prepared_complete(
                main_directory / "complete.json",
                kind=f"reference-{split}" +
                    (f"-frame-{frame}" if frame is not None else ""),
                directory=main_directory,
                command=composition,
                input_fingerprint=self.prepared_input_fingerprint(scene),
                outputs=main_outputs,
                metadata={
                    "reference_spp": next_spp,
                    "reference_seed_index": split,
                    "construction": "weighted_independent_chunks",
                    "reference_streams": [
                        *old_streams,
                        {"seed": supplement_seed, "spp": supplement_spp},
                    ],
                },
            )
            supplement_root = main_directory / "supplements"
            safe_remove_tree(supplement_root, self.root)
            current_spp = next_spp

    @staticmethod
    def _load_raw_floats(path: Path) -> array.array:
        values = array.array("f")
        try:
            with path.open("rb") as source:
                values.frombytes(source.read())
        except (OSError, ValueError) as error:
            raise ExperimentError(f"cannot read reference RAW {path}: {error}") from error
        if sys.byteorder != "little":
            values.byteswap()
        return values

    @staticmethod
    def _percentile(sorted_values: Sequence[float], fraction: float) -> float:
        if not sorted_values:
            raise ExperimentError("cannot compute a percentile of no values")
        position = min(max(fraction, 0.0), 1.0) * (len(sorted_values) - 1)
        lower = int(math.floor(position))
        upper = int(math.ceil(position))
        if lower == upper:
            return float(sorted_values[lower])
        weight = position - lower
        return (
            float(sorted_values[lower]) * (1.0 - weight)
            + float(sorted_values[upper]) * weight
        )

    def _reference_disagreement(
        self,
        scene: Mapping[str, Any],
        frame: int | None,
        reference_spp: int,
    ) -> dict[str, Any]:
        adaptive = self.config["adaptive_reference"]
        stride = int(adaptive.get("pixel_stride", 16))
        mean_luminance: list[float] = []
        seed_luminance: list[tuple[float, float]] = []
        expected_values = self.width * self.height * 4
        for eye in range(2):
            first = self._load_raw_floats(
                self.reference_pair(scene, 0, frame)[eye]
            )
            second = self._load_raw_floats(
                self.reference_pair(scene, 1, frame)[eye]
            )
            if len(first) != expected_values or len(second) != expected_values:
                raise ExperimentError(
                    f"reference RAW size changed during audit: {scene['name']}"
                )
            for pixel in range(0, self.width * self.height, stride):
                offset = pixel * 4
                y0 = (
                    0.2126 * float(first[offset])
                    + 0.7152 * float(first[offset + 1])
                    + 0.0722 * float(first[offset + 2])
                )
                y1 = (
                    0.2126 * float(second[offset])
                    + 0.7152 * float(second[offset + 1])
                    + 0.0722 * float(second[offset + 2])
                )
                if not math.isfinite(y0) or not math.isfinite(y1):
                    raise ExperimentError(
                        f"non-finite reference luminance: {scene['name']}"
                    )
                seed_luminance.append((y0, y1))
                mean_luminance.append(0.5 * (y0 + y1))
        positive = sorted(value for value in mean_luminance if value > 0.0)
        scale = (
            max(self._percentile(positive, 0.5), 1.0e-6)
            if positive else 1.0e-6
        )
        transformed_mean: list[float] = []
        absolute_half_error: list[float] = []
        squared_error = 0.0
        for y0, y1 in seed_luminance:
            t0 = math.asinh(y0 / scale)
            t1 = math.asinh(y1 / scale)
            transformed_mean.append(0.5 * (t0 + t1))
            error = 0.5 * (t0 - t1)
            absolute_half_error.append(abs(error))
            squared_error += error * error
        transformed_mean.sort()
        absolute_half_error.sort()
        robust_range = max(
            self._percentile(transformed_mean, 0.999)
            - self._percentile(transformed_mean, 0.001),
            1.0e-6,
        )
        rmse = math.sqrt(squared_error / len(seed_luminance))
        psnr = (
            20.0 * math.log10(robust_range / rmse)
            if rmse > 0.0 else 300.0
        )
        p99 = self._percentile(absolute_half_error, 0.99)
        relative_p99 = p99 / robust_range
        minimum_psnr = float(adaptive.get("minimum_psnr_asinh", 50.0))
        maximum_p99 = float(
            adaptive.get("maximum_p99_relative_error", 0.02)
        )
        return {
            "reference_spp_per_seed": reference_spp,
            "sampled_pixel_count": len(seed_luminance),
            "asinh_scale": scale,
            "asinh_robust_range_p001_p999": robust_range,
            "estimated_mean_rmse_asinh": rmse,
            "estimated_mean_psnr_asinh": psnr,
            "p99_absolute_half_difference_asinh": p99,
            "p99_relative_half_difference": relative_p99,
            "thresholds": {
                "minimum_psnr_asinh": minimum_psnr,
                "maximum_p99_relative_error": maximum_p99,
            },
            "passed": psnr >= minimum_psnr and relative_p99 <= maximum_p99,
        }

    def _adaptive_reference_frames(
        self, scene: Mapping[str, Any]
    ) -> list[int | None]:
        if self.scene_replay_path(scene) is None:
            return [None]
        return list(range(self.warmup, self.total_frames))

    def prepare_adaptive_references(self) -> None:
        adaptive = self.config["adaptive_reference"]
        levels = tuple(int(value) for value in adaptive["levels"])
        if self.dry_run:
            for scene in self.config["scenes"]:
                print(
                    f"Planning base references for {scene['name']} ...",
                    flush=True,
                )
                for frame in self._adaptive_reference_frames(scene):
                    for split in range(2):
                        self.prepare_reference(
                            scene, split, frame, reference_spp=levels[0]
                        )
            return
        report_path = self.root / "adaptive_reference_report.json"
        report: dict[str, Any] = {
            "schema": "tauray.stereo-oidn.adaptive-reference.v1",
            "profile": {
                "path": str(self.profile_path),
                "sha256": sha256_file(self.profile_path),
            },
            "tauray": {"path": str(self.exe), "sha256": sha256_file(self.exe)},
            "policy": {
                "levels": list(levels),
                "minimum_psnr_asinh": float(
                    adaptive.get("minimum_psnr_asinh", 50.0)
                ),
                "maximum_p99_relative_error": float(
                    adaptive.get("maximum_p99_relative_error", 0.02)
                ),
                "pixel_stride": int(adaptive.get("pixel_stride", 16)),
                "decision_source": "independent_reference_seed_disagreement",
                "model_outputs_used": False,
                "refinement": "weighted_independent_supplemental_chunks",
                "lower_spp_samples_reused": True,
            },
            "states": [],
        }
        for scene in self.config["scenes"]:
            print(f"Preparing adaptive references for {scene['name']} ...", flush=True)
            for frame in self._adaptive_reference_frames(scene):
                cached = [
                    self._cached_reference_spp(scene, split, frame, levels)
                    for split in range(2)
                ]
                current_spp = max(
                    [levels[0], *(value for value in cached if value is not None)]
                )
                for split in range(2):
                    self._ensure_adaptive_reference_spp(
                        scene, split, frame, current_spp, levels
                    )
                audits = [
                    self._reference_disagreement(scene, frame, current_spp)
                ]
                while not audits[-1]["passed"] and current_spp != levels[-1]:
                    current_spp = levels[levels.index(current_spp) + 1]
                    for split in range(2):
                        self._ensure_adaptive_reference_spp(
                            scene, split, frame, current_spp, levels
                        )
                    audits.append(
                        self._reference_disagreement(scene, frame, current_spp)
                    )
                branches = []
                for split in range(2):
                    branch_directory = (
                        self.prepared_dir(scene) / f"reference-{split}"
                    )
                    if frame is not None:
                        branch_directory /= f"frame_{frame:06d}"
                    metadata = load_json(
                        branch_directory / "complete.json"
                    ).get("metadata", {})
                    branches.append(
                        {
                            "reference_seed_index": split,
                            "construction": metadata.get("construction"),
                            "streams": metadata.get("reference_streams", []),
                        }
                    )
                report["states"].append(
                    {
                        "scene": str(scene["name"]),
                        "scene_family": str(
                            scene.get("scene_family", scene["name"])
                        ),
                        "pose_id": scene.get("pose_id"),
                        "frame": frame,
                        "final_spp_per_seed": current_spp,
                        "passed": bool(audits[-1]["passed"]),
                        "exhausted_maximum": (
                            current_spp == levels[-1] and not audits[-1]["passed"]
                        ),
                        "reference_branches": branches,
                        "audits": audits,
                    }
                )
                report["updated_utc"] = utc_now()
                write_json(report_path, report)
        report["complete"] = True
        report["completed_utc"] = utc_now()
        report["state_count"] = len(report["states"])
        report["counts_by_final_spp"] = {
            str(level): sum(
                int(state["final_spp_per_seed"]) == level
                for state in report["states"]
            )
            for level in levels
        }
        write_json(report_path, report)

    def aov_pair(self, scene: Mapping[str, Any], name: str) -> list[Path]:
        directory = self.prepared_dir(scene) / "aov" / name
        return [directory / f"eye_{eye}_0.raw" for eye in range(2)]

    def prepare_aov(self, scene: Mapping[str, Any], renderer: str) -> None:
        directory = self.prepared_dir(scene) / "aov" / renderer
        outputs = self.aov_pair(scene, renderer)
        complete = directory / "complete.json"
        camera_outputs = [
            directory / "camera0.json",
            directory / "camera1.json",
        ]
        command = [
            str(self.exe),
            f"--renderer={renderer}",
            "--default-value=nan",
            f"--headless={directory / 'eye_'}",
        ]
        if renderer == "world-pos":
            command.append(f"--camera-log={directory / 'camera'}")
        command += self.common_args(scene, 1)
        expected = outputs + (camera_outputs if renderer == "world-pos" else [])
        input_fingerprint = self.prepared_input_fingerprint(scene)
        if prepared_cache_valid(
            complete,
            directory=directory,
            command=command,
            input_fingerprint=input_fingerprint,
            outputs=expected,
        ):
            return
        safe_remove_tree(directory, self.root)
        directory.mkdir(parents=True)
        self.execute(command, directory / "render.log")
        if self.dry_run:
            return
        if not all(
            expected_raw(path, self.width, self.height) for path in outputs
        ) or (
            renderer == "world-pos"
            and not all(path.is_file() for path in camera_outputs)
        ):
            raise ExperimentError(f"AOV output is incomplete: {directory}")
        write_prepared_complete(
            complete,
            kind=f"aov-{renderer}",
            directory=directory,
            command=command,
            input_fingerprint=input_fingerprint,
            outputs=expected,
        )

    def prepare_geometry(self, scene: Mapping[str, Any]) -> None:
        directory = self.prepared_dir(scene)
        geometry = directory / "geometry.bin"
        complete = directory / "geometry.complete.json"
        job_path = directory / "geometry-job.json"
        expected_size = 16 + 2 * self.width * self.height * 16
        if (
            complete.is_file()
            and geometry.is_file()
            and geometry.stat().st_size == expected_size
        ):
            return
        job = {
            "width": self.width,
            "height": self.height,
            "zero_disparity_distance": scene["zero_disparity_distance"],
            "aov": {
                name: [str(path) for path in self.aov_pair(scene, name)]
                for name in ("world-pos", "world-normal", "material", "surface-key")
            },
            "camera": [
                str(directory / "aov" / "world-pos" / f"camera{eye}.json")
                for eye in range(2)
            ],
        }
        write_json(job_path, job)
        command = [
            str(self.metrics_exe),
            "geometry",
            str(job_path),
            str(geometry),
        ]
        self.execute(command, directory / "geometry.log")
        if self.dry_run:
            return
        if (
            not geometry.is_file()
            or geometry.stat().st_size != expected_size
        ):
            raise ExperimentError(f"geometry cache was not produced: {geometry}")
        write_json(
            complete,
            {
                "completed_utc": utc_now(),
                "geometry": str(geometry),
                "job_sha256": sha256_file(job_path),
            },
        )

    def prepare(self) -> None:
        self.initialize_manifest()
        for scene in self.config["scenes"]:
            print(f"Preparing {scene['name']} ...", flush=True)
            for split in range(2):
                self.prepare_reference(scene, split)
            for renderer in ("world-pos", "world-normal", "material", "surface-key"):
                self.prepare_aov(scene, renderer)
            self.prepare_geometry(scene)

    def prepare_references(self) -> None:
        """Prepare only high-SPP targets needed by synchronous OIDN capture."""
        self.initialize_manifest()
        if bool(self.config.get("adaptive_reference", {}).get("enabled", False)):
            self.prepare_adaptive_references()
            return
        for scene in self.config["scenes"]:
            print(f"Preparing references for {scene['name']} ...", flush=True)
            for split in range(2):
                self.prepare_reference(scene, split)

    def center_job_dir(
        self, scene: Mapping[str, Any], frame: int | None = None
    ) -> Path:
        directory = self.prepared_dir(scene) / "center-job"
        return directory if frame is None else directory / f"frame_{frame:06d}"

    def prepare_center_aov(
        self,
        scene: Mapping[str, Any],
        renderer: str,
        frame: int | None = None,
    ) -> None:
        center_root = (
            self.center_job_dir(scene)
            if frame is None
            else self.center_job_dir(scene, frame)
        )
        directory = center_root / "aov" / renderer
        output = directory / "eye_0_0.raw"
        complete = directory / "complete.json"
        camera = directory / "camera.json"
        command = [
            str(self.exe),
            f"--renderer={renderer}",
            "--default-value=nan",
            # A single-camera headless render appends only the frame index.
            # Keep the center manifest's eye_0_0.raw contract by including the
            # sole camera index in the prefix explicitly.
            f"--headless={directory / 'eye_0_'}",
        ]
        if renderer == "world-pos":
            command.append(f"--camera-log={directory / 'camera'}")
        if frame is None:
            command += self.common_args(scene, 1, camera_count=1)
        else:
            command += self.common_args(
                scene,
                1,
                camera_count=1,
                replay_frame=frame,
                replay_center=True,
            )
        expected = [output] + ([camera] if renderer == "world-pos" else [])
        input_fingerprint = self.prepared_input_fingerprint(scene)
        if prepared_cache_valid(
            complete,
            directory=directory,
            command=command,
            input_fingerprint=input_fingerprint,
            outputs=expected,
        ):
            return
        safe_remove_tree(directory, self.root)
        directory.mkdir(parents=True)
        self.execute(command, directory / "render.log")
        if self.dry_run:
            return
        if not expected_raw(output, self.width, self.height) or (
            renderer == "world-pos" and not camera.is_file()
        ):
            raise ExperimentError(
                f"offline midpoint AOV is incomplete: {directory}"
            )
        write_prepared_complete(
            complete,
            kind=f"center-aov-{renderer}" +
                (f"-frame-{frame}" if frame is not None else ""),
            directory=directory,
            command=command,
            input_fingerprint=input_fingerprint,
            outputs=expected,
        )

    def prepare_center_job(self, scene: Mapping[str, Any]) -> None:
        aov_renderers = {
            "world-pos": "world-pos",
            "world-flat-normal": "world-flat-normal",
            "material": "gbuffer-material",
            "surface-key": "surface-key",
            "albedo": "albedo",
            "distance": "distance",
        }
        replay = self.scene_replay_path(scene)
        frames: list[int | None] = (
            list(range(self.warmup, self.total_frames))
            if replay is not None
            else [None]
        )
        for frame in frames:
            for renderer in aov_renderers.values():
                self.prepare_center_aov(scene, renderer, frame)
        if self.dry_run:
            return
        directory = self.center_job_dir(scene)
        scene_path = self.scene_path(scene)
        semantic_manifest: dict[str, Any] = {
            "schema": (
                "tauray.stereo-oidn.center-capture.v2"
                if replay is not None
                else "tauray.stereo-oidn.center-capture.v1"
            ),
            "coordinate_system": "offline_true_midpoint_camera",
            "static_scene_assumed": replay is None,
            "scene": {
                "name": str(scene["name"]),
                "path": str(scene_path),
                "sha256": sha256_file(scene_path),
            },
            "profile": {
                "path": str(self.profile_path),
                "sha256": sha256_file(self.profile_path),
            },
            "tauray": {
                "path": str(self.exe),
                "sha256": sha256_file(self.exe),
            },
            "runtime_eye_count": 1,
            "source_stereo_eye_count": 2,
            "width": self.width,
            "height": self.height,
            "producer_renderers": aov_renderers,
        }
        if replay is None:
            semantic_manifest.update(
                {
                    "camera": "aov/world-pos/camera.json",
                    "aovs": {
                        name: f"aov/{renderer}/eye_0_0.raw"
                        for name, renderer in aov_renderers.items()
                    },
                }
            )
        else:
            replay_json = load_json(replay)
            semantic_manifest.update(
                {
                    "camera_sequence": {
                        "path": str(replay),
                        "sha256": sha256_file(replay),
                        "schema": replay_json["schema"],
                        "rig_id": replay_json["rig_id"],
                        "trajectory_id": replay_json["trajectory_id"],
                    },
                    "frames": [
                        {
                            "frame": int(frame),
                            "frame_id": str(
                                replay_json["frames"][int(frame)].get(
                                    "id", int(frame)
                                )
                            ),
                            "scene_time_seconds": replay_json["frames"][
                                int(frame)
                            ].get("scene_time_seconds"),
                            "camera": (
                                f"frame_{int(frame):06d}/aov/world-pos/camera.json"
                            ),
                            "aovs": {
                                name: (
                                    f"frame_{int(frame):06d}/aov/{renderer}/"
                                    "eye_0_0.raw"
                                )
                                for name, renderer in aov_renderers.items()
                            },
                        }
                        for frame in frames
                    ],
                }
            )
        manifest_path = directory / "manifest.json"
        if manifest_path.is_file():
            try:
                previous = load_json(manifest_path)
                recorded = previous.get("manifest_sha256")
                unhashed = dict(previous)
                unhashed.pop("manifest_sha256", None)
                previous_semantic = dict(unhashed)
                previous_semantic.pop("created_utc", None)
                if (
                    previous.get("schema") == semantic_manifest["schema"]
                    and recorded == sha256_json(unhashed)
                    and previous_semantic == semantic_manifest
                ):
                    return
            except (ExperimentError, OSError, TypeError, ValueError):
                pass
        manifest = {**semantic_manifest, "created_utc": utc_now()}
        manifest["manifest_sha256"] = sha256_json(manifest)
        write_json(manifest_path, manifest)

    def run_dir(
        self, scene: Mapping[str, Any], seed: int, algorithm: str
    ) -> Path:
        return self.root / "runs" / str(scene["name"]) / str(seed) / algorithm

    def run_complete(
        self, scene: Mapping[str, Any], seed: int, algorithm: str
    ) -> bool:
        directory = self.run_dir(scene, seed, algorithm)
        raw = sequence_files(directory, "eye_", range(self.total_frames))
        capture_headless = bool(
            self.config.get("capture_headless_outputs", True)
        )
        if not (directory / "complete.json").is_file() or (
            capture_headless
            and not all(expected_raw(path, self.width, self.height) for path in raw)
        ):
            return False
        if algorithm in ("B", "C") and not (directory / "stats.jsonl").is_file():
            return False
        if algorithm == "C" and bool(
            self.config.get("capture_status_outputs", True)
        ):
            return all(
                expected_status(
                    status_file(directory / "status", eye, frame),
                    self.width,
                    self.height,
                )
                for eye in range(2)
                for frame in range(self.total_frames)
            )
        return True

    def run_one(
        self,
        scene: Mapping[str, Any],
        seed: int,
        algorithm: str,
        *,
        synchronous_capture: bool = False,
        device_index: int | None = None,
    ) -> None:
        if self.run_complete(scene, seed, algorithm) and (
            not synchronous_capture
            or self.synchronous_capture_complete(scene, seed, algorithm)
        ):
            return
        directory = self.run_dir(scene, seed, algorithm)
        safe_remove_tree(directory, self.root)
        directory.mkdir(parents=True)
        command = [
            str(self.exe),
            f"--preset={ALGORITHMS[algorithm]}",
            f"--rng-seed={seed}",
            f"--headless={directory / 'eye_'}",
            "--timing=on",
            f"--timing-output={directory / 'timing.log'}",
        ]
        if algorithm in ("B", "C"):
            command.append(
                f"--stereo-restir-v21.stats-output={directory / 'stats.jsonl'}"
            )
        if algorithm == "C" and bool(
            self.config.get("capture_status_outputs", True)
        ):
            status = directory / "status"
            status.mkdir(parents=True)
            command.append(f"--stereo-restir-v21.status-output={status}")
        if synchronous_capture:
            capture_directory = directory / "oidn-capture"
            selected_frames = ",".join(
                str(frame) for frame in range(self.warmup, self.total_frames)
            )
            command.extend(
                (
                    f"--stereo-oidn.capture-directory={capture_directory}",
                    f"--stereo-oidn.capture-frames={selected_frames}",
                )
            )
            if bool(self.config.get("request_exact_center", False)):
                # The runtime stage records the request/provenance only.  The
                # actual third view is rendered by the separate one-camera
                # offline center job above, never in the stereo runtime pass.
                command.append("--stereo-oidn.capture-center=on")
        command += self.common_args(
            scene,
            self.total_frames,
            filetype=(
                "raw"
                if not synchronous_capture
                or bool(self.config.get("capture_headless_outputs", True))
                else "none"
            ),
            devices=(
                (device_index,)
                if device_index is not None
                else (
                    (self.device_indices[0],)
                    if algorithm in ("B", "C")
                    else self.device_indices
                )
            ),
        )
        self.execute(command, directory / "render.log")
        if self.dry_run:
            return
        if bool(self.config.get("capture_headless_outputs", True)) and not all(
            expected_raw(path, self.width, self.height)
            for path in sequence_files(directory, "eye_", range(self.total_frames))
        ):
            raise ExperimentError(f"RAW sequence is incomplete: {directory}")
        if synchronous_capture and not self.synchronous_capture_complete(
            scene, seed, algorithm
        ):
            raise ExperimentError(
                f"synchronous Stereo OIDN capture is incomplete: {directory}"
            )
        capture_records = (
            self.synchronous_capture_file_records(scene, seed, algorithm)
            if synchronous_capture else None
        )
        write_json(
            directory / "complete.json",
            {
                "completed_utc": utc_now(),
                "scene": scene["name"],
                "seed": seed,
                "algorithm": algorithm,
                "command_sha256": sha256_json(command),
                "synchronous_capture_files": capture_records,
            },
        )

    def synchronous_capture_complete(
        self, scene: Mapping[str, Any], seed: int, algorithm: str
    ) -> bool:
        directory = self.run_dir(scene, seed, algorithm)
        path = directory / "oidn-capture" / "manifest.json"
        if not path.is_file():
            return False
        try:
            manifest = load_json(path)
            if manifest.get("schema") != "tauray.stereo_oidn_capture.v1":
                return False
            renderer = manifest["renderer"]
            if (
                int(renderer["width"]) != self.width
                or int(renderer["height"]) != self.height
                or int(renderer["global_seed"]) != seed
                or bool(renderer["stereo_reuse"]) != (algorithm == "C")
                or bool(manifest["center_job"]["requested"])
                != bool(self.config.get("request_exact_center", False))
            ):
                return False
            expected_aovs = {
                "beauty", "albedo", "shading_normal", "flat_normal",
                "depth", "material", "surface_key", "confidence",
            }
            declared = {
                str(item["name"])
                for item in manifest["capture"]["aovs"]
            }
            if declared != expected_aovs:
                return False
            entries = manifest.get("frames", [])
            frames = {int(item["frame"]) for item in entries}
            if frames != set(range(self.warmup, self.total_frames)):
                return False
            for entry in entries:
                frame = int(entry["frame"])
                if set(entry["cameras"]) != {"left", "right"}:
                    return False
                for eye in ("left", "right"):
                    files = entry["files"][eye]
                    if set(files) != expected_aovs:
                        return False
                    for name, relative in files.items():
                        output = path.parent / relative
                        if not output.is_file() or output.stat().st_size <= 0:
                            return False
                        if name == "surface_key" and output.stat().st_size != (
                            96 + self.width * self.height * 2 * 4
                        ):
                            return False
                        if frame < self.warmup or frame >= self.total_frames:
                            return False
            complete_path = directory / "complete.json"
            if complete_path.is_file():
                complete = load_json(complete_path)
                records = complete.get("synchronous_capture_files")
                if not isinstance(records, list) or not records:
                    return False
                for record in records:
                    recorded_path = (directory / str(record["path"])).resolve()
                    try:
                        recorded_path.relative_to(directory.resolve())
                    except ValueError:
                        return False
                    if (
                        not recorded_path.is_file()
                        or recorded_path.stat().st_size != int(record["size"])
                        or sha256_file(recorded_path) != str(record["sha256"])
                    ):
                        return False
            return True
        except (ExperimentError, KeyError, OSError, TypeError, ValueError):
            return False

    def synchronous_capture_file_records(
        self, scene: Mapping[str, Any], seed: int, algorithm: str
    ) -> list[dict[str, Any]]:
        directory = self.run_dir(scene, seed, algorithm)
        manifest_path = directory / "oidn-capture" / "manifest.json"
        manifest = load_json(manifest_path)
        paths = {manifest_path.resolve()}
        for entry in manifest["frames"]:
            for eye in ("left", "right"):
                for relative in entry["files"][eye].values():
                    paths.add((manifest_path.parent / relative).resolve())
        records = []
        for path in sorted(paths, key=lambda value: value.as_posix()):
            path.relative_to(directory.resolve())
            records.append(
                {
                    "path": path.relative_to(directory).as_posix(),
                    "size": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            )
        return records

    def run(self) -> None:
        self.initialize_manifest()
        jobs = [
            (scene, int(seed), algorithm)
            for scene in self.config["scenes"]
            for seed in self.config["seeds"]
            for algorithm in ALGORITHMS
        ]
        random.Random(self.master_seed).shuffle(jobs)
        for index, (scene, seed, algorithm) in enumerate(jobs, 1):
            print(
                f"[{index}/{len(jobs)}] {scene['name']} seed={seed} {algorithm}",
                flush=True,
            )
            self.run_one(scene, seed, algorithm)

    def capture(self) -> str:
        """Capture synchronized pre-denoiser AOVs for configured reuse cells."""
        self.prepare_references()
        if bool(self.config.get("request_exact_center", False)):
            for scene in self.config["scenes"]:
                print(
                    f"Preparing offline midpoint camera for {scene['name']} ...",
                    flush=True,
                )
                self.prepare_center_job(scene)
        algorithms = tuple(self.config.get("capture_algorithms", ("B", "C")))
        if (
            not algorithms
            or len(set(algorithms)) != len(algorithms)
            or any(algorithm not in ("B", "C") for algorithm in algorithms)
        ):
            raise ExperimentError(
                "stereo OIDN capture algorithms must be a non-empty unique "
                "subset of B/C"
            )
        states = list(self.config["scenes"])
        random.Random(self.master_seed).shuffle(states)
        seeds = tuple(int(seed) for seed in self.config["seeds"])
        jobs_per_state = len(seeds) * len(algorithms)
        total_jobs = len(states) * jobs_per_state
        queues = [states[offset::len(self.device_indices)]
                  for offset in range(len(self.device_indices))]
        stop = threading.Event()

        def run_device_queue(
            device_index: int,
            device_states: Sequence[Mapping[str, Any]],
        ) -> None:
            try:
                for scene in device_states:
                    state_index = states.index(scene)
                    for seed_offset, seed in enumerate(seeds):
                        for algorithm_offset, algorithm in enumerate(algorithms):
                            if stop.is_set():
                                return
                            index = (
                                state_index * jobs_per_state
                                + seed_offset * len(algorithms)
                                + algorithm_offset
                                + 1
                            )
                            print(
                                f"[{index}/{total_jobs}] capture {scene['name']} "
                                f"seed={seed} {algorithm} device={device_index}",
                                flush=True,
                            )
                            self.run_one(
                                scene,
                                seed,
                                algorithm,
                                synchronous_capture=True,
                                device_index=device_index,
                            )
            except BaseException:
                stop.set()
                raise

        if len(self.device_indices) == 1:
            run_device_queue(self.device_indices[0], queues[0])
        else:
            with ThreadPoolExecutor(
                max_workers=len(self.device_indices),
                thread_name_prefix="tauray-gpu",
            ) as executor:
                futures = [
                    executor.submit(run_device_queue, device_index, queue)
                    for device_index, queue in zip(self.device_indices, queues)
                ]
                for future in futures:
                    future.result()
        return "pass"

    def parse_stats(self, path: Path) -> dict[int, dict[str, Any]]:
        records: dict[int, dict[str, Any]] = {}
        try:
            with path.open("r", encoding="utf-8") as source:
                for line_number, line in enumerate(source, 1):
                    if not line.strip():
                        continue
                    record = json.loads(line)
                    if record.get("schema") != "tauray.stereo-restir-v2.1.stats.v1":
                        raise ExperimentError(
                            f"unexpected stats schema at {path}:{line_number}"
                        )
                    frame = int(record["frame"])
                    if frame in records:
                        raise ExperimentError(f"duplicate stats frame {frame}: {path}")
                    records[frame] = record
        except (OSError, json.JSONDecodeError, KeyError) as error:
            raise ExperimentError(f"invalid stats file {path}: {error}") from error
        expected = set(range(self.total_frames))
        if set(records) != expected:
            raise ExperimentError(
                f"stats frame set mismatch in {path}: "
                f"missing={sorted(expected-set(records))}, "
                f"extra={sorted(set(records)-expected)}"
            )
        return records

    def validate_integrity(
        self, scene: Mapping[str, Any], seed: int
    ) -> tuple[dict[str, Any], dict[str, int]]:
        b = self.parse_stats(self.run_dir(scene, seed, "B") / "stats.jsonl")
        c = self.parse_stats(self.run_dir(scene, seed, "C") / "stats.jsonl")
        hashes_match = all(
            b[frame]["native_reservoir_hash"]
            == c[frame]["native_reservoir_hash"]
            for frame in range(self.total_frames)
        )
        if not hashes_match:
            raise ExperimentError(
                f"native reservoir hash mismatch: {scene['name']} seed={seed}"
            )
        fallback_ok = True
        expected_status = {
            "attempted": 0,
            "projection_valid": 0,
            "surface_valid": 0,
            "shift_success": 0,
            "fusion_valid": 0,
            "source_selected": 0,
            "reciprocal": 0,
            "fallback": 0,
            "rejected_projection": 0,
            "rejected_surface": 0,
            "rejected_empty_reservoir": 0,
            "rejected_shift": 0,
            "rejected_weight": 0,
        }
        for frame in range(self.warmup, self.total_frames):
            for direction in c[frame]["directions"]:
                verification = direction["fallback_verification"]
                fallback_ok &= (
                    int(verification["reservoir_mismatch"]) == 0
                    and int(verification["color_mismatch"]) == 0
                )
                attempted = int(direction["attempted"])
                fused = int(direction["fusion_valid"])
                expected_status["attempted"] += attempted
                expected_status["projection_valid"] += int(
                    direction["projection_valid"]
                )
                expected_status["surface_valid"] += int(
                    direction["surface_valid"]
                )
                expected_status["shift_success"] += int(
                    direction["shift_success"]
                )
                expected_status["fusion_valid"] += fused
                expected_status["source_selected"] += int(
                    direction["source_selected"]
                )
                expected_status["reciprocal"] += int(direction["reciprocal"])
                expected_status["fallback"] += attempted - fused
                rejected = direction["rejected"]
                expected_status["rejected_projection"] += int(
                    rejected["projection"]
                )
                expected_status["rejected_surface"] += int(
                    rejected["surface"]
                )
                expected_status["rejected_empty_reservoir"] += int(
                    rejected["empty_reservoir"]
                )
                expected_status["rejected_shift"] += int(rejected["shift"])
                expected_status["rejected_weight"] += int(rejected["weight"])
        if not fallback_ok:
            raise ExperimentError(
                f"fallback verification failed: {scene['name']} seed={seed}"
            )
        return {
            "native_hashes_match": True,
            "fallback_reservoir_color_match": True,
            "stats_frames": self.total_frames,
        }, expected_status

    def metrics_path(self, scene: Mapping[str, Any], seed: int) -> Path:
        return self.root / "metrics" / str(scene["name"]) / f"{seed}.json"

    def analyze_one(self, scene: Mapping[str, Any], seed: int) -> None:
        output = self.metrics_path(scene, seed)
        if output.is_file():
            return
        for algorithm in ALGORITHMS:
            if not self.run_complete(scene, seed, algorithm):
                raise ExperimentError(
                    f"run is incomplete: {scene['name']} seed={seed} {algorithm}"
                )
        integrity, expected_counts = self.validate_integrity(scene, seed)
        directory = output.parent
        directory.mkdir(parents=True, exist_ok=True)
        job_path = directory / f"{seed}.job.json"
        prepared = self.prepared_dir(scene)
        job = {
            "scene": scene["name"],
            "width": self.width,
            "height": self.height,
            "warmup_frames": self.warmup,
            "measurement_frames": self.measurement,
            "geometry": str(prepared / "geometry.bin"),
            "references": [
                [str(path) for path in self.reference_pair(scene, split)]
                for split in range(2)
            ],
            "algorithms": {
                algorithm: {
                    "directory": str(self.run_dir(scene, seed, algorithm)),
                    "prefix": "eye_",
                }
                for algorithm in ALGORITHMS
            },
            "status_directory": str(self.run_dir(scene, seed, "C") / "status"),
        }
        write_json(job_path, job)
        command = [
            str(self.metrics_exe),
            "analyze",
            str(job_path),
            str(output),
        ]
        self.execute(command, directory / f"{seed}.analyze.log")
        metrics = load_json(output)
        actual_counts = {
            name: int(metrics.get("status_counts", {}).get(name, 0))
            for name in expected_counts
        }
        if actual_counts != expected_counts:
            raise ExperimentError(
                f"status/stats count mismatch for {scene['name']} seed={seed}: "
                f"status={actual_counts}, stats={expected_counts}"
            )
        metrics["integrity"] = integrity | {
            "status_counts_match_stats": True,
        }
        write_json(output, metrics)
        if self.keep_raw == "none":
            self.remove_seed_raw(scene, seed)

    def analyze(self) -> None:
        self.initialize_manifest()
        for scene in self.config["scenes"]:
            for seed in self.config["seeds"]:
                print(f"Analyzing {scene['name']} seed={seed} ...", flush=True)
                self.analyze_one(scene, int(seed))

    def remove_seed_raw(self, scene: Mapping[str, Any], seed: int) -> None:
        for algorithm in ALGORITHMS:
            directory = self.run_dir(scene, seed, algorithm)
            if not directory.is_dir():
                continue
            for path in directory.glob("eye_*.raw"):
                path.unlink()
            status = directory / "status"
            if status.is_dir():
                safe_remove_tree(status, self.root)

    def metric_rows(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for scene in self.config["scenes"]:
            for seed_value in self.config["seeds"]:
                seed = int(seed_value)
                value = load_json(self.metrics_path(scene, seed))
                for region in REGIONS:
                    row: dict[str, Any] = {
                        "scene": scene["name"],
                        "seed": seed,
                        "region": region,
                        "reference_noise_bce_asinh": value["reference_noise"].get(
                            "bce_asinh"
                        ),
                    }
                    for algorithm in ALGORITHMS:
                        result = value["algorithms"][algorithm]["regions"][region]
                        for metric in (
                            "count",
                            "bce_asinh",
                            "nbi_asinh",
                            "rho_asinh",
                            "bce_linear_rgb",
                            "nbi_linear_rgb",
                            "common_mode_asinh",
                        ):
                            row[f"{algorithm}_{metric}"] = result.get(metric)
                    for baseline in ("A", "B"):
                        contrast = value.get("contrasts", {}).get(
                            f"C/{baseline}", {}
                        ).get(region, {})
                        for metric, ratio in contrast.items():
                            row[f"C_{baseline}_{metric}_ratio"] = ratio
                    if region == "all":
                        for algorithm in ALGORITHMS:
                            for eye in ("left", "right"):
                                quality = value["algorithms"][algorithm][
                                    "per_eye"
                                ][eye]
                                for metric in (
                                    "mse_linear_rgb",
                                    "relative_mse_linear_rgb",
                                    "mse_asinh_luminance",
                                    "psnr_asinh",
                                    "bias_asinh_luminance",
                                    "gradient_mse",
                                    "laplacian_mse",
                                    "temporal_flicker_mse",
                                ):
                                    row[
                                        f"{algorithm}_{eye}_{metric}"
                                    ] = quality.get(metric)
                    rows.append(row)
        return rows

    def hierarchical_bootstrap(
        self,
        values: Mapping[str, Sequence[float]],
        replicates: int,
        seed_key: str,
    ) -> tuple[float, float]:
        scenes = sorted(values)
        rng_seed = int.from_bytes(
            hashlib.sha256(seed_key.encode("utf-8")).digest()[:8], "little"
        ) ^ self.master_seed
        rng = random.Random(rng_seed)
        samples: list[float] = []
        for _ in range(replicates):
            draw: list[float] = []
            for _scene_draw in scenes:
                scene = rng.choice(scenes)
                scene_values = values[scene]
                draw.extend(
                    rng.choice(scene_values) for _ in range(len(scene_values))
                )
            samples.append(statistics.fmean(draw))
        samples.sort()
        low = samples[max(0, math.ceil(0.025 * len(samples)) - 1)]
        high = samples[min(len(samples) - 1, math.ceil(0.975 * len(samples)) - 1)]
        return low, high

    def sign_flip_p(self, values: Sequence[float], trials: int, key: str) -> float:
        if not values:
            return math.nan
        observed = abs(statistics.fmean(values))
        rng_seed = int.from_bytes(
            hashlib.sha256(key.encode("utf-8")).digest()[:8], "little"
        ) ^ self.master_seed
        rng = random.Random(rng_seed)
        exceed = 0
        for _ in range(trials):
            value = abs(
                statistics.fmean(
                    item if rng.getrandbits(1) else -item for item in values
                )
            )
            if value >= observed:
                exceed += 1
        return (exceed + 1.0) / (trials + 1.0)

    def paired_stat(
        self,
        rows: Sequence[Mapping[str, Any]],
        baseline: str,
        metric: str,
        region: str = "all",
        additive: bool = False,
    ) -> dict[str, Any] | None:
        grouped: dict[str, list[float]] = {}
        raw_effects: list[float] = []
        ratios: list[float] = []
        for row in rows:
            # Per-eye quality rows are scene/seed aggregates and therefore
            # implicitly belong to the full-image ("all") region.
            if row.get("region", "all") != region:
                continue
            c = row.get(f"C_{metric}")
            b = row.get(f"{baseline}_{metric}")
            if not isinstance(c, (int, float)) or not isinstance(b, (int, float)):
                continue
            if additive:
                effect = float(c) - float(b)
            else:
                if c <= 0 or b <= 0:
                    continue
                ratio = float(c) / float(b)
                ratios.append(ratio)
                effect = math.log(ratio)
            grouped.setdefault(str(row["scene"]), []).append(effect)
            raw_effects.append(effect)
        if not raw_effects:
            return None
        replicates = int(self.config.get("bootstrap_replicates", 20000))
        low, high = self.hierarchical_bootstrap(
            grouped, replicates, f"{baseline}:{metric}:{region}:{additive}"
        )
        p = self.sign_flip_p(
            raw_effects,
            int(self.config.get("permutation_trials", 100000)),
            f"{baseline}:{metric}:{region}:{additive}",
        )
        if additive:
            return {
                "estimate": statistics.fmean(raw_effects),
                "ci95": [low, high],
                "p_sign_flip": p,
                "pair_count": len(raw_effects),
            }
        return {
            "geometric_mean_ratio": math.exp(statistics.fmean(raw_effects)),
            "ci95": [math.exp(low), math.exp(high)],
            "paired_median_reduction": 1.0 - statistics.median(ratios),
            "improved_fraction": sum(value < 1.0 for value in ratios)
            / len(ratios),
            "p_sign_flip": p,
            "pair_count": len(raw_effects),
        }

    def quality_rows(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        metrics = (
            "mse_linear_rgb",
            "relative_mse_linear_rgb",
            "mse_asinh_luminance",
            "psnr_asinh",
            "bias_asinh_luminance",
            "gradient_mse",
            "laplacian_mse",
            "temporal_flicker_mse",
        )
        for scene in self.config["scenes"]:
            for seed_value in self.config["seeds"]:
                seed = int(seed_value)
                value = load_json(self.metrics_path(scene, seed))
                row: dict[str, Any] = {"scene": scene["name"], "seed": seed}
                for algorithm in ALGORITHMS:
                    for metric in metrics:
                        samples = []
                        for eye in ("left", "right"):
                            sample = value["algorithms"][algorithm][
                                "per_eye"
                            ][eye].get(metric)
                            row[f"{algorithm}_{metric}_{eye}"] = sample
                            samples.append(sample)
                        numeric = [
                            float(item)
                            for item in samples
                            if isinstance(item, (int, float))
                        ]
                        row[f"{algorithm}_{metric}"] = (
                            statistics.fmean(numeric) if numeric else None
                        )
                rows.append(row)
        return rows

    def summarize(self, rows: list[dict[str, Any]]) -> dict[str, Any]:
        summary: dict[str, Any] = {
            "schema": "tauray.stereo-v21-experiment.summary.v1",
            "profile": self.name,
            "generated_utc": utc_now(),
            "formal_gates_enabled": bool(self.config.get("formal_gates", False)),
            "contrasts": {},
            "integrity": {"all_passed": True, "pairs": []},
        }
        for scene in self.config["scenes"]:
            for seed_value in self.config["seeds"]:
                seed = int(seed_value)
                metrics = load_json(self.metrics_path(scene, seed))
                integrity = metrics.get("integrity", {})
                passed = all(
                    integrity.get(name) is True
                    for name in (
                        "native_hashes_match",
                        "fallback_reservoir_color_match",
                        "status_counts_match_stats",
                    )
                )
                summary["integrity"]["pairs"].append(
                    {
                        "scene": scene["name"],
                        "seed": seed,
                        "passed": passed,
                        "checks": integrity,
                    }
                )
                summary["integrity"]["all_passed"] &= passed
        for baseline in ("A", "B"):
            contrast: dict[str, Any] = {}
            for metric in ("bce_asinh", "nbi_asinh", "bce_linear_rgb"):
                contrast[metric] = self.paired_stat(rows, baseline, metric)
            contrast["rho_asinh_difference"] = self.paired_stat(
                rows, baseline, "rho_asinh", additive=True
            )
            summary["contrasts"][f"C/{baseline}"] = contrast
        summary["depth_C/B"] = {
            region: self.paired_stat(rows, "B", "bce_asinh", region=region)
            for region in ("z_lt_d", "z_eq_d", "z_gt_d")
        }
        summary["subgroups_C/B"] = {
            region: self.paired_stat(rows, "B", "bce_asinh", region=region)
            for region in (
                "interior",
                "boundary",
                "diffuse",
                "glossy",
                "fusion_valid",
                "source_selected",
                "fallback",
            )
        }
        subgroup_results = list(summary["depth_C/B"].values()) + list(
            summary["subgroups_C/B"].values()
        )
        indexed_p = sorted(
            (
                (index, float(result["p_sign_flip"]))
                for index, result in enumerate(subgroup_results)
                if result and isinstance(result.get("p_sign_flip"), (int, float))
            ),
            key=lambda item: item[1],
        )
        running = 0.0
        total_tests = len(indexed_p)
        for rank, (index, p_value) in enumerate(indexed_p):
            adjusted = min(1.0, (total_tests - rank) * p_value)
            running = max(running, adjusted)
            subgroup_results[index]["p_holm"] = running
        quality = self.quality_rows()
        summary["quality"] = {}
        for baseline in ("A", "B"):
            quality_summary = {
                metric: self.paired_stat(quality, baseline, metric)
                for metric in (
                    "mse_linear_rgb",
                    "relative_mse_linear_rgb",
                    "mse_asinh_luminance",
                    "gradient_mse",
                    "laplacian_mse",
                    "temporal_flicker_mse",
                )
            }
            quality_summary["psnr_asinh_difference"] = self.paired_stat(
                quality, baseline, "psnr_asinh", additive=True
            )
            quality_summary["bias_asinh_luminance_difference"] = (
                self.paired_stat(
                    quality, baseline, "bias_asinh_luminance", additive=True
                )
            )
            for eye in ("left", "right"):
                for metric in ("mse_linear_rgb", "gradient_mse"):
                    quality_summary[f"{metric}_{eye}"] = self.paired_stat(
                        quality, baseline, f"{metric}_{eye}"
                    )
            summary["quality"][f"C/{baseline}"] = quality_summary

        noise_by_scene: dict[str, float] = {}
        for row in rows:
            if row["region"] != "all":
                continue
            noise = row.get("reference_noise_bce_asinh")
            baseline = row.get("B_bce_asinh")
            if isinstance(noise, (int, float)) and isinstance(
                baseline, (int, float)
            ) and baseline > 0:
                fraction = float(noise) / float(baseline)
                name = str(row["scene"])
                noise_by_scene[name] = max(noise_by_scene.get(name, 0.0), fraction)
        summary["reference_noise_fraction"] = noise_by_scene
        summary["reference_noise_sufficient_by_scene"] = {
            name: fraction <= 0.10
            for name, fraction in noise_by_scene.items()
        }
        reference_insufficient = bool(self.config.get("formal_gates", False)) and any(
            value > 0.10 for value in noise_by_scene.values()
        )

        gates: list[dict[str, Any]] = []

        def gate(name: str, passed: bool, observed: object) -> None:
            gates.append({"name": name, "passed": bool(passed), "observed": observed})

        if self.config.get("formal_gates", False):
            gate(
                "native hash, fallback, and status integrity",
                summary["integrity"]["all_passed"],
                summary["integrity"],
            )
            for baseline in ("A", "B"):
                result = summary["contrasts"][f"C/{baseline}"]["bce_asinh"]
                gate(
                    f"C/{baseline} BCE ratio <= 0.90",
                    bool(result)
                    and result["geometric_mean_ratio"] <= 0.90
                    and result["ci95"][1] < 1.0,
                    result,
                )
                gate(
                    f"C/{baseline} improved fraction >= 0.70",
                    bool(result) and result["improved_fraction"] >= 0.70,
                    result,
                )
                nbi = summary["contrasts"][f"C/{baseline}"]["nbi_asinh"]
                gate(
                    f"C/{baseline} NBI ratio <= 0.90",
                    bool(nbi)
                    and nbi["geometric_mean_ratio"] <= 0.90
                    and nbi["ci95"][1] < 1.0,
                    nbi,
                )
                rho = summary["contrasts"][f"C/{baseline}"][
                    "rho_asinh_difference"
                ]
                gate(
                    f"C/{baseline} rho increases",
                    bool(rho) and rho["ci95"][0] > 0.0,
                    rho,
                )
                linear = summary["contrasts"][f"C/{baseline}"]["bce_linear_rgb"]
                gate(
                    f"C/{baseline} linear BCE improves",
                    bool(linear) and linear["ci95"][1] < 1.0,
                    linear,
                )
                for eye in ("left", "right"):
                    mse = summary["quality"][f"C/{baseline}"][
                        f"mse_linear_rgb_{eye}"
                    ]
                    gradient = summary["quality"][f"C/{baseline}"][
                        f"gradient_mse_{eye}"
                    ]
                    gate(
                        f"C/{baseline} {eye} MSE non-inferior",
                        bool(mse) and mse["ci95"][1] <= 1.02,
                        mse,
                    )
                    gate(
                        f"C/{baseline} {eye} gradient non-inferior",
                        bool(gradient) and gradient["ci95"][1] <= 1.05,
                        gradient,
                    )
            for region, result in summary["depth_C/B"].items():
                gate(
                    f"C/B {region} BCE improves",
                    bool(result) and result["ci95"][1] < 1.0,
                    result,
                )
        else:
            gate(
                "smoke pipeline integrity",
                summary["integrity"]["all_passed"],
                summary["integrity"],
            )

        summary["gates"] = gates
        summary["reference_insufficient"] = reference_insufficient
        if reference_insufficient:
            summary["decision"] = "reference_insufficient"
        elif all(item["passed"] for item in gates):
            summary["decision"] = "pass"
        else:
            summary["decision"] = "fail"

        primary_bce = [
            summary["contrasts"][contrast]["bce_asinh"]
            for contrast in ("C/A", "C/B")
        ]
        summary["strong_binocular_consistency_improvement"] = all(
            result
            and result["geometric_mean_ratio"] <= 0.80
            and result["ci95"][1] < 1.0
            for result in primary_bce
        )

        ab_ratios: list[float] = []
        for row in rows:
            if row["region"] != "all":
                continue
            a = row.get("A_bce_asinh")
            b = row.get("B_bce_asinh")
            if isinstance(a, (int, float)) and isinstance(b, (int, float)) and a > 0:
                ab_ratios.append(float(b) / float(a))
        quality_ab_ratios: list[float] = []
        for row in quality:
            a = row.get("A_mse_linear_rgb")
            b = row.get("B_mse_linear_rgb")
            if isinstance(a, (int, float)) and isinstance(
                b, (int, float)
            ) and a > 0 and b > 0:
                quality_ab_ratios.append(float(b) / float(a))
        if ab_ratios:
            ab_geometric = math.exp(
                statistics.fmean(math.log(value) for value in ab_ratios)
            )
            quality_geometric = (
                math.exp(
                    statistics.fmean(
                        math.log(value) for value in quality_ab_ratios
                    )
                )
                if quality_ab_ratios
                else None
            )
            summary["A_B_equivalence"] = {
                "bce_geometric_mean_ratio": ab_geometric,
                "per_eye_mse_geometric_mean_ratio": quality_geometric,
                "within_5_percent": 0.95 <= ab_geometric <= 1.05
                and quality_geometric is not None
                and 0.95 <= quality_geometric <= 1.05,
            }
        return summary

    def write_pairs_csv(self, rows: Sequence[Mapping[str, Any]]) -> None:
        path = self.root / "pairs.csv"
        fields = sorted({key for row in rows for key in row})
        with path.open("w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    def write_svg(self, summary: Mapping[str, Any]) -> None:
        entries: list[tuple[str, float, float, float]] = []
        for contrast in ("C/A", "C/B"):
            for metric in ("bce_asinh", "nbi_asinh", "bce_linear_rgb"):
                value = summary["contrasts"][contrast].get(metric)
                if value:
                    entries.append(
                        (
                            f"{contrast} {metric}",
                            value["geometric_mean_ratio"],
                            value["ci95"][0],
                            value["ci95"][1],
                        )
                    )
        width = 900
        height = 70 + 42 * len(entries)
        left, right = 260, 860
        x_min, x_max = 0.5, 1.2

        def x_position(value: float) -> float:
            clipped = min(max(value, x_min), x_max)
            return left + (clipped - x_min) / (x_max - x_min) * (right - left)

        lines = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
            f'height="{height}" viewBox="0 0 {width} {height}">',
            '<rect width="100%" height="100%" fill="white"/>',
            '<style>text{font-family:Segoe UI,Arial;font-size:14px}</style>',
            f'<line x1="{x_position(1.0):.1f}" y1="35" '
            f'x2="{x_position(1.0):.1f}" y2="{height-25}" '
            'stroke="#b91c1c" stroke-dasharray="5,5"/>',
        ]
        for index, (label, point, low, high) in enumerate(entries):
            y = 55 + index * 42
            lines.append(f'<text x="12" y="{y+5}">{label}</text>')
            lines.append(
                f'<line x1="{x_position(low):.1f}" y1="{y}" '
                f'x2="{x_position(high):.1f}" y2="{y}" '
                'stroke="#1f2937" stroke-width="2"/>'
            )
            lines.append(
                f'<circle cx="{x_position(point):.1f}" cy="{y}" r="5" '
                'fill="#2563eb"/>'
            )
            lines.append(
                f'<text x="{right+5}" y="{y+5}">{point:.3f} '
                f'[{low:.3f}, {high:.3f}]</text>'
            )
        lines.append("</svg>")
        plots = self.root / "plots"
        plots.mkdir(parents=True, exist_ok=True)
        (plots / "forest.svg").write_text("\n".join(lines), encoding="utf-8")

    def write_markdown(self, summary: Mapping[str, Any]) -> None:
        scope = (
            "formal acceptance gates enabled"
            if summary["formal_gates_enabled"]
            else "pipeline Smoke only; effect sizes are not scientific evidence"
        )
        lines = [
            f"# Stereo ReSTIR v2.1 experiment: {self.name}",
            "",
            f"- Decision: **{summary['decision']}**",
            f"- Generated: {summary['generated_utc']}",
            f"- Resolution: {self.width}×{self.height}",
            f"- Scenes × seeds: {len(self.config['scenes'])} × "
            f"{len(self.config['seeds'])}",
            f"- Strong binocular-consistency improvement: "
            f"**{summary['strong_binocular_consistency_improvement']}**",
            f"- Scope: {scope}",
            "",
            "## Primary contrasts",
            "",
            "| Contrast | Metric | Ratio/difference | 95% CI | Improved | p |",
            "|---|---|---:|---:|---:|---:|",
        ]
        for contrast in ("C/A", "C/B"):
            for metric in ("bce_asinh", "nbi_asinh", "bce_linear_rgb"):
                value = summary["contrasts"][contrast].get(metric)
                if not value:
                    continue
                lines.append(
                    f"| {contrast} | {metric} | "
                    f"{value['geometric_mean_ratio']:.4f} | "
                    f"[{value['ci95'][0]:.4f}, {value['ci95'][1]:.4f}] | "
                    f"{value['improved_fraction']:.1%} | "
                    f"{value['p_sign_flip']:.4g} |"
                )
            rho = summary["contrasts"][contrast].get("rho_asinh_difference")
            if rho:
                lines.append(
                    f"| {contrast} | rho difference | {rho['estimate']:.4f} | "
                    f"[{rho['ci95'][0]:.4f}, {rho['ci95'][1]:.4f}] | — | "
                    f"{rho['p_sign_flip']:.4g} |"
                )
        lines += [
            "",
            "## Per-eye quality and temporal guards",
            "",
            "| Contrast | Metric | Ratio/difference | 95% CI |",
            "|---|---|---:|---:|",
        ]
        for contrast in ("C/A", "C/B"):
            for metric in (
                "mse_linear_rgb",
                "gradient_mse",
                "laplacian_mse",
                "temporal_flicker_mse",
            ):
                value = summary["quality"][contrast].get(metric)
                if value:
                    lines.append(
                        f"| {contrast} | {metric} | "
                        f"{value['geometric_mean_ratio']:.4f} | "
                        f"[{value['ci95'][0]:.4f}, "
                        f"{value['ci95'][1]:.4f}] |"
                    )
            psnr = summary["quality"][contrast].get(
                "psnr_asinh_difference"
            )
            if psnr:
                lines.append(
                    f"| {contrast} | asinh PSNR difference | "
                    f"{psnr['estimate']:.4f} | "
                    f"[{psnr['ci95'][0]:.4f}, "
                    f"{psnr['ci95'][1]:.4f}] |"
                )
        lines += [
            "",
            "## Acceptance gates",
            "",
            "| Result | Gate |",
            "|---|---|",
        ]
        for gate in summary["gates"]:
            lines.append(f"| {'PASS' if gate['passed'] else 'FAIL'} | {gate['name']} |")
        if summary.get("A_B_equivalence"):
            equivalence = summary["A_B_equivalence"]
            quality_ratio = equivalence[
                "per_eye_mse_geometric_mean_ratio"
            ]
            quality_text = (
                f"{quality_ratio:.4f}"
                if isinstance(quality_ratio, (int, float))
                else "n/a"
            )
            lines += [
                "",
                "## Native-chain comparability",
                "",
                f"A/B BCE geometric ratio: "
                f"{equivalence['bce_geometric_mean_ratio']:.4f}; "
                f"per-eye MSE ratio: "
                f"{quality_text}; "
                f"within ±5%: {equivalence['within_5_percent']}.",
            ]
        lines += [
            "",
            "## Reference noise floor",
            "",
            "| Scene | Half-difference/B BCE | Sufficient |",
            "|---|---:|---:|",
        ]
        for scene, fraction in sorted(
            summary["reference_noise_fraction"].items()
        ):
            sufficient = summary["reference_noise_sufficient_by_scene"][
                scene
            ]
            lines.append(
                f"| {scene} | {fraction:.4f} | {sufficient} |"
            )
        lines += [
            "",
            "Machine-readable details are in `summary.json` and `pairs.csv`. "
            "The forest plot is in `plots/forest.svg`.",
            "",
        ]
        (self.root / "report.md").write_text("\n".join(lines), encoding="utf-8")

    def failed_raw_pairs(
        self, summary: Mapping[str, Any]
    ) -> set[tuple[str, int]]:
        insufficient_scenes = {
            str(scene)
            for scene, sufficient in summary[
                "reference_noise_sufficient_by_scene"
            ].items()
            if not sufficient
        }
        failed: set[tuple[str, int]] = set()
        for scene in self.config["scenes"]:
            scene_name = str(scene["name"])
            for seed_value in self.config["seeds"]:
                seed = int(seed_value)
                if scene_name in insufficient_scenes:
                    failed.add((scene_name, seed))
                    continue
                metrics = load_json(self.metrics_path(scene, seed))
                algorithms = metrics["algorithms"]
                keep = False
                for baseline in ("A", "B"):
                    c_bce = algorithms["C"]["regions"]["all"].get(
                        "bce_asinh"
                    )
                    b_bce = algorithms[baseline]["regions"]["all"].get(
                        "bce_asinh"
                    )
                    if (
                        not isinstance(c_bce, (int, float))
                        or not isinstance(b_bce, (int, float))
                        or b_bce <= 0
                        or c_bce / b_bce > 0.90
                    ):
                        keep = True
                    for eye in ("left", "right"):
                        c_eye = algorithms["C"]["per_eye"][eye]
                        b_eye = algorithms[baseline]["per_eye"][eye]
                        for metric, limit in (
                            ("mse_linear_rgb", 1.02),
                            ("gradient_mse", 1.05),
                        ):
                            c_value = c_eye.get(metric)
                            b_value = b_eye.get(metric)
                            if (
                                not isinstance(c_value, (int, float))
                                or not isinstance(b_value, (int, float))
                                or b_value <= 0
                                or c_value / b_value > limit
                            ):
                                keep = True
                if keep:
                    failed.add((scene_name, seed))
        return failed

    def report(self) -> str:
        self.initialize_manifest()
        rows = self.metric_rows()
        self.write_pairs_csv(rows)
        summary = self.summarize(rows)
        write_json(self.root / "summary.json", summary)
        self.write_svg(summary)
        self.write_markdown(summary)
        if self.keep_raw != "all":
            retain = (
                self.failed_raw_pairs(summary)
                if self.keep_raw == "failures"
                and summary["decision"] != "pass"
                else set()
            )
            for scene in self.config["scenes"]:
                for seed in self.config["seeds"]:
                    key = (str(scene["name"]), int(seed))
                    if key not in retain:
                        self.remove_seed_raw(scene, int(seed))
        print(f"Decision: {summary['decision']}")
        print(f"Report: {self.root / 'report.md'}")
        return str(summary["decision"])

    def all(self) -> str:
        self.prepare()
        self.run()
        if self.dry_run:
            return "pass"
        self.analyze()
        return self.report()


def status_file(directory: Path, eye: int, frame: int) -> Path:
    return directory / (
        f"status_{'left' if eye == 0 else 'right'}_{frame:06d}.u32"
    )


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=("prepare", "run", "capture", "analyze", "report", "all")
    )
    parser.add_argument(
        "--profile",
        default="smoke",
        help=(
            "smoke, formal, formal_hd, stereo_oidn_smoke, "
            "stereo_oidn_formal, or a profile JSON path"
        ),
    )
    parser.add_argument("--exe", help="path to tauray executable")
    parser.add_argument("--metrics-exe", help="path to stereo-v21-metrics")
    parser.add_argument("--scene-root", help="root containing external scenes")
    parser.add_argument("--output-root", help="experiment output parent")
    parser.add_argument(
        "--keep-raw",
        choices=("failures", "all", "none"),
        default="failures",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> int:
    args = make_parser().parse_args()
    try:
        if args.dry_run and args.action not in ("prepare", "run", "capture", "all"):
            raise ExperimentError(
                "--dry-run is supported only for prepare, run, and all"
            )
        experiment = Experiment(args)
        decision = getattr(experiment, args.action)()
        if args.action in ("report", "all"):
            if decision == "reference_insufficient":
                return 2
            if decision != "pass":
                return 3
        return 0
    except (ExperimentError, OSError, ValueError, KeyError) as error:
        print(f"experiment failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
