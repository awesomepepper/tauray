"""Dataset manifest contracts and leakage-free scene splitting."""

from __future__ import annotations

import hashlib
import os
import random
from collections import Counter, OrderedDict
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .io import DATASET_SCHEMA, PipelineError, read_manifest, verify_file_record


SPLIT_NAMES = ("train", "validation", "test")
REUSE_MODES = ("off", "on")
DEFAULT_GEOMETRY_CACHE_SIZE = 1


@dataclass(frozen=True)
class DatasetFields:
    """Immutable, archive-scoped array projection for :class:`StereoDataset`.

    Field names may overlap between archive scopes. Item assembly deliberately
    retains the legacy ``static -> geometry -> sample`` overwrite order.
    """

    static: frozenset[str] = frozenset()
    geometry: frozenset[str] = frozenset()
    sample: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        for scope in ("static", "geometry", "sample"):
            raw = getattr(self, scope)
            if isinstance(raw, (str, bytes)):
                raise PipelineError(
                    f"DatasetFields.{scope} must be an iterable of field names, "
                    "not a string"
                )
            try:
                normalized = frozenset(raw)
            except TypeError as error:
                raise PipelineError(
                    f"DatasetFields.{scope} must be an iterable of field names"
                ) from error
            invalid = sorted(
                repr(name)
                for name in normalized
                if not isinstance(name, str) or not name
            )
            if invalid:
                raise PipelineError(
                    f"DatasetFields.{scope} contains invalid field names: "
                    f"{', '.join(invalid)}"
                )
            object.__setattr__(self, scope, normalized)


def _seed_from_text(seed: int, text: str) -> int:
    digest = hashlib.sha256(f"{seed}:{text}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little")


def split_scenes(
    scenes: Iterable[str],
    *,
    seed: int = 20260824,
    ratios: Mapping[str, float] | None = None,
) -> dict[str, str]:
    """Assign whole scenes to splits deterministically.

    Counts use largest-remainder allocation, so the result is reproducible and
    does not depend on frame or seed counts inside a scene.
    """

    unique = sorted(set(str(scene) for scene in scenes))
    if not unique:
        raise PipelineError("cannot split an empty scene set")
    weights = dict(ratios or {"train": 0.70, "validation": 0.15, "test": 0.15})
    if set(weights) != set(SPLIT_NAMES):
        raise PipelineError(f"split ratios must define exactly {SPLIT_NAMES}")
    if any(float(value) < 0 for value in weights.values()):
        raise PipelineError("split ratios cannot be negative")
    total = sum(float(weights[name]) for name in SPLIT_NAMES)
    if total <= 0:
        raise PipelineError("at least one split ratio must be positive")
    normalized = {name: float(weights[name]) / total for name in SPLIT_NAMES}
    exact = {name: len(unique) * normalized[name] for name in SPLIT_NAMES}
    counts = {name: int(exact[name]) for name in SPLIT_NAMES}
    remainder = len(unique) - sum(counts.values())
    order = sorted(
        SPLIT_NAMES,
        key=lambda name: (exact[name] - counts[name], normalized[name], name),
        reverse=True,
    )
    for name in order[:remainder]:
        counts[name] += 1
    if counts["train"] == 0:
        donor = max(SPLIT_NAMES[1:], key=lambda name: counts[name])
        if counts[donor] > 0:
            counts[donor] -= 1
            counts["train"] = 1

    shuffled = list(unique)
    random.Random(_seed_from_text(seed, "scene-split")).shuffle(shuffled)
    assignment: dict[str, str] = {}
    offset = 0
    for split in SPLIT_NAMES:
        for scene in shuffled[offset : offset + counts[split]]:
            assignment[scene] = split
        offset += counts[split]
    if len(assignment) != len(unique):
        raise AssertionError("scene split allocation lost scenes")
    return assignment


def validate_sample_records(
    samples: Sequence[Mapping[str, Any]],
    *,
    required_reuse_modes: Sequence[str] = REUSE_MODES,
    view_contract: str = "stereo-pair",
) -> None:
    if view_contract == "single-view":
        ids: set[str] = set()
        scene_splits: dict[str, str] = {}
        for sample in samples:
            sample_id = str(sample.get("id", ""))
            scene = str(sample.get("scene", ""))
            split = sample.get("split")
            if not sample_id or sample_id in ids or not scene or split not in SPLIT_NAMES:
                raise PipelineError("single-view samples require unique IDs, scenes and valid splits")
            ids.add(sample_id)
            if scene_splits.setdefault(scene, split) != split:
                raise PipelineError(f"scene leakage: {scene!r} occurs in multiple splits")
            if "reuse" in sample:
                raise PipelineError("single-view samples must not declare stereo reuse")
            if not isinstance(sample.get("sample_archive"), Mapping):
                raise PipelineError(f"single-view sample {sample_id!r} needs a sample_archive")
        return
    if view_contract != "stereo-pair":
        raise PipelineError(f"unsupported dataset view_contract: {view_contract!r}")
    required = tuple(str(mode) for mode in required_reuse_modes)
    if (
        not required
        or len(set(required)) != len(required)
        or any(mode not in REUSE_MODES for mode in required)
    ):
        raise PipelineError(
            "required reuse modes must be a non-empty unique subset of "
            f"{REUSE_MODES}"
        )
    ids: set[str] = set()
    scene_splits: dict[str, str] = {}
    reuse_by_key: dict[tuple[str, int, int], set[str]] = {}
    for sample in samples:
        sample_id = str(sample.get("id", ""))
        if not sample_id or sample_id in ids:
            raise PipelineError(f"missing or duplicate sample id: {sample_id!r}")
        ids.add(sample_id)
        scene = str(sample.get("scene", ""))
        split = str(sample.get("split", ""))
        if split not in SPLIT_NAMES:
            raise PipelineError(f"invalid split for {sample_id}: {split!r}")
        previous = scene_splits.setdefault(scene, split)
        if previous != split:
            raise PipelineError(
                f"scene leakage: {scene!r} appears in {previous!r} and {split!r}"
            )
        reuse = str(sample.get("reuse", ""))
        if reuse not in REUSE_MODES:
            raise PipelineError(f"invalid reuse mode for {sample_id}: {reuse!r}")
        key = (scene, int(sample.get("seed", -1)), int(sample.get("frame", -1)))
        reuse_by_key.setdefault(key, set()).add(reuse)
    incomplete = [key for key, modes in reuse_by_key.items() if modes != set(required)]
    if incomplete:
        preview = ", ".join(map(str, incomplete[:3]))
        raise PipelineError(
            f"reuse {list(required)} samples must be complete for every "
            "scene/seed/frame; "
            f"incomplete keys: {preview}"
        )


def verify_dataset_archives(
    manifest_path: str | Path,
    *,
    splits: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Verify every unique NPZ record used by the selected scene splits once."""

    source = Path(manifest_path).resolve()
    manifest = read_manifest(source, DATASET_SCHEMA)
    samples = manifest.get("samples")
    if not isinstance(samples, list):
        raise PipelineError("dataset manifest has no sample list")
    validate_sample_records(
        samples,
        required_reuse_modes=manifest.get("reuse_modes", REUSE_MODES),
        view_contract=manifest.get("view_contract", "stereo-pair"),
    )
    selected_splits = set(splits) if splits is not None else set(SPLIT_NAMES)
    unknown = selected_splits - set(SPLIT_NAMES)
    if unknown:
        raise PipelineError(f"unknown dataset splits for verification: {sorted(unknown)}")

    verified: dict[Path, tuple[int | None, str | None]] = {}
    selected_samples = 0
    for sample in samples:
        if str(sample.get("split")) not in selected_splits:
            continue
        selected_samples += 1
        for field in ("static_archive", "geometry_archive", "sample_archive"):
            record = sample.get(field)
            if record is None:
                continue
            if not isinstance(record, Mapping):
                raise PipelineError(
                    f"dataset sample {sample.get('id')!r} has invalid {field} record"
                )
            path = Path(str(record.get("path", "")))
            if not path.is_absolute():
                path = source.parent / path
            path = path.resolve()
            signature = (
                int(record["bytes"]) if "bytes" in record else None,
                str(record["sha256"]) if "sha256" in record else None,
            )
            previous = verified.get(path)
            if previous is not None:
                if previous != signature:
                    raise PipelineError(
                        f"dataset records disagree about archive identity: {path}"
                    )
                continue
            verified[path] = signature
            verify_file_record(record, source.parent)
    return {
        "status": "pass",
        "manifest": str(source),
        "splits": sorted(selected_splits),
        "samples": selected_samples,
        "unique_archives": len(verified),
    }


class StereoDataset:
    """Lazy NumPy dataset backed by per-sample and per-scene NPZ archives.

    Geometry archives are large and usually shared only by the reuse-off/on
    pair for one scene/seed/frame. Keep a small per-process LRU rather than one
    entry for every sample ever visited. A capacity of one retains immediate
    pair/repeated-sample reuse while bounding geometry memory per DataLoader
    worker. Set ``geometry_cache_size=0`` to disable geometry caching.
    """

    def __init__(
        self,
        manifest_path: str | Path,
        *,
        split: str,
        reuse: str | None = None,
        verify_hashes: bool = False,
        geometry_cache_size: int = DEFAULT_GEOMETRY_CACHE_SIZE,
        fields: DatasetFields | None = None,
    ) -> None:
        if split not in SPLIT_NAMES:
            raise PipelineError(f"unknown split {split!r}")
        if reuse is not None and reuse not in REUSE_MODES:
            raise PipelineError(f"unknown reuse mode {reuse!r}")
        if isinstance(geometry_cache_size, bool) or not isinstance(
            geometry_cache_size, Integral
        ):
            raise PipelineError("geometry_cache_size must be a non-negative integer")
        if geometry_cache_size < 0:
            raise PipelineError("geometry_cache_size must be a non-negative integer")
        if fields is not None and not isinstance(fields, DatasetFields):
            raise PipelineError("fields must be DatasetFields or None")
        self.manifest_path = Path(manifest_path).resolve()
        self.manifest = read_manifest(self.manifest_path, DATASET_SCHEMA)
        all_samples = self.manifest.get("samples")
        if not isinstance(all_samples, list):
            raise PipelineError("dataset manifest has no sample list")
        validate_sample_records(
            all_samples,
            required_reuse_modes=self.manifest.get("reuse_modes", REUSE_MODES),
            view_contract=self.manifest.get("view_contract", "stereo-pair"),
        )
        single_view = self.manifest.get("view_contract") == "single-view"
        if single_view and reuse is not None:
            raise PipelineError("single-view datasets have no stereo reuse filter")
        if single_view and fields is None:
            fields = DatasetFields(sample=frozenset({"color", "albedo", "normal", "target"}))
        self.samples = [
            dict(sample)
            for sample in all_samples
            if sample["split"] == split and (reuse is None or sample["reuse"] == reuse)
        ]
        self.verify_hashes = verify_hashes
        self.geometry_cache_size = int(geometry_cache_size)
        self.fields = fields
        self._verified: set[Path] = set()
        self._static_cache: dict[Path, dict[str, np.ndarray]] = {}
        self._geometry_cache: OrderedDict[Path, dict[str, np.ndarray]] = OrderedDict()
        self._cache_owner_pid = os.getpid()

    def __getstate__(self) -> dict[str, Any]:
        """Start spawned DataLoader workers with independent empty caches."""

        state = dict(self.__dict__)
        state["_verified"] = set()
        state["_static_cache"] = {}
        state["_geometry_cache"] = OrderedDict()
        state["_cache_owner_pid"] = -1
        return state

    def _ensure_process_local_caches(self) -> None:
        """Discard inherited cache state after a fork or process spawn."""

        process_id = os.getpid()
        if process_id == self._cache_owner_pid:
            return
        self._verified = set()
        self._static_cache = {}
        self._geometry_cache = OrderedDict()
        self._cache_owner_pid = process_id

    def __len__(self) -> int:
        return len(self.samples)

    def _archive_path(self, record: Mapping[str, Any]) -> Path:
        path = Path(str(record["path"]))
        if not path.is_absolute():
            path = self.manifest_path.parent / path
        path = path.resolve()
        if self.verify_hashes and path not in self._verified:
            verify_file_record(record, self.manifest_path.parent)
            self._verified.add(path)
        elif not path.is_file():
            raise PipelineError(f"dataset archive is missing: {path}")
        return path

    @staticmethod
    def _load_archive(
        path: Path,
        required_fields: frozenset[str] | None = None,
        *,
        scope: str = "dataset",
    ) -> dict[str, np.ndarray]:
        if required_fields is not None and not required_fields:
            return {}
        try:
            with np.load(path, allow_pickle=False) as archive:
                names = list(archive.files)
                if required_fields is not None:
                    missing = sorted(required_fields.difference(names))
                    if missing:
                        raise PipelineError(
                            f"{scope} archive {path} is missing required fields: "
                            f"{', '.join(missing)}"
                        )
                    names = [name for name in names if name in required_fields]
                return {name: archive[name] for name in names}
        except PipelineError:
            raise
        except (OSError, ValueError) as error:
            raise PipelineError(f"cannot load NPZ archive {path}: {error}") from error

    def _load_geometry_archive(
        self,
        path: Path,
        required_fields: frozenset[str] | None = None,
    ) -> dict[str, np.ndarray]:
        cached = self._geometry_cache.get(path)
        if cached is not None:
            self._geometry_cache.move_to_end(path)
            return cached

        if required_fields is None:
            arrays = self._load_archive(path)
        else:
            arrays = self._load_archive(
                path, required_fields, scope="geometry"
            )
        if self.geometry_cache_size > 0:
            self._geometry_cache[path] = arrays
            self._geometry_cache.move_to_end(path)
            while len(self._geometry_cache) > self.geometry_cache_size:
                self._geometry_cache.popitem(last=False)
        return arrays

    def __getitem__(self, index: int) -> dict[str, Any]:
        self._ensure_process_local_caches()
        record = self.samples[index]
        if self.fields is not None:
            return self._projected_item(record)

        static_path = self._archive_path(record["static_archive"])
        if static_path not in self._static_cache:
            self._static_cache[static_path] = self._load_archive(static_path)
        sample_path = self._archive_path(record["sample_archive"])
        arrays = dict(self._static_cache[static_path])
        if "geometry_archive" in record:
            geometry_path = self._archive_path(record["geometry_archive"])
            arrays.update(self._load_geometry_archive(geometry_path))
        arrays.update(self._load_archive(sample_path))
        arrays.update(
            {
                "sample_id": str(record["id"]),
                "scene": str(record["scene"]),
                "seed": int(record["seed"]),
                "frame": int(record["frame"]),
                "reuse": str(record.get("reuse", "none")),
            }
        )
        return arrays

    def _projected_item(self, record: Mapping[str, Any]) -> dict[str, Any]:
        """Load only the fields requested from each archive scope."""

        if self.fields is None:
            raise AssertionError("projected item requested without a field projection")

        arrays: dict[str, Any] = {}
        if self.fields.static:
            static_record = self._archive_record(record, "static_archive", "static")
            static_path = self._archive_path(static_record)
            if static_path not in self._static_cache:
                self._static_cache[static_path] = self._load_archive(
                    static_path, self.fields.static, scope="static"
                )
            arrays.update(self._static_cache[static_path])

        # An empty geometry projection is intentionally stronger than an absent
        # geometry archive: never resolve, verify, open, or cache that record.
        if self.fields.geometry:
            geometry_record = self._archive_record(
                record, "geometry_archive", "geometry"
            )
            geometry_path = self._archive_path(geometry_record)
            arrays.update(
                self._load_geometry_archive(geometry_path, self.fields.geometry)
            )

        if self.fields.sample:
            sample_record = self._archive_record(record, "sample_archive", "sample")
            sample_path = self._archive_path(sample_record)
            arrays.update(
                self._load_archive(
                    sample_path, self.fields.sample, scope="sample"
                )
            )

        arrays.update(
            {
                "sample_id": str(record["id"]),
                "scene": str(record["scene"]),
                "seed": int(record["seed"]),
                "frame": int(record["frame"]),
                "reuse": str(record.get("reuse", "none")),
            }
        )
        return arrays

    @staticmethod
    def _archive_record(
        sample: Mapping[str, Any], key: str, scope: str
    ) -> Mapping[str, Any]:
        record = sample.get(key)
        if not isinstance(record, Mapping):
            raise PipelineError(
                f"dataset sample {sample.get('id')!r} has no valid {scope} "
                f"archive for required fields"
            )
        return record

    def reuse_counts(self) -> dict[str, int]:
        return dict(Counter(str(sample.get("reuse", "none")) for sample in self.samples))


def stereo_collate(samples: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Collate arrays while retaining string metadata as lists."""

    if not samples:
        raise PipelineError("cannot collate an empty batch")
    result: dict[str, Any] = {}
    for key in samples[0]:
        values = [sample[key] for sample in samples]
        if isinstance(values[0], np.ndarray):
            result[key] = np.stack(values, axis=0)
        else:
            result[key] = values
    return result


def stereo_collate_torch(samples: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Collate arrays into tensors while retaining metadata as lists.

    Constructing tensors inside a DataLoader worker lets PyTorch transfer their
    storage through its multiprocessing shared-memory path on platforms where
    returning NumPy batches would otherwise require pickling their full bytes.
    Array dtype and values are preserved; no model normalization happens here.
    """

    if not samples:
        raise PipelineError("cannot collate an empty batch")
    try:
        import torch
    except ImportError as error:
        raise PipelineError("stereo_collate_torch requires PyTorch") from error

    result: dict[str, Any] = {}
    for key in samples[0]:
        values = [sample[key] for sample in samples]
        if isinstance(values[0], np.ndarray):
            result[key] = torch.stack([torch.from_numpy(value) for value in values])
        else:
            result[key] = values
    return result


__all__ = [
    "DEFAULT_GEOMETRY_CACHE_SIZE",
    "DatasetFields",
    "REUSE_MODES",
    "SPLIT_NAMES",
    "StereoDataset",
    "split_scenes",
    "stereo_collate",
    "stereo_collate_torch",
    "verify_dataset_archives",
    "validate_sample_records",
]
