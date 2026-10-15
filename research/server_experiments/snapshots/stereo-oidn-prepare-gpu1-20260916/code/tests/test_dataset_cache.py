from __future__ import annotations

import pickle
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from stereo_oidn.dataset import (
    DEFAULT_GEOMETRY_CACHE_SIZE,
    StereoDataset,
)
from stereo_oidn.io import DATASET_SCHEMA, PipelineError, file_record, write_manifest


def _dataset_manifest(
    root: Path,
    *,
    pair_count: int = 3,
) -> tuple[Path, list[Path]]:
    static = root / "static.npz"
    np.savez(static, target=np.arange(24, dtype=np.float32).reshape(2, 3, 2, 2))
    static_record = file_record(static, relative_to=root)

    geometry_paths: list[Path] = []
    samples: list[dict[str, Any]] = []
    for frame in range(pair_count):
        geometry = root / f"geometry-{frame}.npz"
        np.savez(
            geometry,
            geometry_marker=np.asarray([frame], dtype=np.float32),
            target_to_source_mask=np.full(
                (2, 1, 2, 2), frame + 1, dtype=np.float32
            ),
        )
        geometry_paths.append(geometry.resolve())
        geometry_record = file_record(geometry, relative_to=root)
        for reuse_index, reuse in enumerate(("off", "on")):
            sample = root / f"sample-{frame}-{reuse}.npz"
            np.savez(
                sample,
                color=np.full(
                    (2, 3, 2, 2), frame * 10 + reuse_index, dtype=np.float32
                ),
            )
            samples.append(
                {
                    "id": f"scene__s7__f{frame}__reuse-{reuse}",
                    "scene": "scene",
                    "seed": 7,
                    "frame": frame,
                    "reuse": reuse,
                    "split": "train",
                    "static_archive": static_record,
                    "geometry_archive": geometry_record,
                    "sample_archive": file_record(sample, relative_to=root),
                }
            )

    manifest = root / "dataset_manifest.json"
    write_manifest(manifest, {"schema": DATASET_SCHEMA, "samples": samples})
    return manifest, geometry_paths


def _assert_samples_equal(left: dict[str, Any], right: dict[str, Any]) -> None:
    assert left.keys() == right.keys()
    for key in left:
        if isinstance(left[key], np.ndarray):
            np.testing.assert_array_equal(left[key], right[key])
        else:
            assert left[key] == right[key]


def test_geometry_cache_defaults_to_one_and_reuses_a_pair(tmp_path: Path) -> None:
    manifest, geometry_paths = _dataset_manifest(tmp_path)
    dataset = StereoDataset(manifest, split="train")
    assert dataset.geometry_cache_size == DEFAULT_GEOMETRY_CACHE_SIZE == 1

    original_load = dataset._load_archive
    geometry_loads: Counter[Path] = Counter()

    def tracked_load(path: Path) -> dict[str, np.ndarray]:
        if path in geometry_paths:
            geometry_loads[path] += 1
        return original_load(path)

    dataset._load_archive = tracked_load  # type: ignore[method-assign]
    assert dataset[0]["reuse"] == "off"
    assert dataset[1]["reuse"] == "on"
    assert geometry_loads == Counter({geometry_paths[0]: 1})
    assert list(dataset._geometry_cache) == [geometry_paths[0]]


def test_geometry_cache_lru_capacity_and_eviction(tmp_path: Path) -> None:
    manifest, geometry_paths = _dataset_manifest(tmp_path)
    dataset = StereoDataset(
        manifest,
        split="train",
        reuse="off",
        geometry_cache_size=2,
    )
    original_load = dataset._load_archive
    geometry_loads: Counter[Path] = Counter()

    def tracked_load(path: Path) -> dict[str, np.ndarray]:
        if path in geometry_paths:
            geometry_loads[path] += 1
        return original_load(path)

    dataset._load_archive = tracked_load  # type: ignore[method-assign]
    assert dataset[0]["geometry_marker"].item() == 0
    assert dataset[1]["geometry_marker"].item() == 1
    assert dataset[0]["geometry_marker"].item() == 0
    assert list(dataset._geometry_cache) == [geometry_paths[1], geometry_paths[0]]

    assert dataset[2]["geometry_marker"].item() == 2
    assert list(dataset._geometry_cache) == [geometry_paths[0], geometry_paths[2]]
    assert len(dataset._geometry_cache) == 2

    assert dataset[1]["geometry_marker"].item() == 1
    assert list(dataset._geometry_cache) == [geometry_paths[2], geometry_paths[1]]
    assert geometry_loads == Counter(
        {
            geometry_paths[0]: 1,
            geometry_paths[1]: 2,
            geometry_paths[2]: 1,
        }
    )


def test_geometry_cache_does_not_change_sample_values(tmp_path: Path) -> None:
    manifest, _ = _dataset_manifest(tmp_path)
    cached = StereoDataset(manifest, split="train", geometry_cache_size=2)
    uncached = StereoDataset(manifest, split="train", geometry_cache_size=0)

    for index in range(len(cached)):
        _assert_samples_equal(cached[index], uncached[index])
    assert not uncached._geometry_cache
    assert len(cached._geometry_cache) <= 2


def test_geometry_cache_pickle_starts_worker_local_and_empty(tmp_path: Path) -> None:
    manifest, geometry_paths = _dataset_manifest(tmp_path)
    dataset = StereoDataset(
        manifest,
        split="train",
        reuse="off",
        geometry_cache_size=2,
        verify_hashes=True,
    )
    expected = dataset[0]
    assert list(dataset._geometry_cache) == [geometry_paths[0]]
    assert dataset._static_cache
    assert dataset._verified

    worker_dataset = pickle.loads(pickle.dumps(dataset))
    assert worker_dataset.geometry_cache_size == 2
    assert not worker_dataset._geometry_cache
    assert not worker_dataset._static_cache
    assert not worker_dataset._verified
    _assert_samples_equal(worker_dataset[0], expected)
    assert list(worker_dataset._geometry_cache) == [geometry_paths[0]]


def test_geometry_cache_discards_state_inherited_by_fork(tmp_path: Path) -> None:
    manifest, geometry_paths = _dataset_manifest(tmp_path)
    dataset = StereoDataset(
        manifest,
        split="train",
        reuse="off",
        geometry_cache_size=2,
        verify_hashes=True,
    )
    dataset[0]
    assert list(dataset._geometry_cache) == [geometry_paths[0]]
    assert dataset._static_cache
    assert dataset._verified

    # A fork preserves Python objects but changes the process ID. Simulate the
    # child-side first access and verify that no parent cache state survives.
    dataset._cache_owner_pid = -1
    assert dataset[1]["geometry_marker"].item() == 1
    assert list(dataset._geometry_cache) == [geometry_paths[1]]
    assert geometry_paths[0] not in dataset._verified


@pytest.mark.parametrize("capacity", [-1, 1.5, True])
def test_geometry_cache_rejects_invalid_capacity(
    tmp_path: Path, capacity: object
) -> None:
    manifest, _ = _dataset_manifest(tmp_path, pair_count=1)
    with pytest.raises(PipelineError, match="non-negative integer"):
        StereoDataset(
            manifest,
            split="train",
            geometry_cache_size=capacity,  # type: ignore[arg-type]
        )
