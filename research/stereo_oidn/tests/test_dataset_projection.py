from __future__ import annotations

import pickle
from collections import Counter
from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from stereo_oidn.dataset import (
    DatasetFields,
    StereoDataset,
    stereo_collate,
    stereo_collate_torch,
)
from stereo_oidn.io import DATASET_SCHEMA, PipelineError, file_record, write_manifest


METADATA_FIELDS = {"sample_id", "scene", "seed", "frame", "reuse"}


def _dataset_manifest(
    root: Path,
    *,
    frame_count: int = 2,
    broken_geometry_record: bool = False,
) -> tuple[Path, list[Path]]:
    static = root / "static.npz"
    np.savez(
        static,
        target=np.full((2, 3, 2, 2), 10, dtype=np.float32),
        static_only=np.asarray([11], dtype=np.float32),
        shared=np.asarray([1], dtype=np.float32),
        unused_static=np.asarray([101], dtype=np.float32),
    )
    static_record = file_record(static, relative_to=root)

    geometry_paths: list[Path] = []
    samples: list[dict[str, Any]] = []
    for frame in range(frame_count):
        geometry = root / f"geometry-{frame}.npz"
        np.savez(
            geometry,
            grid=np.full((2, 2, 2, 2), frame + 20, dtype=np.float32),
            geometry_only=np.asarray([frame + 21], dtype=np.float32),
            shared=np.asarray([2], dtype=np.float32),
            unused_geometry=np.asarray([102], dtype=np.float32),
        )
        geometry_paths.append(geometry.resolve())
        if broken_geometry_record:
            geometry_record = {
                "path": f"missing-geometry-{frame}.npz",
                "bytes": 1,
                "sha256": "0" * 64,
            }
        else:
            geometry_record = file_record(geometry, relative_to=root)

        for reuse_index, reuse in enumerate(("off", "on")):
            sample = root / f"sample-{frame}-{reuse}.npz"
            np.savez(
                sample,
                color=np.full(
                    (2, 3, 2, 2), frame * 10 + reuse_index, dtype=np.float32
                ),
                sample_only=np.asarray([frame + 31], dtype=np.float32),
                shared=np.asarray([3], dtype=np.float32),
                unused_sample=np.asarray([103], dtype=np.float32),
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


def test_dataset_fields_are_normalized_and_immutable() -> None:
    fields = DatasetFields(
        static=["target", "shared"],
        geometry={"grid"},
        sample=("color",),
    )
    assert fields.static == frozenset({"target", "shared"})
    assert fields.geometry == frozenset({"grid"})
    assert fields.sample == frozenset({"color"})
    with pytest.raises(FrozenInstanceError):
        fields.sample = frozenset()  # type: ignore[misc]

    with pytest.raises(PipelineError, match="not a string"):
        DatasetFields(static="target")  # type: ignore[arg-type]
    with pytest.raises(PipelineError, match="invalid field names"):
        DatasetFields(sample={""})


def test_none_loads_all_fields_with_legacy_overwrite_order(tmp_path: Path) -> None:
    manifest, _ = _dataset_manifest(tmp_path, frame_count=1)
    item = StereoDataset(manifest, split="train", reuse="off", fields=None)[0]

    assert {
        "target",
        "static_only",
        "unused_static",
        "grid",
        "geometry_only",
        "unused_geometry",
        "color",
        "sample_only",
        "unused_sample",
        "shared",
    }.issubset(item)
    # The same array name in later archives retains the historical precedence.
    assert item["shared"].item() == 3


def test_projection_reads_only_requested_archive_members(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest, _ = _dataset_manifest(tmp_path, frame_count=1)
    fields = DatasetFields(
        static={"target", "shared"},
        geometry={"grid", "shared"},
        sample={"color", "shared"},
    )
    accessed: Counter[str] = Counter()
    original_getitem = np.lib.npyio.NpzFile.__getitem__

    def tracked_getitem(archive: Any, name: str) -> np.ndarray:
        accessed[name] += 1
        return original_getitem(archive, name)

    monkeypatch.setattr(np.lib.npyio.NpzFile, "__getitem__", tracked_getitem)
    item = StereoDataset(manifest, split="train", reuse="off", fields=fields)[0]

    assert set(item) == {"target", "grid", "color", "shared"} | METADATA_FIELDS
    assert item["shared"].item() == 3
    assert accessed == Counter(
        {"target": 1, "grid": 1, "color": 1, "shared": 3}
    )


@pytest.mark.parametrize(
    ("scope", "fields"),
    [
        ("static", DatasetFields(static={"missing_static"})),
        ("geometry", DatasetFields(geometry={"missing_geometry"})),
        ("sample", DatasetFields(sample={"missing_sample"})),
    ],
)
def test_missing_projected_field_names_archive_scope(
    tmp_path: Path, scope: str, fields: DatasetFields
) -> None:
    manifest, _ = _dataset_manifest(tmp_path, frame_count=1)
    dataset = StereoDataset(manifest, split="train", reuse="off", fields=fields)
    with pytest.raises(
        PipelineError, match=rf"{scope} archive .* missing required fields: missing_{scope}"
    ):
        dataset[0]


def test_empty_geometry_never_resolves_verifies_opens_or_caches_archive(
    tmp_path: Path,
) -> None:
    manifest, _ = _dataset_manifest(
        tmp_path, frame_count=1, broken_geometry_record=True
    )
    fields = DatasetFields(static={"target"}, geometry=set(), sample={"color"})
    dataset = StereoDataset(
        manifest,
        split="train",
        reuse="off",
        fields=fields,
        verify_hashes=True,
    )

    item = dataset[0]
    assert set(item) == {"target", "color"} | METADATA_FIELDS
    assert not dataset._geometry_cache
    verified_names = {path.name for path in dataset._verified}
    assert verified_names == {"static.npz", "sample-0-off.npz"}


def test_nonempty_geometry_requires_a_valid_archive_record(tmp_path: Path) -> None:
    manifest, _ = _dataset_manifest(tmp_path, frame_count=1)
    import json

    payload = json.loads(manifest.read_text(encoding="utf-8"))
    payload.pop("manifest_sha256")
    for sample in payload["samples"]:
        sample.pop("geometry_archive")
    write_manifest(manifest, payload)

    empty = StereoDataset(
        manifest,
        split="train",
        reuse="off",
        fields=DatasetFields(sample={"color"}),
    )
    assert "color" in empty[0]

    required = StereoDataset(
        manifest,
        split="train",
        reuse="off",
        fields=DatasetFields(geometry={"grid"}),
    )
    with pytest.raises(PipelineError, match="no valid geometry archive"):
        required[0]


def test_projected_geometry_keeps_lru_pickle_and_fork_contracts(
    tmp_path: Path,
) -> None:
    manifest, geometry_paths = _dataset_manifest(tmp_path)
    fields = DatasetFields(
        static={"target"}, geometry={"grid"}, sample={"color"}
    )
    dataset = StereoDataset(
        manifest,
        split="train",
        reuse="off",
        fields=fields,
        verify_hashes=True,
        geometry_cache_size=1,
    )

    first = dataset[0]
    assert set(dataset._geometry_cache[geometry_paths[0]]) == {"grid"}
    dataset[1]
    assert list(dataset._geometry_cache) == [geometry_paths[1]]

    worker = pickle.loads(pickle.dumps(dataset))
    assert worker.fields == fields
    assert not worker._static_cache
    assert not worker._geometry_cache
    assert not worker._verified
    np.testing.assert_array_equal(worker[0]["color"], first["color"])
    assert list(worker._geometry_cache) == [geometry_paths[0]]

    worker._cache_owner_pid = -1
    worker[1]
    assert list(worker._geometry_cache) == [geometry_paths[1]]
    assert geometry_paths[0] not in worker._verified


def test_torch_collate_is_bitwise_equal_and_preserves_metadata(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    manifest, _ = _dataset_manifest(tmp_path, frame_count=1)
    dataset = StereoDataset(
        manifest,
        split="train",
        fields=DatasetFields(static={"target"}, sample={"color"}),
    )
    samples = [dataset[0], dataset[1]]

    numpy_batch = stereo_collate(samples)
    tensor_batch = stereo_collate_torch(samples)
    for name in ("target", "color"):
        assert isinstance(tensor_batch[name], torch.Tensor)
        assert tensor_batch[name].dtype == torch.from_numpy(numpy_batch[name]).dtype
        assert np.array_equal(tensor_batch[name].numpy(), numpy_batch[name])
    for name in METADATA_FIELDS:
        assert tensor_batch[name] == numpy_batch[name]
