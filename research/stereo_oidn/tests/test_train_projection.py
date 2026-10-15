from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from stereo_oidn import (
    MODEL_IDS,
    centered_route_mode,
    centered_trunk_split_scale,
    model_components,
)
from stereo_oidn.dataset import DatasetFields, stereo_collate, stereo_collate_torch
from stereo_oidn.io import (
    DATASET_SCHEMA,
    TRAIN_SCHEMA,
    PipelineError,
    file_record,
    load_checkpoint,
    read_manifest,
    write_manifest,
)
from stereo_oidn.oidn_weights import OFFICIAL_WEIGHT_REGISTRY_ID
from stereo_oidn.train import (
    AUX_GEOMETRY_FIELDS,
    BUNDLE_GEOMETRY_FIELDS,
    DEFAULT_INPUT_CONTRACT,
    TRAIN_GEOMETRY_FIELDS,
    _distributed_environment,
    _distributed_mean_logs,
    _distributed_training_contract,
    _fusion_contract,
    _loss_components,
    _objective,
    _require_resume_distributed_contract,
    _require_resume_dataset_projection,
    _training_loader_options,
    batch_to_torch,
    build_model,
    regularize_geometry,
    training_dataset_fields,
    training_cross_eye_modes,
    training_geometry_fields,
    train_model,
    validate_dataset_for_model,
)


def _expected_geometry_fields(model_id: str) -> set[str]:
    fields = {
        "target_to_source_grid",
        "target_to_source_mask",
        "stereo_safe_mask",
    }
    if model_components(model_id):
        fields.add("risk_mask")
    route_mode = centered_route_mode(model_id)
    if route_mode == "exact":
        fields.update(
            {
                "eye_to_center_grid",
                "eye_to_center_mask",
                "center_to_eye_grid",
                "center_to_eye_mask",
            }
        )
    elif route_mode == "splat":
        fields.update(
            {
                "eye_to_center_splat",
                "eye_to_center_splat_mask",
                "center_to_eye_grid",
                "center_to_eye_mask",
                "depth",
            }
        )
    return fields


EXPECTED_GEOMETRY_FIELDS = {
    model_id: _expected_geometry_fields(model_id) for model_id in MODEL_IDS
    if model_id != 'centered-trunk-h4-h2-scf-splat'
}


def test_scf_requires_separate_geometry_loader():
    with pytest.raises(PipelineError, match='SCFGeometry'):
        training_geometry_fields('centered-trunk-h4-h2-scf-splat')


@pytest.mark.parametrize("model_id", sorted(EXPECTED_GEOMETRY_FIELDS))
def test_training_geometry_field_closure_is_minimal(model_id: str) -> None:
    expected = frozenset(EXPECTED_GEOMETRY_FIELDS[model_id])
    assert training_geometry_fields(model_id) == expected
    assert TRAIN_GEOMETRY_FIELDS[model_id] == expected


def test_training_geometry_field_closure_rejects_unknown_model() -> None:
    with pytest.raises(PipelineError, match="unknown training model id"):
        training_geometry_fields("unknown")


def test_training_cross_eye_modes_are_explicit_and_source_only_is_rejected() -> None:
    assert training_cross_eye_modes("decision", None) == {
        "decision": "stereo"
    }
    assert training_cross_eye_modes(
        "decision-adapter-h4-centered-h8-h16-splat",
        {
            "decision": "target-only",
            "adapter": "target-only",
            "centered": "target-only",
        },
    ) == {
        "decision": "target-only",
        "adapter": "target-only",
        "centered": "target-only",
    }
    with pytest.raises(PipelineError, match="inference-only"):
        training_cross_eye_modes(
            "centered-h8-h16-splat", {"centered": "source-only"}
        )
    with pytest.raises(PipelineError, match="inactive components"):
        training_cross_eye_modes(
            "decision", {"adapter": "target-only"}
        )


def test_single_path_model_config_remains_resume_compatible() -> None:
    expected = {
        "mono": None,
        "decision": None,
        "adapter-h4": None,
        "centered-h8-h16-splat": "splat",
        "centered-h8-h16-exact": "exact",
    }
    for model_id, route_mode in expected.items():
        _, config = build_model(model_id)
        assert config == {"model_id": model_id, "route_mode": route_mode}

    _, composed = build_model("decision-adapter-h4")
    assert composed["components"] == ["adapter", "decision"]
    assert composed["composition_semantics"] == (
        "immutable-mono-parallel-residuals"
    )


@pytest.mark.parametrize(
    ("model_id", "split_scale", "center_scales", "local_scales"),
    (
        ("centered-trunk-h4-splat", 4, [4, 8, 16], [1, 2]),
        ("centered-trunk-h2-splat", 2, [2, 4, 8, 16], [1]),
    ),
)
def test_centered_trunk_model_config_binds_split_identity(
    model_id: str,
    split_scale: int,
    center_scales: list[int],
    local_scales: list[int],
) -> None:
    _, config = build_model(model_id)
    assert centered_trunk_split_scale(model_id) == split_scale
    assert config == {
        "model_id": model_id,
        "route_mode": "splat",
        "architecture": "centered-trunk-v1",
        "split_scale": split_scale,
        "routing_scales": [split_scale],
        "center_trunk_scales": center_scales,
        "local_skip_scales": local_scales,
        "fallback": "shared-shallow-local-projection",
    }
    fusion = _fusion_contract(model_id, config)
    assert fusion["split_scale"] == split_scale
    assert fusion["routing_scales"] == [split_scale]
    assert fusion["center_trunk_scales"] == center_scales
    assert fusion["local_skip_scales"] == local_scales
    assert fusion["configuration"] == config
    assert len(fusion["configuration_sha256"]) == 64


def test_fast_centered_trunk_config_binds_performance_identity() -> None:
    model_id = "centered-trunk-h4-fast-splat"
    _, config = build_model(model_id)
    assert centered_trunk_split_scale(model_id) == 4
    assert config == {
        "model_id": model_id,
        "route_mode": "splat",
        "architecture": "centered-trunk-fast-v1",
        "split_scale": 4,
        "routing_scales": [4],
        "center_trunk_scales": [4, 8, 16],
        "local_skip_scales": [1, 2],
        "fallback": "shared-shallow-local-projection-64ch-statistical-gate",
        "performance_variant": "oidn-cuda-inspired-low-width-fusion",
    }
    fusion = _fusion_contract(model_id, config)
    assert fusion["split_scale"] == 4
    assert fusion["routing_scales"] == [4]
    assert fusion["center_trunk_scales"] == [4, 8, 16]
    assert fusion["local_skip_scales"] == [1, 2]
    assert fusion["configuration"] == config
    assert len(fusion["configuration_sha256"]) == 64


def test_h4_h2_compact_config_binds_centering_branching_and_transfer() -> None:
    model_id = "centered-trunk-h4-h2-compact-splat"
    _, config = build_model(model_id)
    assert centered_trunk_split_scale(model_id) == 2
    assert config["architecture"] == "centered-trunk-h4-h2-compact-v1"
    assert config["split_scale"] == 2
    assert config["centering_scale"] == 4
    assert config["branching_scale"] == 2
    assert config["routing_scales"] == [4]
    assert config["center_trunk_scales"] == [2, 4, 8, 16]
    assert config["local_skip_scales"] == [1, 2]
    assert config["transfer_scale"] == 2
    assert config["transfer_channels"] == 16
    fusion = _fusion_contract(model_id, config)
    for name in (
        "centering_scale",
        "branching_scale",
        "transfer_scale",
        "transfer_channels",
        "transfer",
        "gate",
    ):
        assert fusion[name] == config[name]
    assert fusion["routing_scales"] == [4]
    assert fusion["configuration"] == config
    assert len(fusion["configuration_sha256"]) == 64


def test_h4_h2_config_disables_transfer_compression() -> None:
    model_id = "centered-trunk-h4-h2-splat"
    model, config = build_model(model_id)
    assert centered_trunk_split_scale(model_id) == 2
    assert model.transfer_channels == 64
    assert model.transfer_compressed is False
    assert config == {
        "model_id": model_id,
        "route_mode": "splat",
        "architecture": "centered-trunk-h4-h2-v1",
        "split_scale": 2,
        "centering_scale": 4,
        "branching_scale": 2,
        "routing_scales": [4],
        "center_trunk_scales": [2, 4, 8, 16],
        "local_skip_scales": [1, 2],
        "transfer_scale": 2,
        "transfer_channels": 64,
        "transfer": "center-h2-full-feature",
        "fallback": "shared-pool1-plus-center-1x1",
        "gate": "h4-rezero-suppressor-nearest-h2-geometry-veto",
        "transfer_compressed": False,
    }
    fusion = _fusion_contract(model_id, config)
    assert fusion["transfer_channels"] == 64
    assert fusion["transfer_compressed"] is False
    assert fusion["configuration"] == config


def test_training_loader_persists_only_real_worker_processes() -> None:
    single_process = _training_loader_options(
        batch_size=2, workers=0, pin_memory=False
    )
    workers = _training_loader_options(batch_size=2, workers=4, pin_memory=True)
    assert "persistent_workers" not in single_process
    assert workers["persistent_workers"] is True
    assert workers["num_workers"] == 4
    assert workers["pin_memory"] is True


def test_distributed_environment_parses_torchrun_contract() -> None:
    assert _distributed_environment({}) == {
        "enabled": False,
        "world_size": 1,
        "rank": 0,
        "local_rank": 0,
        "local_world_size": 1,
    }
    assert _distributed_environment(
        {
            "WORLD_SIZE": "2",
            "RANK": "1",
            "LOCAL_RANK": "1",
            "LOCAL_WORLD_SIZE": "2",
        }
    ) == {
        "enabled": True,
        "world_size": 2,
        "rank": 1,
        "local_rank": 1,
        "local_world_size": 2,
    }
    with pytest.raises(PipelineError, match="WORLD_SIZE must be an integer"):
        _distributed_environment({"WORLD_SIZE": "two"})
    with pytest.raises(PipelineError, match="outside WORLD_SIZE"):
        _distributed_environment({"WORLD_SIZE": "2", "RANK": "2"})


def test_distributed_training_contract_records_effective_batch() -> None:
    contract = _distributed_training_contract(
        {
            "enabled": True,
            "world_size": 2,
            "rank": 0,
            "local_rank": 0,
            "local_world_size": 2,
        },
        batch_size=1,
        backend="nccl",
    )
    assert contract == {
        "enabled": True,
        "backend": "nccl",
        "world_size": 2,
        "local_world_size": 2,
        "per_rank_batch_size": 1,
        "gradient_accumulation_steps": 1,
        "global_batch_size": 2,
        "sampler": "torch.utils.data.DistributedSampler",
        "gradient_reduction": "mean",
        "checkpoint_writer_rank": 0,
        "epoch_seed_formula": "training_seed + epoch * world_size + rank",
    }
    _require_resume_distributed_contract(
        {"distributed": copy.deepcopy(contract)}, contract
    )
    _require_resume_distributed_contract({}, contract)
    changed = copy.deepcopy(contract)
    changed["world_size"] = 4
    with pytest.raises(PipelineError, match="world_size"):
        _require_resume_distributed_contract(
            {"distributed": changed}, contract
        )

    single_accumulated = _distributed_training_contract(
        {
            "enabled": False,
            "world_size": 1,
            "rank": 0,
            "local_rank": 0,
            "local_world_size": 1,
        },
        batch_size=1,
        backend=None,
        gradient_accumulation_steps=2,
    )
    assert single_accumulated["per_rank_batch_size"] == 1
    assert single_accumulated["gradient_accumulation_steps"] == 2
    assert single_accumulated["global_batch_size"] == 2
    assert single_accumulated["sampler"] == "single-process"

    legacy = copy.deepcopy(contract)
    legacy.pop("gradient_accumulation_steps")
    _require_resume_distributed_contract(
        {"distributed": legacy}, contract
    )
    changed_accumulation = copy.deepcopy(contract)
    changed_accumulation["gradient_accumulation_steps"] = 2
    changed_accumulation["global_batch_size"] = 4
    with pytest.raises(PipelineError, match="gradient_accumulation_steps"):
        _require_resume_distributed_contract(
            {"distributed": changed_accumulation}, contract
        )


def test_distributed_mean_logs_reduces_sums_and_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")

    def add_remote_rank(payload):
        # Sorted metric order is fallback, total; final slot is the batch count.
        payload.add_(
            torch.tensor([5.0, 7.0, 1.0], dtype=torch.float64)
        )

    monkeypatch.setattr(torch.distributed, "all_reduce", add_remote_rank)
    result = _distributed_mean_logs(
        [{"total": 1.0, "fallback": 3.0}],
        torch=torch,
        device=torch.device("cpu"),
        enabled=True,
    )
    assert result == {"fallback": 4.0, "total": 4.0}


def test_resume_requires_an_exact_recorded_dataset_projection() -> None:
    projection = {
        "static": ["target"],
        "geometry": ["stereo_safe_mask"],
        "sample": ["albedo", "color", "normal"],
        "batch_geometry": ["stereo_safe_mask"],
    }
    _require_resume_dataset_projection(
        {"dataset_projection": dict(projection)}, projection
    )
    with pytest.raises(PipelineError, match="missing or does not match"):
        _require_resume_dataset_projection({}, projection)
    changed = dict(projection)
    changed["geometry"] = []
    with pytest.raises(PipelineError, match="missing or does not match"):
        _require_resume_dataset_projection(
            {"dataset_projection": changed}, projection
        )


def _exact_preflight_dataset(tmp_path: Path) -> tuple[Path, Path]:
    geometry = tmp_path / "geometry.npz"
    np.savez(
        geometry,
        eye_to_center_grid=np.zeros((2, 2, 2, 2), np.float32),
        eye_to_center_mask=np.ones((2, 1, 2, 2), np.float32),
        center_to_eye_grid=np.zeros((2, 2, 2, 2), np.float32),
        center_to_eye_mask=np.ones((2, 1, 2, 2), np.float32),
    )
    static = tmp_path / "static.npz"
    sample = tmp_path / "sample.npz"
    np.savez(static, target=np.zeros((2, 3, 2, 2), np.float32))
    np.savez(sample, color=np.zeros((2, 3, 2, 2), np.float32))
    records = []
    for reuse in ("off", "on"):
        records.append(
            {
                "id": f"scene__s1__f0__reuse-{reuse}",
                "scene": "scene",
                "seed": 1,
                "frame": 0,
                "reuse": reuse,
                "split": "train",
                "geometry_archive": file_record(geometry, relative_to=tmp_path),
                "static_archive": file_record(static, relative_to=tmp_path),
                "sample_archive": file_record(sample, relative_to=tmp_path),
            }
        )
    manifest = tmp_path / "dataset.json"
    write_manifest(
        manifest,
        {
            "schema": DATASET_SCHEMA,
            "geometry_contract": {
                "exact_center_available": {
                    "all": True,
                    "per_scene": {"scene": True},
                }
            },
            "samples": records,
        },
    )
    return manifest, geometry


def test_centered_preflight_default_authenticates_geometry_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import stereo_oidn.train as training_module

    manifest, _ = _exact_preflight_dataset(tmp_path)
    original = training_module.verify_file_record
    calls = []

    def recording_verify(*args, **kwargs):
        calls.append(args[0])
        return original(*args, **kwargs)

    monkeypatch.setattr(training_module, "verify_file_record", recording_verify)
    validate_dataset_for_model(
        manifest, "centered-h8-h16-exact", splits=("train",)
    )
    assert calls


def test_authenticated_centered_preflight_skips_digest_but_checks_members(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import stereo_oidn.train as training_module

    manifest, geometry = _exact_preflight_dataset(tmp_path)

    def forbidden_verify(*args, **kwargs):
        raise AssertionError("authenticated preflight repeated archive verification")

    monkeypatch.setattr(training_module, "verify_file_record", forbidden_verify)
    validate_dataset_for_model(
        manifest,
        "centered-h8-h16-exact",
        splits=("train",),
        archives_authenticated=True,
    )
    np.savez(
        geometry,
        eye_to_center_grid=np.zeros((2, 2, 2, 2), np.float32),
        eye_to_center_mask=np.ones((2, 1, 2, 2), np.float32),
    )
    with pytest.raises(PipelineError, match="missing maps"):
        validate_dataset_for_model(
            manifest,
            "centered-h8-h16-exact",
            splits=("train",),
            archives_authenticated=True,
        )


def test_synchronous_training_projection_uses_three_archive_contract(
    tmp_path: Path,
) -> None:
    manifest = {
        "samples": [
            {
                "split": "train",
                "geometry_archive": {"path": "geometry.npz"},
            }
        ]
    }
    fields = training_dataset_fields(tmp_path / "dataset.json", manifest, "mono")
    assert fields == DatasetFields(
        static=frozenset({"target"}),
        geometry=frozenset(EXPECTED_GEOMETRY_FIELDS["mono"]),
        sample=frozenset({"color", "albedo", "normal"}),
    )


def test_legacy_training_projection_preserves_available_static_geometry(
    tmp_path: Path,
) -> None:
    static = tmp_path / "static.npz"
    sample = tmp_path / "sample.npz"
    np.savez(
        static,
        target=np.zeros((2, 3, 2, 2), np.float32),
        albedo=np.zeros((2, 3, 2, 2), np.float32),
        normal=np.zeros((2, 3, 2, 2), np.float32),
        target_to_source_grid=np.zeros((2, 2, 2, 2), np.float32),
        target_to_source_mask=np.ones((2, 1, 2, 2), np.float32),
        unused=np.ones((2, 7, 2, 2), np.float32),
    )
    np.savez(
        sample,
        color=np.zeros((2, 3, 2, 2), np.float32),
        unused_sample=np.ones((2, 9, 2, 2), np.float32),
    )
    manifest = {
        "samples": [
            {
                "split": "train",
                "static_archive": {"path": static.name},
                "sample_archive": {"path": sample.name},
            }
        ]
    }
    fields = training_dataset_fields(tmp_path / "dataset.json", manifest, "mono")
    assert fields == DatasetFields(
        static=frozenset(
            {
                "target",
                "albedo",
                "normal",
                "target_to_source_grid",
                "target_to_source_mask",
            }
        ),
        geometry=frozenset(),
        sample=frozenset({"color"}),
    )


def _identity_grid(height: int, width: int) -> np.ndarray:
    y = (np.arange(height, dtype=np.float32) + 0.5) * (2.0 / height) - 1.0
    x = (np.arange(width, dtype=np.float32) + 0.5) * (2.0 / width) - 1.0
    yy, xx = np.meshgrid(y, x, indexing="ij")
    return np.stack((xx, yy), axis=-1).astype(np.float32)


def _full_batch(height: int = 16, width: int = 16) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(20260825)
    grid = np.stack((_identity_grid(height, width),) * 2)[None]
    mask = np.ones((1, 2, 1, height, width), np.float32)
    batch: dict[str, np.ndarray] = {
        "color": rng.random((1, 2, 3, height, width), dtype=np.float32),
        "albedo": rng.random((1, 2, 3, height, width), dtype=np.float32),
        "normal": rng.uniform(
            -1.0, 1.0, (1, 2, 3, height, width)
        ).astype(np.float32),
        "target": rng.random((1, 2, 3, height, width), dtype=np.float32),
        "target_to_source_grid": grid.copy(),
        "target_to_source_mask": mask.copy(),
        "eye_to_center_grid": grid.copy(),
        "eye_to_center_mask": mask.copy(),
        "center_to_eye_grid": grid.copy(),
        "center_to_eye_mask": mask.copy(),
        "eye_to_center_splat": grid.copy(),
        "eye_to_center_splat_mask": mask.copy(),
        "depth": np.broadcast_to(
            np.linspace(0.5, 2.0, height * width, dtype=np.float32).reshape(
                1, 1, 1, height, width
            ),
            (1, 2, 1, height, width),
        ).copy(),
        "gate_features": rng.random(
            (1, 2, 2, height, width), dtype=np.float32
        ),
        "stereo_safe_mask": mask.copy(),
        "risk_mask": np.zeros_like(mask),
        "target_to_source_tap_weights": rng.random(
            (1, 2, 4, height, width), dtype=np.float32
        ),
        "target_to_source_tap_validity": np.ones(
            (1, 2, 4, height, width), np.float32
        ),
        "target_to_source_coverage": mask.copy(),
        "target_to_source_confidence": mask.copy(),
    }
    return batch


def _assert_geometry_equal(first: object, second: object, fields: set[str]) -> None:
    torch = pytest.importorskip("torch")
    for name in fields:
        assert torch.equal(getattr(first, name), getattr(second, name)), name


def test_torch_collate_and_batch_conversion_are_bitwise_numpy_equivalent() -> None:
    torch = pytest.importorskip("torch")
    unbatched = []
    for sample_index in range(2):
        sample = {
            name: value[0].copy() + (sample_index if name == "color" else 0)
            for name, value in _full_batch().items()
        }
        sample.update(
            {
                "sample_id": f"sample-{sample_index}",
                "scene": "scene",
                "seed": sample_index,
                "frame": 0,
                "reuse": "off" if sample_index == 0 else "on",
            }
        )
        unbatched.append(sample)

    numpy_batch = stereo_collate(unbatched)
    torch_batch = stereo_collate_torch(unbatched)
    for name, numpy_value in numpy_batch.items():
        torch_value = torch_batch[name]
        if isinstance(numpy_value, np.ndarray):
            assert torch.is_tensor(torch_value)
            assert np.array_equal(numpy_value, torch_value.numpy())
        else:
            assert numpy_value == torch_value

    selected = training_geometry_fields("mono")
    numpy_value, numpy_target, numpy_geometry = batch_to_torch(
        numpy_batch,
        torch.device("cpu"),
        geometry_fields=selected,
    )
    torch_value, torch_target, torch_geometry = batch_to_torch(
        torch_batch,
        torch.device("cpu"),
        geometry_fields=selected,
    )
    assert torch.equal(numpy_value, torch_value)
    assert torch.equal(numpy_target, torch_target)
    _assert_geometry_equal(numpy_geometry, torch_geometry, set(selected))
    assert torch_geometry.gate_features is None
    assert torch_geometry.risk_mask is None
    assert not hasattr(torch_geometry, "target_to_source_tap_weights")


@pytest.mark.parametrize("model_id", sorted(EXPECTED_GEOMETRY_FIELDS))
def test_full_and_projected_batches_have_identical_training_math(model_id: str) -> None:
    torch = pytest.importorskip("torch")
    full_batch = _full_batch()
    selected = training_geometry_fields(model_id)
    projected_batch = {
        name: torch.from_numpy(value.copy())
        for name, value in full_batch.items()
        if name in {"color", "albedo", "normal", "target"} or name in selected
    }

    full_value, full_target, full_geometry = batch_to_torch(
        full_batch, torch.device("cpu")
    )
    projected_value, projected_target, projected_geometry = batch_to_torch(
        projected_batch,
        torch.device("cpu"),
        geometry_fields=selected,
    )
    assert torch.equal(full_value, projected_value)
    assert torch.equal(full_target, projected_target)
    _assert_geometry_equal(full_geometry, projected_geometry, set(selected))

    torch.manual_seed(404)
    full_geometry = regularize_geometry(
        full_geometry,
        dropout_probability=0.25,
        erosion_radius=1,
        torch=torch,
    )
    torch.manual_seed(404)
    projected_geometry = regularize_geometry(
        projected_geometry,
        dropout_probability=0.25,
        erosion_radius=1,
        torch=torch,
    )
    _assert_geometry_equal(full_geometry, projected_geometry, set(selected))

    torch.manual_seed(505)
    full_model, _ = build_model(model_id)
    projected_model = copy.deepcopy(full_model)
    full_model.train()
    projected_model.train()
    objective = _objective(
        {
            "loss_weights": {
                "residual_consistency": 0.05,
                "swap": 0.01,
                "fallback": 0.1,
                "gate": 0.001,
            }
        }
    )
    swap_training = model_id != "mono"
    full_prediction, full_components = _loss_components(
        objective,
        full_model,
        model_id,
        full_value,
        full_target,
        full_geometry,
        swap_training=swap_training,
        input_contract=DEFAULT_INPUT_CONTRACT,
    )
    projected_prediction, projected_components = _loss_components(
        objective,
        projected_model,
        model_id,
        projected_value,
        projected_target,
        projected_geometry,
        swap_training=swap_training,
        input_contract=DEFAULT_INPUT_CONTRACT,
    )
    assert torch.equal(full_prediction, projected_prediction)
    assert full_components.keys() == projected_components.keys()
    for name in full_components:
        assert torch.equal(full_components[name], projected_components[name]), name

    full_components["total"].backward()
    projected_components["total"].backward()
    for (full_name, full_parameter), (projected_name, projected_parameter) in zip(
        full_model.named_parameters(), projected_model.named_parameters(), strict=True
    ):
        assert full_name == projected_name
        if full_parameter.grad is None or projected_parameter.grad is None:
            assert full_parameter.grad is None and projected_parameter.grad is None
        else:
            assert torch.equal(full_parameter.grad, projected_parameter.grad), full_name


def test_batch_to_torch_rejects_unknown_geometry_allowlist() -> None:
    torch = pytest.importorskip("torch")
    with pytest.raises(PipelineError, match="unknown geometry fields"):
        batch_to_torch(
            _full_batch(),
            torch.device("cpu"),
            geometry_fields={"not_a_geometry_field"},
        )


def test_batch_to_torch_requires_active_training_geometry_fields() -> None:
    torch = pytest.importorskip("torch")
    batch = _full_batch()
    del batch["stereo_safe_mask"]
    with pytest.raises(
        PipelineError, match="missing required geometry fields: stereo_safe_mask"
    ):
        batch_to_torch(
            batch,
            torch.device("cpu"),
            geometry_fields=training_geometry_fields("mono"),
            require_geometry_fields=True,
        )


def test_declared_training_fields_are_known_batch_geometry_fields() -> None:
    known = set(BUNDLE_GEOMETRY_FIELDS) | set(AUX_GEOMETRY_FIELDS)
    for model_id, fields in TRAIN_GEOMETRY_FIELDS.items():
        assert set(fields) <= known, model_id


def test_checkpoint_and_train_manifest_record_sorted_dataset_projection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch")
    from torch import nn
    import stereo_oidn.train as training_module

    static = tmp_path / "static.npz"
    np.savez(
        static,
        target=np.ones((2, 3, 8, 8), np.float32),
        albedo=np.full((2, 3, 8, 8), 0.5, np.float32),
        normal=np.zeros((2, 3, 8, 8), np.float32),
    )
    records = []
    for reuse, color in (("off", 0.1), ("on", 0.2)):
        sample = tmp_path / f"sample-{reuse}.npz"
        np.savez(sample, color=np.full((2, 3, 8, 8), color, np.float32))
        records.append(
            {
                "id": f"scene__s1__f0__reuse-{reuse}",
                "scene": "scene",
                "seed": 1,
                "frame": 0,
                "reuse": reuse,
                "split": "train",
                "static_archive": file_record(static, relative_to=tmp_path),
                "sample_archive": file_record(sample, relative_to=tmp_path),
            }
        )
    dataset = tmp_path / "dataset.json"
    write_manifest(dataset, {"schema": DATASET_SCHEMA, "samples": records})

    class TinyMono(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layer = nn.Conv2d(9, 3, 1)

        def forward(self, features, *, return_debug=False):
            output = self.layer(features)
            return (output, {}) if return_debug else output

    monkeypatch.setattr(
        training_module, "build_model", lambda model_id: (TinyMono(), {"tiny": True})
    )
    archive_validation = {
        "source": {"registry_id": OFFICIAL_WEIGHT_REGISTRY_ID},
        "oidn": {"version": "test"},
        "archive": {"tensor_count": 32},
    }
    initialization = {**archive_validation, "application": {"target": "mono"}}
    monkeypatch.setattr(
        training_module,
        "apply_official_mono_weights",
        lambda model, path: initialization,
    )
    monkeypatch.setattr(
        training_module,
        "validate_official_initialization_record",
        lambda record, model_id=None: record,
    )
    monkeypatch.setattr(
        training_module,
        "validate_official_weight_archive",
        lambda path: archive_validation,
    )
    output = tmp_path / "run"
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            {
                "training": {
                    "model_id": "mono",
                    "dataset_manifest": str(dataset),
                    "output_root": str(output),
                    "device": "cpu",
                    "epochs": 1,
                    "max_steps": 1,
                    "batch_size": 1,
                    "workers": 0,
                    "official_initializer": {
                        "registry_id": OFFICIAL_WEIGHT_REGISTRY_ID,
                        "required": True,
                        "path": "unused.tza",
                    },
                    "cross_eye_dropout_probability": 0.0,
                    "mask_erosion_radius": 0,
                    "swap_training": False,
                }
            }
        ),
        encoding="utf-8",
    )
    checkpoint = train_model(config)
    _, checkpoint_metadata = load_checkpoint(checkpoint)
    train_manifest = read_manifest(output / "train_manifest.json", TRAIN_SCHEMA)
    expected = {
        "static": ["albedo", "normal", "target"],
        "geometry": [],
        "sample": ["color"],
        "batch_geometry": [],
    }
    assert checkpoint_metadata["dataset_projection"] == expected
    assert train_manifest["dataset_projection"] == expected
    assert checkpoint_metadata["initialization"] == initialization
    assert train_manifest["initialization"] == initialization
