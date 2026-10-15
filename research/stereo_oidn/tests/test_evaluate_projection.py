from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from stereo_oidn import (
    FORMAL_MODEL_IDS,
    MODEL_IDS,
    centered_route_mode,
    centered_trunk_split_scale,
    model_components,
)
from stereo_oidn.dataset import DatasetFields, StereoDataset
from stereo_oidn.evaluate import (
    METRIC_GEOMETRY_FIELDS,
    MODEL_GEOMETRY_FIELDS,
    _checkpoint_initialization_record,
    _dataset_projection_record,
    _evaluation_loader_options,
    _evaluation_model_tensors,
    _metric_geometry_arrays,
    _formal_initialization_identity,
    _validate_formal_checkpoint_ids,
    decision_best_hard_route,
    evaluation_dataset_fields,
    evaluate_models,
    gate_statistics,
    resolve_evaluation_dataset_fields,
    sample_metrics,
)
from stereo_oidn.io import (
    DATASET_SCHEMA,
    PipelineError,
    file_record,
    read_manifest,
    write_manifest,
)
from stereo_oidn.oidn_weights import (
    INITIALIZATION_SCHEMA,
    OFFICIAL_LICENSE_URL,
    OFFICIAL_WEIGHT_FILENAME,
    OFFICIAL_WEIGHT_REGISTRY_ID,
    OFFICIAL_WEIGHT_SHA256,
    OFFICIAL_WEIGHT_SIZE_BYTES,
    OFFICIAL_WEIGHT_URL,
    OIDN_SOURCE_COMMIT,
    OIDN_VERSION,
    OIDN_WEIGHTS_COMMIT,
)
from stereo_oidn.train import (
    DEFAULT_INPUT_CONTRACT,
    batch_to_torch,
    build_model,
    forward_model,
)


torch.set_num_threads(1)


def _initializer_application(model_id: str) -> tuple[str, str, int]:
    components = model_components(model_id)
    if not components:
        return "OIDNBalancedUNet", "", 0
    if centered_trunk_split_scale(model_id) is not None:
        if model_id == 'centered-trunk-h4-h2-scf-splat':
            return 'StereoCenterFusionOIDN', 'mono.', 8
        if model_id == "centered-trunk-h4-h2-pa-splat":
            return "PreActivationH4H2CenteredTrunkStereoOIDN", "mono.", 13
        if model_id == "centered-trunk-h4-h2-splat":
            return "H4H2CenteredTrunkStereoOIDN", "mono.", 15
        if model_id == "centered-trunk-h4-h2-compact-splat":
            return "CompactH4H2CenteredTrunkStereoOIDN", "mono.", 17
        return "CenteredTrunkStereoOIDN", "mono.", 17
    single_classes = {
        "decision": "DecisionRoutingStereoOIDN",
        "adapter": "StereoAdapterOIDN",
        "centered": "CenteredFeatureStereoOIDN",
    }
    target_class = (
        single_classes[next(iter(components))]
        if len(components) == 1
        else "ComposedStereoOIDN"
    )
    counts = {"decision": 23, "adapter": 10, "centered": 34}
    return target_class, "mono.", sum(counts[name] for name in components)


_MODEL_INITIALIZER_APPLICATION = {
    model_id: _initializer_application(model_id) for model_id in MODEL_IDS
}


def _official_initialization_record(model_id: str) -> dict[str, object]:
    target_class, target_prefix, stereo_count = (
        _MODEL_INITIALIZER_APPLICATION[model_id]
    )
    return {
        "schema": INITIALIZATION_SCHEMA,
        "status": "applied",
        "source": {
            "kind": "official-oidn-tza",
            "registry_id": OFFICIAL_WEIGHT_REGISTRY_ID,
            "path": "C:/official/rt_hdr_calb_cnrm.tza",
            "filename": OFFICIAL_WEIGHT_FILENAME,
            "expected_filename": OFFICIAL_WEIGHT_FILENAME,
            "size_bytes": OFFICIAL_WEIGHT_SIZE_BYTES,
            "sha256": OFFICIAL_WEIGHT_SHA256,
            "url": OFFICIAL_WEIGHT_URL,
        },
        "oidn": {
            "version": OIDN_VERSION,
            "source_commit": OIDN_SOURCE_COMMIT,
            "weights_commit": OIDN_WEIGHTS_COMMIT,
            "filter": "RT",
            "features": ["hdr", "clean_albedo", "clean_normal"],
        },
        "license": {
            "spdx": "Apache-2.0",
            "url": OFFICIAL_LICENSE_URL,
        },
        "archive": {
            "format": "TZA",
            "version": [2, 0],
            "tensor_count": 32,
            "matched_tensor_count": 32,
            "missing_keys": [],
            "unexpected_keys": [],
            "source_dtype": "float16",
            "weight_layout": "oihw",
            "bias_layout": "x",
        },
        "application": {
            "target_class": target_class,
            "target_prefix": target_prefix,
            "target_tensor_count": 32,
            "matched_tensor_count": 32,
            "missing_keys": [],
            "unexpected_keys": [],
            "source_dtype": "float16",
            "target_dtypes": ["torch.float32"],
            "stereo_tensor_count": stereo_count,
            "stereo_state_preserved_bitwise": True,
        },
    }


def _identity_grid(height: int, width: int) -> np.ndarray:
    x = (np.arange(width, dtype=np.float32) + 0.5) * (2.0 / width) - 1.0
    y = (np.arange(height, dtype=np.float32) + 0.5) * (2.0 / height) - 1.0
    grid_x, grid_y = np.meshgrid(x, y, indexing="xy")
    return np.stack((grid_x, grid_y), axis=-1)


def _full_batch(height: int = 32, width: int = 32) -> dict[str, object]:
    generator = np.random.default_rng(41)
    grid = np.broadcast_to(
        _identity_grid(height, width), (1, 2, height, width, 2)
    ).copy()
    mask = np.ones((1, 2, 1, height, width), dtype=np.float32)
    batch: dict[str, object] = {
        "color": generator.random((1, 2, 3, height, width), dtype=np.float32),
        "albedo": generator.random((1, 2, 3, height, width), dtype=np.float32),
        "normal": generator.uniform(
            -1.0, 1.0, (1, 2, 3, height, width)
        ).astype(np.float32),
        "target": generator.random((1, 2, 3, height, width), dtype=np.float32),
        "material": generator.random((1, 2, 4, height, width), dtype=np.float32),
        "target_to_source_grid": grid.copy(),
        "target_to_source_mask": mask.copy(),
        "eye_to_center_grid": grid.copy(),
        "eye_to_center_mask": mask.copy(),
        "center_to_eye_grid": grid.copy(),
        "center_to_eye_mask": mask.copy(),
        "eye_to_center_splat": grid.copy(),
        "eye_to_center_splat_mask": mask.copy(),
        "depth": np.ones_like(mask),
        "gate_features": np.ones((1, 2, 2, height, width), dtype=np.float32),
        "stereo_safe_mask": mask.copy(),
        "risk_mask": np.zeros_like(mask),
        "target_to_source_tap_weights": np.full(
            (1, 2, 4, height, width), 0.25, dtype=np.float32
        ),
        "target_to_source_tap_validity": np.ones(
            (1, 2, 4, height, width), dtype=np.float32
        ),
        "target_to_source_coverage": mask.copy(),
        "target_to_source_confidence": mask.copy(),
        "sample_id": ["sample"],
        "scene": ["scene"],
        "seed": [7],
        "frame": [2],
        "reuse": ["off"],
    }
    return batch


def _assert_metric_dict_equal(
    first: dict[str, float], second: dict[str, float]
) -> None:
    assert first.keys() == second.keys()
    for name in first:
        if math.isnan(first[name]):
            assert math.isnan(second[name]), name
        else:
            assert second[name] == pytest.approx(first[name], abs=0.0), name


def test_each_evaluation_pass_has_an_archive_minimal_projection() -> None:
    assert set(MODEL_GEOMETRY_FIELDS) == set(MODEL_IDS)
    metric_geometry = frozenset(
        {"target_to_source_grid", "target_to_source_mask", "depth"}
    )
    assert METRIC_GEOMETRY_FIELDS == metric_geometry
    assert evaluation_dataset_fields(None) == DatasetFields(
        static=frozenset({"target"}),
        geometry=metric_geometry,
        sample=frozenset({"color", "material"}),
    )

    for model_id in MODEL_IDS:
        assert evaluation_dataset_fields(model_id) == DatasetFields(
            static=frozenset({"target"}),
            geometry=metric_geometry | MODEL_GEOMETRY_FIELDS[model_id],
            sample=frozenset({"color", "albedo", "normal", "material"}),
        )


def _synchronous_archive_layout() -> dict[str, frozenset[str]]:
    return {
        "static": frozenset({"target"}),
        "geometry": METRIC_GEOMETRY_FIELDS
        | frozenset().union(*MODEL_GEOMETRY_FIELDS.values()),
        "sample": frozenset({"color", "albedo", "normal", "material"}),
    }


@pytest.mark.parametrize("model_id", [None, *MODEL_IDS])
def test_layout_resolver_preserves_synchronous_projection(
    tmp_path: Path, model_id: str | None
) -> None:
    resolved = resolve_evaluation_dataset_fields(
        tmp_path / "dataset.json",
        {"samples": []},
        model_id,
        split="test",
        archive_layout=_synchronous_archive_layout(),
    )
    assert resolved == evaluation_dataset_fields(model_id)


def test_cuda_loader_pins_projected_host_tensors() -> None:
    cpu = _evaluation_loader_options({}, torch.device("cpu"))
    cuda = _evaluation_loader_options({}, torch.device("cuda"))
    assert cpu["pin_memory"] is False
    assert cuda["pin_memory"] is True


def test_formal_checkpoint_ids_use_resolved_identity_and_require_uniqueness() -> None:
    _validate_formal_checkpoint_ids(FORMAL_MODEL_IDS)
    with pytest.raises(PipelineError, match="exactly one resolved checkpoint"):
        _validate_formal_checkpoint_ids(
            (*FORMAL_MODEL_IDS[:-1], FORMAL_MODEL_IDS[0])
        )
    with pytest.raises(PipelineError, match="exactly one resolved checkpoint"):
        _validate_formal_checkpoint_ids(FORMAL_MODEL_IDS[:-1])
    with pytest.raises(PipelineError, match="exactly one resolved checkpoint"):
        _validate_formal_checkpoint_ids(MODEL_IDS)
    with pytest.raises(PipelineError, match="exactly one resolved checkpoint"):
        _validate_formal_checkpoint_ids(
            (*FORMAL_MODEL_IDS[:-1], "centered-h8-h16-exact")
        )


@pytest.mark.parametrize("model_id", MODEL_IDS)
def test_official_checkpoint_lineage_validates_model_specific_mapping(
    model_id: str,
) -> None:
    record = _official_initialization_record(model_id)
    assert _checkpoint_initialization_record(
        {"initialization": record}, model_id, required=True
    ) == record

    application = record["application"]
    assert isinstance(application, dict)
    application["target_prefix"] = "wrong."
    with pytest.raises(PipelineError, match="target_prefix"):
        _checkpoint_initialization_record(
            {"initialization": record}, model_id, required=True
        )


def test_nonformal_allows_legacy_checkpoint_but_formal_requires_lineage() -> None:
    assert _checkpoint_initialization_record(
        {}, "mono", required=False
    ) is None
    with pytest.raises(PipelineError, match="has no official OIDN"):
        _checkpoint_initialization_record({}, "mono", required=True)


def test_formal_models_share_one_registered_cleanaux_identity() -> None:
    checkpoints = [
        {"initialization": _official_initialization_record(model_id)}
        for model_id in FORMAL_MODEL_IDS
    ]
    identity = _formal_initialization_identity(checkpoints)
    assert identity["source"]["sha256"] == OFFICIAL_WEIGHT_SHA256
    assert identity["oidn"]["features"] == [
        "hdr", "clean_albedo", "clean_normal"
    ]
    assert len(identity["identity_sha256"]) == 64


@pytest.mark.parametrize("model_id", MODEL_IDS)
def test_model_device_projection_excludes_metrics_only_fields(model_id: str) -> None:
    batch = _full_batch()
    _, geometry, hard_route_target = _evaluation_model_tensors(
        batch, model_id, torch.device("cpu"), DEFAULT_INPUT_CONTRACT
    )
    for name in set().union(*MODEL_GEOMETRY_FIELDS.values()):
        value = getattr(geometry, name)
        if name in MODEL_GEOMETRY_FIELDS[model_id]:
            assert isinstance(value, torch.Tensor), name
        else:
            assert value is None, name
    components = model_components(model_id)
    if "decision" in components:
        assert isinstance(hard_route_target, torch.Tensor)
    else:
        assert hard_route_target is None

    # These arrays exist for CPU metrics in every model loader, but are not
    # transferred unless the selected route consumes the same field.
    if not components.intersection({"decision", "adapter"}):
        assert geometry.target_to_source_grid is None
        assert geometry.target_to_source_mask is None
    if centered_route_mode(model_id) != "splat":
        assert geometry.depth is None


@pytest.mark.parametrize("model_id", MODEL_IDS)
def test_projected_model_output_and_metrics_match_legacy_full_batch(
    model_id: str,
) -> None:
    batch = _full_batch()
    device = torch.device("cpu")
    legacy_value, legacy_target, legacy_geometry = batch_to_torch(
        batch, device, DEFAULT_INPUT_CONTRACT
    )
    projected_value, projected_geometry, hard_route_target = (
        _evaluation_model_tensors(
            batch, model_id, device, DEFAULT_INPUT_CONTRACT
        )
    )
    assert torch.equal(projected_value, legacy_value)

    torch.manual_seed(73)
    model, _ = build_model(model_id)
    model.eval()
    if model_id == 'centered-trunk-h4-h2-scf-splat':
        # SCF must reject a legacy PA GeometryBundle; its own physical-camera
        # geometry/output tests live in test_scf_oidn.py.
        with pytest.raises(ValueError, match='SCFGeometry'):
            forward_model(model, model_id, legacy_value, legacy_geometry,
                          input_contract=DEFAULT_INPUT_CONTRACT)
        return
    with torch.no_grad():
        legacy_output, legacy_debug = forward_model(
            model,
            model_id,
            legacy_value,
            legacy_geometry,
            return_debug=True,
            input_contract=DEFAULT_INPUT_CONTRACT,
        )
        projected_output, projected_debug = forward_model(
            model,
            model_id,
            projected_value,
            projected_geometry,
            return_debug=True,
            input_contract=DEFAULT_INPUT_CONTRACT,
        )
        legacy_swapped = forward_model(
            model,
            model_id,
            legacy_value.flip(1),
            legacy_geometry.swapped(),
            input_contract=DEFAULT_INPUT_CONTRACT,
        )
        projected_swapped = forward_model(
            model,
            model_id,
            projected_value.flip(1),
            projected_geometry.swapped(),
            input_contract=DEFAULT_INPUT_CONTRACT,
        )

    assert torch.equal(projected_output, legacy_output)
    assert torch.equal(projected_swapped, legacy_swapped)
    _assert_metric_dict_equal(
        gate_statistics(projected_debug), gate_statistics(legacy_debug)
    )

    if "decision" in model_components(model_id):
        legacy_hard = decision_best_hard_route(
            legacy_debug, legacy_target, DEFAULT_INPUT_CONTRACT
        )
        projected_hard = decision_best_hard_route(
            projected_debug, hard_route_target, DEFAULT_INPUT_CONTRACT
        )
        assert torch.equal(projected_hard, legacy_hard)
    else:
        assert hard_route_target is None

    legacy_metric_geometry = {
        name: np.asarray(batch[name])
        for name in METRIC_GEOMETRY_FIELDS | {"material"}
    }
    projected_metric_geometry = _metric_geometry_arrays(batch)
    prediction = projected_output.numpy()[0]
    target = np.asarray(batch["target"])[0]
    legacy_metrics = sample_metrics(
        prediction,
        target,
        {name: value[0] for name, value in legacy_metric_geometry.items()},
    )
    projected_metrics = sample_metrics(
        prediction,
        target,
        {name: value[0] for name, value in projected_metric_geometry.items()},
    )
    _assert_metric_dict_equal(projected_metrics, legacy_metrics)


def test_metric_projection_accepts_cpu_torch_collation_without_copying_to_gpu() -> None:
    batch = _full_batch(height=8, width=8)
    torch_batch = {
        name: torch.from_numpy(value) if isinstance(value, np.ndarray) else value
        for name, value in batch.items()
    }
    projected = _metric_geometry_arrays(torch_batch)
    assert set(projected) == METRIC_GEOMETRY_FIELDS | {"material"}
    for name, value in projected.items():
        assert np.array_equal(value, np.asarray(batch[name])), name


def _write_legacy_dataset(tmp_path: Path) -> Path:
    full = _full_batch(height=8, width=8)
    static_fields = (
        {"target", "albedo", "normal"}
        | set(METRIC_GEOMETRY_FIELDS)
        | set().union(*MODEL_GEOMETRY_FIELDS.values())
    )
    static_path = tmp_path / "legacy-static.npz"
    np.savez(
        static_path,
        **{
            name: np.asarray(full[name])[0]
            for name in sorted(static_fields)
        },
    )
    static_record = file_record(static_path, relative_to=tmp_path)
    samples = []
    for reuse in ("off", "on"):
        sample_path = tmp_path / f"legacy-{reuse}.npz"
        np.savez(sample_path, color=np.asarray(full["color"])[0])
        samples.append(
            {
                "id": f"legacy-{reuse}",
                "scene": "legacy-scene",
                "seed": 7,
                "frame": 2,
                "reuse": reuse,
                "split": "test",
                "static_archive": static_record,
                "sample_archive": file_record(
                    sample_path, relative_to=tmp_path
                ),
            }
        )
    manifest_path = tmp_path / "legacy-dataset.json"
    write_manifest(
        manifest_path,
        {
            "schema": DATASET_SCHEMA,
            "capture_mode": "legacy_prepared_aov",
            "samples": samples,
        },
    )
    return manifest_path


@pytest.mark.parametrize("model_id", [None, *MODEL_IDS])
def test_legacy_projection_routes_available_fields_and_omits_material(
    tmp_path: Path, model_id: str | None
) -> None:
    manifest_path = _write_legacy_dataset(tmp_path)
    manifest = read_manifest(manifest_path, DATASET_SCHEMA)
    fields = resolve_evaluation_dataset_fields(
        manifest_path, manifest, model_id, split="test"
    )
    assert fields.geometry == frozenset()
    assert fields.sample == frozenset({"color"})
    assert "material" not in fields.static
    assert "target" in fields.static
    if model_id is not None:
        assert {"albedo", "normal"} <= fields.static
        assert MODEL_GEOMETRY_FIELDS[model_id] <= fields.static

    dataset = StereoDataset(
        manifest_path,
        split="test",
        verify_hashes=False,
        fields=fields,
    )
    item = dataset[0]
    assert set(item) == (
        fields.static
        | fields.sample
        | {"sample_id", "scene", "seed", "frame", "reuse"}
    )
    metrics = sample_metrics(
        np.asarray(item["color"]),
        np.asarray(item["target"]),
        {
            name: np.asarray(item[name])
            for name in METRIC_GEOMETRY_FIELDS
            if name in item
        },
    )
    assert math.isnan(metrics["glossy_rmse"])


def test_evaluate_builds_an_independent_projected_loader_for_each_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import stereo_oidn.evaluate as evaluation_module

    full = _full_batch(height=8, width=8)
    field_calls: list[DatasetFields] = []
    validation_calls: list[dict[str, object]] = []
    loader_calls: list[dict[str, object]] = []

    class ProjectedDataset:
        def __init__(
            self,
            manifest_path: str | Path,
            *,
            split: str,
            verify_hashes: bool,
            fields: DatasetFields,
        ) -> None:
            del manifest_path, split, verify_hashes
            field_calls.append(fields)
            requested = fields.static | fields.geometry | fields.sample
            self.item = {
                name: np.asarray(full[name])[0]
                for name in requested
            }
            self.item.update(
                {
                    "sample_id": "sample",
                    "scene": "scene",
                    "seed": 7,
                    "frame": 2,
                    "reuse": "off",
                }
            )

        def __len__(self) -> int:
            return 1

        def __getitem__(self, index: int) -> dict[str, object]:
            assert index == 0
            return self.item

    class EmptyModel(torch.nn.Module):
        pass

    def fake_forward_model(
        model: torch.nn.Module,
        model_id: str,
        value: torch.Tensor,
        geometry: object,
        *,
        return_debug: bool = False,
        input_contract: object = None,
    ) -> object:
        del model, model_id, geometry, input_contract
        output = value[:, :, :3]
        return (output, {}) if return_debug else output

    captured_rows: list[dict[str, object]] = []
    captured_inputs: dict[str, object] = {}

    def fake_write_reports(
        rows: list[dict[str, object]], destination: str | Path, **kwargs: object
    ) -> Path:
        captured_rows.extend(rows)
        captured_inputs.update(dict(kwargs["inputs"]))
        return Path(destination) / "summary.json"

    real_data_loader = torch.utils.data.DataLoader

    def recording_data_loader(*args: object, **kwargs: object) -> object:
        loader_calls.append(dict(kwargs))
        return real_data_loader(*args, **kwargs)

    monkeypatch.setattr(evaluation_module, "StereoDataset", ProjectedDataset)
    monkeypatch.setattr(
        evaluation_module,
        "verify_dataset_archives",
        lambda *args, **kwargs: {"status": "pass"},
    )
    monkeypatch.setattr(
        evaluation_module,
        "read_manifest",
        lambda *args, **kwargs: {"schema": DATASET_SCHEMA, "samples": []},
    )
    monkeypatch.setattr(
        evaluation_module,
        "_evaluation_archive_layout",
        lambda *args, **kwargs: _synchronous_archive_layout(),
    )

    def record_validation(*args: object, **kwargs: object) -> None:
        del args
        validation_calls.append(dict(kwargs))

    monkeypatch.setattr(
        evaluation_module, "validate_dataset_for_model", record_validation
    )
    monkeypatch.setattr(
        evaluation_module,
        "load_checkpoint",
        lambda path: (
            {},
            {
                "model_id": Path(path).stem,
                "input_contract": DEFAULT_INPUT_CONTRACT,
            },
        ),
    )
    monkeypatch.setattr(
        evaluation_module, "build_model", lambda model_id: (EmptyModel(), {})
    )
    monkeypatch.setattr(
        evaluation_module,
        "validate_checkpoint_model_config",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(evaluation_module, "forward_model", fake_forward_model)
    monkeypatch.setattr(evaluation_module, "write_reports", fake_write_reports)
    monkeypatch.setattr(torch.utils.data, "DataLoader", recording_data_loader)

    dataset = tmp_path / "dataset.json"
    dataset.write_text("{}", encoding="utf-8")
    checkpoints = []
    for model_id in MODEL_IDS:
        path = tmp_path / f"{model_id}.safetensors"
        path.write_bytes(model_id.encode("utf-8"))
        checkpoints.append({"model_id": model_id, "path": str(path)})
    config = tmp_path / "evaluation.json"
    config.write_text(
        json.dumps(
            {
                "evaluation": {
                    "dataset_manifest": str(dataset),
                    "output_root": str(tmp_path / "output"),
                    "verify_hashes": True,
                    "include_no_denoise": True,
                    "batch_size": 1,
                    "workers": 0,
                    "checkpoints": checkpoints,
                }
            }
        ),
        encoding="utf-8",
    )

    result = evaluate_models(config, device="cpu")
    assert result == (tmp_path / "output" / "summary.json").resolve()
    assert field_calls == [
        evaluation_dataset_fields(None),
        *(evaluation_dataset_fields(model_id) for model_id in MODEL_IDS),
    ]
    assert [row["model_id"] for row in captured_rows] == [
        "no-denoise",
        *MODEL_IDS,
    ]
    assert len(validation_calls) == len(MODEL_IDS)
    assert all(
        call == {"splits": ("test",), "archives_authenticated": True}
        for call in validation_calls
    )
    assert len(loader_calls) == len(MODEL_IDS) + 1
    assert all(call["pin_memory"] is False for call in loader_calls)
    expected_projection = [
        _dataset_projection_record(None, evaluation_dataset_fields(None)),
        *(
            _dataset_projection_record(
                selected_model, evaluation_dataset_fields(selected_model)
            )
            for selected_model in MODEL_IDS
        ),
    ]
    assert captured_inputs["dataset_projection"] == expected_projection
    assert captured_inputs["device"] == "cpu"
    for projection in expected_projection:
        for scope in ("static", "geometry", "sample"):
            assert projection[scope] == sorted(projection[scope])


def test_formal_evaluation_rejects_non_test_split(tmp_path: Path) -> None:
    config = tmp_path / "evaluation.json"
    config.write_text(
        json.dumps(
            {
                "evaluation": {
                    "dataset_manifest": str(tmp_path / "missing-dataset.json"),
                    "require_four_grid": True,
                    "verify_hashes": True,
                    "split": "validation",
                    "checkpoints": [{"path": str(tmp_path / "missing.safetensors")}],
                }
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(PipelineError, match="requires split='test'"):
        evaluate_models(config, device="cpu")


def _patch_formal_manifest_preflight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import stereo_oidn.evaluate as evaluation_module

    monkeypatch.setattr(
        evaluation_module,
        "verify_dataset_archives",
        lambda *args, **kwargs: {"status": "pass"},
    )
    monkeypatch.setattr(
        evaluation_module,
        "read_manifest",
        lambda *args, **kwargs: {"schema": DATASET_SCHEMA, "samples": []},
    )
    monkeypatch.setattr(
        evaluation_module,
        "_evaluation_archive_layout",
        lambda *args, **kwargs: _synchronous_archive_layout(),
    )


def test_formal_evaluation_checks_resolved_checkpoint_id_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import stereo_oidn.evaluate as evaluation_module

    _patch_formal_manifest_preflight(monkeypatch)
    dataset = tmp_path / "dataset.json"
    dataset.write_text("{}", encoding="utf-8")
    dataset_sha256 = file_record(dataset)["sha256"]
    resolved_ids = [*FORMAL_MODEL_IDS[:-1], FORMAL_MODEL_IDS[0]]
    checkpoints = []
    metadata_by_path: dict[Path, dict[str, object]] = {}
    for index, resolved_id in enumerate(resolved_ids):
        path = tmp_path / f"checkpoint-{index}.safetensors"
        path.write_bytes(str(index).encode("ascii"))
        checkpoints.append({"path": str(path)})
        metadata_by_path[path.resolve()] = {
            "model_id": resolved_id,
            "dataset_manifest_sha256": dataset_sha256,
        }
    monkeypatch.setattr(
        evaluation_module,
        "load_checkpoint",
        lambda path: ({}, metadata_by_path[Path(path).resolve()]),
    )
    config = tmp_path / "evaluation.json"
    config.write_text(
        json.dumps(
            {
                "evaluation": {
                    "dataset_manifest": str(dataset),
                    "require_four_grid": True,
                    "verify_hashes": True,
                    "split": "test",
                    "checkpoints": checkpoints,
                }
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(PipelineError, match="exactly one resolved checkpoint"):
        evaluate_models(config, device="cpu")


def test_formal_evaluation_requires_initializer_on_every_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import stereo_oidn.evaluate as evaluation_module

    _patch_formal_manifest_preflight(monkeypatch)
    dataset = tmp_path / "dataset.json"
    dataset.write_text("{}", encoding="utf-8")
    dataset_sha256 = file_record(dataset)["sha256"]
    checkpoints = []
    metadata_by_path: dict[Path, dict[str, object]] = {}
    for model_id in FORMAL_MODEL_IDS:
        path = tmp_path / f"{model_id}.safetensors"
        path.write_bytes(model_id.encode("utf-8"))
        checkpoints.append({"path": str(path)})
        metadata_by_path[path.resolve()] = {
            "model_id": model_id,
            "dataset_manifest_sha256": dataset_sha256,
        }
    monkeypatch.setattr(
        evaluation_module,
        "load_checkpoint",
        lambda path: ({}, metadata_by_path[Path(path).resolve()]),
    )
    config = tmp_path / "evaluation.json"
    config.write_text(
        json.dumps(
            {
                "evaluation": {
                    "dataset_manifest": str(dataset),
                    "require_four_grid": True,
                    "verify_hashes": True,
                    "split": "test",
                    "checkpoints": checkpoints,
                }
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(PipelineError, match="has no official OIDN"):
        evaluate_models(config, device="cpu")


def test_formal_evaluation_binds_every_checkpoint_to_dataset_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import stereo_oidn.evaluate as evaluation_module

    _patch_formal_manifest_preflight(monkeypatch)
    dataset = tmp_path / "dataset.json"
    dataset.write_text("{}", encoding="utf-8")
    checkpoint = tmp_path / "mono.safetensors"
    checkpoint.write_bytes(b"checkpoint")
    monkeypatch.setattr(
        evaluation_module,
        "load_checkpoint",
        lambda path: (
            {},
            {
                "model_id": "mono",
                "dataset_manifest_sha256": "0" * 64,
            },
        ),
    )
    config = tmp_path / "evaluation.json"
    config.write_text(
        json.dumps(
            {
                "evaluation": {
                    "dataset_manifest": str(dataset),
                    "require_four_grid": True,
                    "verify_hashes": True,
                    "split": "test",
                    "checkpoints": [{"path": str(checkpoint)}],
                }
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(PipelineError, match="checkpoint dataset mismatch"):
        evaluate_models(config, device="cpu")
