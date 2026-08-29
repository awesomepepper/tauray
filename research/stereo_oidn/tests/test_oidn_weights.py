from __future__ import annotations

import copy
import hashlib
import json
import struct
from collections import OrderedDict
from pathlib import Path
from typing import Mapping

import numpy as np
import pytest
import torch

from stereo_oidn import MODEL_IDS, centered_trunk_split_scale
from stereo_oidn.io import PipelineError, save_checkpoint, sha256_json
from stereo_oidn.models import (
    CenteredFeatureStereoOIDN,
    DecisionRoutingStereoOIDN,
    OIDNBalancedUNet,
    StereoAdapterOIDN,
)
from stereo_oidn.oidn_weights import (
    DEFAULT_LOCAL_PATH,
    INITIALIZATION_SCHEMA,
    OFFICIAL_TENSOR_SPECS,
    OFFICIAL_WEIGHT_FILENAME,
    OFFICIAL_WEIGHT_REGISTRY_ID,
    OFFICIAL_WEIGHT_SHA256,
    OFFICIAL_WEIGHT_SIZE_BYTES,
    OIDN_SOURCE_COMMIT,
    OIDN_WEIGHTS_COMMIT,
    TensorSpec,
    WEIGHT_PATH_ENV,
    apply_official_mono_weights,
    export_checkpoint_mono_tza,
    export_mono_state_tza,
    official_initialization_identity,
    resolve_official_weight_path,
    validate_official_initialization_record,
    validate_official_weight_archive,
)
from stereo_oidn.train import build_model


torch.set_num_threads(1)

_FORMAL_ARCHIVE = Path(
    r"F:\stereo-oidn-formal\official\oidn-2.5.1\rt_hdr_calb_cnrm.tza"
)
_DTYPES = {
    "f": np.dtype("<f4"),
    "h": np.dtype("<f2"),
    "b": np.dtype("i1"),
    "B": np.dtype("u1"),
}


def test_checkpoint_state_exports_as_loadable_official_tza(tmp_path: Path) -> None:
    torch.manual_seed(1879)
    source = OIDNBalancedUNet()
    destination = tmp_path / "fine-tuned-mono.tza"
    record = export_mono_state_tza(
        source.state_dict(), destination, model_id="mono"
    )
    assert record["archive"]["tensor_count"] == 32
    assert destination.stat().st_size == OFFICIAL_WEIGHT_SIZE_BYTES
    digest = hashlib.sha256(destination.read_bytes()).hexdigest()
    validate_official_weight_archive(
        destination,
        expected_sha256=digest,
        expected_size=destination.stat().st_size,
    )

    restored = OIDNBalancedUNet()
    apply_official_mono_weights(
        restored,
        destination,
        expected_sha256=digest,
        expected_size=destination.stat().st_size,
    )
    for name, tensor in source.state_dict().items():
        expected = tensor.to(dtype=torch.float16).to(dtype=torch.float32)
        assert torch.equal(restored.state_dict()[name], expected), name


def test_stereo_tza_export_uses_only_prefixed_mono_state(tmp_path: Path) -> None:
    model, _ = build_model("centered-trunk-h4-fast-splat")
    destination = tmp_path / "centered-backbone.tza"
    record = export_mono_state_tza(
        model.state_dict(),
        destination,
        model_id="centered-trunk-h4-fast-splat",
    )
    assert record["mono_prefix"] == "mono."
    assert destination.stat().st_size == OFFICIAL_WEIGHT_SIZE_BYTES


def test_checkpoint_tza_export_authenticates_fast_architecture(
    tmp_path: Path,
) -> None:
    model_id = "centered-trunk-h4-fast-splat"
    model, model_config = build_model(model_id)
    checkpoint = tmp_path / "centered.safetensors"
    metadata = {
        "model_id": model_id,
        "model_config": model_config,
        "model_config_sha256": sha256_json(model_config),
    }
    save_checkpoint(checkpoint, model.state_dict(), metadata)
    destination = tmp_path / "centered.tza"
    assert export_checkpoint_mono_tza(checkpoint, destination) == destination.resolve()
    assert destination.stat().st_size == OFFICIAL_WEIGHT_SIZE_BYTES
    assert destination.with_suffix(".tza.json").is_file()

    bad_checkpoint = tmp_path / "bad-centered.safetensors"
    save_checkpoint(
        bad_checkpoint,
        model.state_dict(),
        {**metadata, "model_config_sha256": "0" * 64},
    )
    with pytest.raises(PipelineError, match="model_config_sha256 is invalid"):
        export_checkpoint_mono_tza(bad_checkpoint, tmp_path / "bad.tza")


def _pad(payload: bytearray, alignment: int = 64) -> None:
    payload.extend(b"\0" * (-len(payload) % alignment))


def _tensor_value(index: int) -> float:
    # Exactly representable normal-range FP16 values, unique per state tensor.
    return (index + 1) / 4096.0


def _write_tza(
    path: Path,
    specs: Mapping[str, TensorSpec],
    *,
    nonfinite_name: str | None = None,
) -> tuple[str, int]:
    payload = bytearray(struct.pack("<HBBQ", 0x41D7, 2, 0, 0))
    table: list[tuple[str, TensorSpec, int]] = []
    for index, (name, spec) in enumerate(specs.items()):
        _pad(payload)
        offset = len(payload)
        value = np.full(spec.shape, _tensor_value(index), dtype=_DTYPES[spec.dtype_code])
        if name == nonfinite_name:
            value.reshape(-1)[0] = np.nan
        payload.extend(value.tobytes(order="C"))
        table.append((name, spec, offset))

    _pad(payload)
    table_offset = len(payload)
    payload.extend(struct.pack("<I", len(table)))
    for name, spec, offset in table:
        encoded_name = name.encode("utf-8")
        payload.extend(struct.pack("<H", len(encoded_name)))
        payload.extend(encoded_name)
        payload.extend(struct.pack("<B", len(spec.shape)))
        for dimension in spec.shape:
            payload.extend(struct.pack("<I", dimension))
        payload.extend(spec.layout.encode("ascii"))
        payload.extend(spec.dtype_code.encode("ascii"))
        payload.extend(struct.pack("<Q", offset))
    struct.pack_into("<Q", payload, 4, table_offset)
    path.write_bytes(payload)
    return hashlib.sha256(payload).hexdigest(), len(payload)


def _synthetic_archive(tmp_path: Path) -> tuple[Path, str, int]:
    path = tmp_path / OFFICIAL_WEIGHT_FILENAME
    digest, size = _write_tza(path, OFFICIAL_TENSOR_SPECS)
    return path, digest, size


def _pin_synthetic_record(record: dict) -> dict:
    result = copy.deepcopy(record)
    result["source"]["size_bytes"] = OFFICIAL_WEIGHT_SIZE_BYTES
    result["source"]["sha256"] = OFFICIAL_WEIGHT_SHA256
    return result


def _factories():
    return {
        model_id: (lambda selected=model_id: build_model(selected)[0])
        for model_id in MODEL_IDS
    }


def test_pinned_clean_aux_registry_and_exact_tensor_table() -> None:
    assert DEFAULT_LOCAL_PATH is None
    assert OFFICIAL_WEIGHT_FILENAME == "rt_hdr_calb_cnrm.tza"
    assert OFFICIAL_WEIGHT_SIZE_BYTES == 1_841_160
    assert OFFICIAL_WEIGHT_SHA256 == (
        "d0057057bd76c64e3e67b449728ef8f4fd2f11ccfb74c1e59b9d50dafd50ee0e"
    )
    assert OFFICIAL_WEIGHT_REGISTRY_ID == "oidn-2.5.1-rt-hdr-calb-cnrm-balanced"
    assert OIDN_SOURCE_COMMIT == "6602ee2ca38a1a2a02135beed8f6e68eed630180"
    assert OIDN_WEIGHTS_COMMIT == "28883d1769d5930e13cf7f1676dd852bd81ed9e7"
    assert len(OFFICIAL_TENSOR_SPECS) == 32
    assert OFFICIAL_TENSOR_SPECS["enc_conv0.weight"] == TensorSpec(
        (32, 9, 3, 3), "oihw", "h"
    )
    assert OFFICIAL_TENSOR_SPECS["dec_conv1a.weight"] == TensorSpec(
        (64, 73, 3, 3), "oihw", "h"
    )
    assert OFFICIAL_TENSOR_SPECS["dec_conv0.bias"] == TensorSpec((3,), "x", "h")
    assert all(
        spec.layout == ("oihw" if name.endswith(".weight") else "x")
        and spec.dtype_code == "h"
        for name, spec in OFFICIAL_TENSOR_SPECS.items()
    )


def test_resolver_requires_explicit_path_or_environment(tmp_path: Path) -> None:
    path, _, _ = _synthetic_archive(tmp_path)
    assert resolve_official_weight_path(path, environ={}) == path.resolve()
    assert resolve_official_weight_path(tmp_path, environ={}) == path.resolve()
    assert resolve_official_weight_path(
        None, environ={WEIGHT_PATH_ENV: str(path)}
    ) == path.resolve()
    with pytest.raises(PipelineError, match="explicit path"):
        resolve_official_weight_path(None, environ={})


def test_synthetic_archive_validates_all_32_metadata_entries(tmp_path: Path) -> None:
    path, digest, size = _synthetic_archive(tmp_path)
    # An exact-schema TZA has the same byte count independent of tensor values.
    assert size == OFFICIAL_WEIGHT_SIZE_BYTES
    record = validate_official_weight_archive(
        path, expected_sha256=digest, expected_size=size
    )
    assert record["schema"] == INITIALIZATION_SCHEMA
    assert record["status"] == "validated"
    assert record["source"]["sha256"] == digest
    assert record["archive"] == {
        "format": "TZA",
        "version": [2, 0],
        "tensor_count": 32,
        "matched_tensor_count": 32,
        "missing_keys": [],
        "unexpected_keys": [],
        "source_dtype": "float16",
        "weight_layout": "oihw",
        "bias_layout": "x",
    }
    json.dumps(record, sort_keys=True)


@pytest.mark.parametrize(
    ("mutation", "message"),
    (
        ("missing", "exactly 32/32"),
        ("unexpected", "exactly 32/32"),
        ("shape", "shape mismatch"),
        ("layout", "layout mismatch"),
        ("dtype", "dtype mismatch"),
    ),
)
def test_archive_schema_corruption_fails_before_load(
    tmp_path: Path, mutation: str, message: str
) -> None:
    specs = OrderedDict(OFFICIAL_TENSOR_SPECS)
    first = next(iter(specs))
    if mutation == "missing":
        specs.pop(first)
    elif mutation == "unexpected":
        specs["not_official.weight"] = TensorSpec((1,), "x", "h")
    elif mutation == "shape":
        original = specs[first]
        specs[first] = TensorSpec((31, 9, 3, 3), original.layout, original.dtype_code)
    elif mutation == "layout":
        original = specs[first]
        specs[first] = TensorSpec(original.shape, "ihwo", original.dtype_code)
    elif mutation == "dtype":
        original = specs[first]
        specs[first] = TensorSpec(original.shape, original.layout, "f")

    path = tmp_path / OFFICIAL_WEIGHT_FILENAME
    digest, size = _write_tza(path, specs)
    model = OIDNBalancedUNet()
    before = {name: value.clone() for name, value in model.state_dict().items()}
    with pytest.raises(PipelineError, match=message):
        apply_official_mono_weights(
            model, path, expected_sha256=digest, expected_size=size
        )
    assert all(
        torch.equal(before[name], value) for name, value in model.state_dict().items()
    )


def test_nonfinite_official_tensor_is_atomic_failure(tmp_path: Path) -> None:
    path = tmp_path / OFFICIAL_WEIGHT_FILENAME
    digest, size = _write_tza(
        path, OFFICIAL_TENSOR_SPECS, nonfinite_name="dec_conv0.bias"
    )
    model = OIDNBalancedUNet()
    before = {name: value.clone() for name, value in model.state_dict().items()}
    with pytest.raises(PipelineError, match="contains non-finite"):
        apply_official_mono_weights(
            model, path, expected_sha256=digest, expected_size=size
        )
    assert all(
        torch.equal(before[name], value) for name, value in model.state_dict().items()
    )


@pytest.mark.parametrize(("model_id", "factory"), tuple(_factories().items()))
def test_official_bare_state_maps_strictly_to_all_registered_models(
    tmp_path: Path, model_id: str, factory
) -> None:
    path, digest, size = _synthetic_archive(tmp_path)
    torch.manual_seed(123)
    model = factory().eval()
    prefix = "" if model_id == "mono" else "mono."
    before = model.state_dict()
    stereo_before = {
        name: tensor.clone()
        for name, tensor in before.items()
        if prefix and not name.startswith(prefix)
    }

    record = apply_official_mono_weights(
        model, path, expected_sha256=digest, expected_size=size
    )
    backbone = model if model_id == "mono" else model.mono
    for index, (name, tensor) in enumerate(backbone.state_dict().items()):
        expected = torch.full_like(tensor, _tensor_value(index))
        assert torch.equal(tensor, expected), name
    after = model.state_dict()
    assert all(torch.equal(value, after[name]) for name, value in stereo_before.items())
    assert record["application"]["target_prefix"] == prefix
    assert record["application"]["target_tensor_count"] == 32
    assert record["application"]["matched_tensor_count"] == 32
    assert record["application"]["stereo_state_preserved_bitwise"] is True
    assert record["application"]["stereo_tensor_count"] == len(stereo_before)

    pinned = _pin_synthetic_record(record)
    normalized = validate_official_initialization_record(pinned, model_id=model_id)
    assert normalized == pinned
    json.dumps(normalized, sort_keys=True)


@pytest.mark.parametrize(
    ("model_id", "factory"),
        tuple(
            item
            for item in _factories().items()
            if item[0] != "mono" and centered_trunk_split_scale(item[0]) is None
        ),
)
def test_imported_stereo_wrapper_still_has_exact_mono_bypass(
    tmp_path: Path, model_id: str, factory
) -> None:
    path, digest, size = _synthetic_archive(tmp_path)
    model = factory().eval()
    apply_official_mono_weights(
        model, path, expected_sha256=digest, expected_size=size
    )
    generator = torch.Generator().manual_seed(9)
    value = torch.rand(1, 2, 9, 16, 16, generator=generator)
    with torch.no_grad():
        # The wrapper's canonical mono path flattens both eyes into one batch;
        # use that exact graph so this remains a bitwise rather than tolerance
        # assertion on all CPU/GPU convolution backends.
        expected = model.forward_mono(value)
        actual = model(value, geometry=None)
    assert torch.equal(actual, expected)
    strengths = [
        parameter
        for name, parameter in model.named_parameters()
        if name.endswith("stereo_strength")
    ]
    assert strengths
    assert all(torch.count_nonzero(value) == 0 for value in strengths)


def test_metadata_gate_rejects_tampering_and_wrong_model_prefix(tmp_path: Path) -> None:
    path, digest, size = _synthetic_archive(tmp_path)
    record = apply_official_mono_weights(
        DecisionRoutingStereoOIDN(),
        path,
        expected_sha256=digest,
        expected_size=size,
    )
    record = _pin_synthetic_record(record)
    validate_official_initialization_record(record, model_id="decision")

    mutations = (
        ("source", "sha256", "0" * 64),
        ("oidn", "features", ["hdr", "albedo", "normal"]),
        ("archive", "matched_tensor_count", 31),
        ("application", "target_prefix", ""),
        ("application", "stereo_state_preserved_bitwise", False),
    )
    for section, field, value in mutations:
        changed = copy.deepcopy(record)
        changed[section][field] = value
        with pytest.raises(PipelineError, match=f"{section}.{field}"):
            validate_official_initialization_record(changed, model_id="decision")
    with pytest.raises(PipelineError, match="application.target_class"):
        validate_official_initialization_record(record, model_id="adapter-h4")


def test_lineage_identity_is_path_and_target_independent(tmp_path: Path) -> None:
    path, digest, size = _synthetic_archive(tmp_path)
    records = []
    for model_id, factory in (
        ("mono", OIDNBalancedUNet),
        ("centered-h8-h16-exact", CenteredFeatureStereoOIDN),
    ):
        record = apply_official_mono_weights(
            factory(), path, expected_sha256=digest, expected_size=size
        )
        record = _pin_synthetic_record(record)
        record["source"]["path"] = f"X:/different/{model_id}/{OFFICIAL_WEIGHT_FILENAME}"
        validate_official_initialization_record(record, model_id=model_id)
        records.append(record)

    first = official_initialization_identity(records[0])
    second = official_initialization_identity(records[1])
    assert first == second
    assert len(first["identity_sha256"]) == 64
    assert "path" not in first["source"]
    assert "application" not in first


@pytest.mark.skipif(not _FORMAL_ARCHIVE.is_file(), reason="formal archive is external")
def test_current_formal_archive_matches_pinned_sha_and_32_tensor_contract() -> None:
    record = validate_official_weight_archive(_FORMAL_ARCHIVE)
    assert record["source"]["path"] == str(_FORMAL_ARCHIVE.resolve())
    assert record["source"]["sha256"] == OFFICIAL_WEIGHT_SHA256
    assert record["source"]["size_bytes"] == OFFICIAL_WEIGHT_SIZE_BYTES
    assert record["archive"]["tensor_count"] == 32
    assert record["archive"]["matched_tensor_count"] == 32
