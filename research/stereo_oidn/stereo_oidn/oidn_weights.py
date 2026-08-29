"""Strict, provenance-preserving import of the official OIDN mono weights.

The repository deliberately does not vendor model binaries.  This module only
resolves and validates a user-provided copy of the pinned OIDN 2.5.1 cleanAux
archive; it never downloads or mutates the archive.  OIDN TZA convolution
weights already use PyTorch's ``OIHW`` layout, so no transpose is performed.
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np

from . import MODEL_IDS, centered_trunk_split_scale, model_components
from .io import PipelineError, sha256_file, utc_now, write_json


INITIALIZATION_SCHEMA = "tauray.stereo-oidn.oidn-initialization.v1"
OIDN_VERSION = "2.5.1"
OIDN_SOURCE_COMMIT = "6602ee2ca38a1a2a02135beed8f6e68eed630180"
OIDN_WEIGHTS_COMMIT = "28883d1769d5930e13cf7f1676dd852bd81ed9e7"

OFFICIAL_WEIGHT_FILENAME = "rt_hdr_calb_cnrm.tza"
OFFICIAL_WEIGHT_SIZE_BYTES = 1_841_160
OFFICIAL_WEIGHT_SHA256 = (
    "d0057057bd76c64e3e67b449728ef8f4fd2f11ccfb74c1e59b9d50dafd50ee0e"
)
OFFICIAL_WEIGHT_URL = (
    "https://media.githubusercontent.com/media/RenderKit/oidn-weights/"
    f"{OIDN_WEIGHTS_COMMIT}/{OFFICIAL_WEIGHT_FILENAME}"
)
OFFICIAL_WEIGHT_REGISTRY_ID = "oidn-2.5.1-rt-hdr-calb-cnrm-balanced"
OFFICIAL_LICENSE_URL = (
    "https://github.com/RenderKit/oidn-weights/blob/"
    f"{OIDN_WEIGHTS_COMMIT}/LICENSE.txt"
)
# No machine-specific path is a library default.  Formal jobs pass their
# archive explicitly; keeping this sentinel makes that policy inspectable.
DEFAULT_LOCAL_PATH: None = None
WEIGHT_PATH_ENV = "TAURAY_STEREO_OIDN_WEIGHTS"

_TZA_MAGIC = 0x41D7
_TZA_VERSION = (2, 0)
_TZA_HEADER_SIZE = 12
_TZA_ALIGNMENT = 64
_MAX_TENSOR_COUNT = 4_096
_MAX_NAME_BYTES = 4_096
_DTYPES: Mapping[str, np.dtype[Any]] = MappingProxyType(
    {
        "f": np.dtype("<f4"),
        "h": np.dtype("<f2"),
        "b": np.dtype("i1"),
        "B": np.dtype("u1"),
    }
)

NATIVE_WEIGHT_EXPORT_SCHEMA = "tauray.stereo-oidn.native-weights.v1"


@dataclass(frozen=True)
class TensorSpec:
    """Pinned TZA metadata for one official state-dict tensor."""

    shape: tuple[int, ...]
    layout: str
    dtype_code: str = "h"


@dataclass(frozen=True)
class _TensorEntry:
    shape: tuple[int, ...]
    layout: str
    dtype_code: str
    offset: int
    size_bytes: int


def _pad_tza(payload: bytearray) -> None:
    payload.extend(b"\0" * (-len(payload) % _TZA_ALIGNMENT))


def export_mono_state_tza(
    state: Mapping[str, Any],
    destination: str | Path,
    *,
    model_id: str,
) -> dict[str, Any]:
    """Export a checkpoint's immutable mono backbone as OIDN TZA v2.0.

    Mono checkpoints use the official names directly; stereo checkpoints keep
    exactly the same 32 tensors below ``mono.``.  Stereo-only tensors are
    intentionally excluded from the public OIDN RT filter blob.
    """

    try:
        import torch
    except ImportError as error:  # pragma: no cover - train extra is required
        raise PipelineError(
            "native OIDN weight export requires torch (install the train extra)"
        ) from error

    prefix = "" if model_id == "mono" else "mono."
    selected_names = {prefix + name for name in OFFICIAL_TENSOR_SPECS}
    missing = sorted(selected_names - set(state))
    if missing:
        raise PipelineError(
            f"checkpoint {model_id!r} is missing mono tensors: {missing}"
        )
    if model_id == "mono":
        unexpected = sorted(set(state) - selected_names)
        if unexpected:
            raise PipelineError(
                "mono checkpoint contains unexpected tensors: "
                f"{unexpected}"
            )

    payload = bytearray(struct.pack("<HBBQ", _TZA_MAGIC, *_TZA_VERSION, 0))
    table: list[tuple[str, TensorSpec, int]] = []
    for name, spec in OFFICIAL_TENSOR_SPECS.items():
        tensor = state[prefix + name]
        shape = tuple(int(value) for value in tensor.shape)
        if shape != spec.shape:
            raise PipelineError(
                f"checkpoint tensor {prefix + name} shape mismatch: "
                f"got {shape}, expected {spec.shape}"
            )
        array = tensor.detach().cpu().to(dtype=torch.float32).numpy()
        if not np.isfinite(array).all():
            raise PipelineError(f"checkpoint tensor {prefix + name} is non-finite")
        encoded = np.asarray(array, dtype=_DTYPES[spec.dtype_code], order="C")
        _pad_tza(payload)
        offset = len(payload)
        payload.extend(encoded.tobytes(order="C"))
        table.append((name, spec, offset))

    _pad_tza(payload)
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

    target = Path(destination).resolve()
    if target.suffix.lower() != ".tza":
        raise PipelineError("native OIDN weight output must use the .tza suffix")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    temporary.write_bytes(payload)
    os.replace(temporary, target)
    return {
        "schema": NATIVE_WEIGHT_EXPORT_SCHEMA,
        "generated_at": utc_now(),
        "model_id": model_id,
        "mono_prefix": prefix,
        "output": {
            "path": str(target),
            "bytes": target.stat().st_size,
            "sha256": sha256_file(target),
        },
        "archive": {
            "format": "TZA",
            "version": list(_TZA_VERSION),
            "tensor_count": len(table),
            "dtype": "float16",
            "weight_layout": "oihw",
            "bias_layout": "x",
        },
    }


def export_checkpoint_mono_tza(
    checkpoint: str | Path,
    destination: str | Path,
    *,
    model_id: str | None = None,
) -> Path:
    """Strict checkpoint-to-TZA adapter used by the native Tauray runtime."""

    # Local imports avoid making safe checkpoint support a base dependency.
    from .io import load_checkpoint
    from .train import build_model, validate_checkpoint_model_config

    source = Path(checkpoint).resolve()
    state, metadata = load_checkpoint(source)
    tagged = metadata.get("model_id")
    selected = model_id or tagged
    if not isinstance(selected, str) or selected not in MODEL_IDS:
        raise PipelineError(
            "checkpoint must declare a registered model_id or receive one explicitly"
        )
    if tagged is not None and tagged != selected:
        raise PipelineError(
            f"checkpoint is tagged {tagged!r}, not requested {selected!r}"
        )
    _, model_config = build_model(selected)
    validate_checkpoint_model_config(
        selected,
        metadata,
        model_config,
        operation="native TZA export",
    )
    record = export_mono_state_tza(state, destination, model_id=selected)
    record["checkpoint"] = {
        "path": str(source),
        "bytes": source.stat().st_size,
        "sha256": sha256_file(source),
    }
    target = Path(destination).resolve()
    write_json(target.with_suffix(target.suffix + ".json"), record)
    return target


def _official_specs() -> "OrderedDict[str, TensorSpec]":
    layers = (
        ("enc_conv0", (32, 9, 3, 3), (32,)),
        ("enc_conv1", (32, 32, 3, 3), (32,)),
        ("enc_conv2", (48, 32, 3, 3), (48,)),
        ("enc_conv3", (64, 48, 3, 3), (64,)),
        ("enc_conv4", (80, 64, 3, 3), (80,)),
        ("enc_conv5a", (96, 80, 3, 3), (96,)),
        ("enc_conv5b", (96, 96, 3, 3), (96,)),
        ("dec_conv4a", (112, 160, 3, 3), (112,)),
        ("dec_conv4b", (112, 112, 3, 3), (112,)),
        ("dec_conv3a", (96, 160, 3, 3), (96,)),
        ("dec_conv3b", (96, 96, 3, 3), (96,)),
        ("dec_conv2a", (64, 128, 3, 3), (64,)),
        ("dec_conv2b", (64, 64, 3, 3), (64,)),
        ("dec_conv1a", (64, 73, 3, 3), (64,)),
        ("dec_conv1b", (32, 64, 3, 3), (32,)),
        ("dec_conv0", (3, 32, 3, 3), (3,)),
    )
    result: "OrderedDict[str, TensorSpec]" = OrderedDict()
    for name, weight_shape, bias_shape in layers:
        result[f"{name}.weight"] = TensorSpec(weight_shape, "oihw")
        result[f"{name}.bias"] = TensorSpec(bias_shape, "x")
    return result


OFFICIAL_TENSOR_SPECS: Mapping[str, TensorSpec] = MappingProxyType(
    _official_specs()
)


class _ByteReader:
    def __init__(self, data: bytes, offset: int = 0):
        self.data = data
        self.offset = offset

    def read(self, size: int, context: str) -> bytes:
        if size < 0 or self.offset + size > len(self.data):
            raise PipelineError(f"truncated TZA while reading {context}")
        value = self.data[self.offset : self.offset + size]
        self.offset += size
        return value

    def unpack(self, format_: str, context: str) -> tuple[Any, ...]:
        size = struct.calcsize(format_)
        try:
            return struct.unpack(format_, self.read(size, context))
        except struct.error as error:
            raise PipelineError(f"invalid TZA {context}: {error}") from error


def _parse_tza(data: bytes) -> tuple[tuple[int, int], OrderedDict[str, _TensorEntry]]:
    if len(data) < _TZA_HEADER_SIZE:
        raise PipelineError("TZA is shorter than its 12-byte header")
    reader = _ByteReader(data)
    magic, major, minor, table_offset = reader.unpack("<HBBQ", "header")
    if magic != _TZA_MAGIC:
        raise PipelineError(
            f"invalid TZA magic 0x{magic:04x}; expected 0x{_TZA_MAGIC:04x}"
        )
    if major != _TZA_VERSION[0]:
        raise PipelineError(
            f"unsupported TZA major version {major}; expected {_TZA_VERSION[0]}"
        )
    if (major, minor) != _TZA_VERSION:
        raise PipelineError(
            f"unexpected TZA version {major}.{minor}; expected 2.0"
        )
    if table_offset < _TZA_HEADER_SIZE or table_offset >= len(data):
        raise PipelineError(f"TZA table offset {table_offset} is outside the file")
    if table_offset % _TZA_ALIGNMENT:
        raise PipelineError("TZA table offset is not 64-byte aligned")

    reader.offset = table_offset
    (tensor_count,) = reader.unpack("<I", "tensor count")
    if tensor_count > _MAX_TENSOR_COUNT:
        raise PipelineError(f"implausible TZA tensor count: {tensor_count}")

    entries: OrderedDict[str, _TensorEntry] = OrderedDict()
    spans: list[tuple[int, int, str]] = []
    for index in range(tensor_count):
        (name_size,) = reader.unpack("<H", f"tensor {index} name length")
        if name_size == 0 or name_size > _MAX_NAME_BYTES:
            raise PipelineError(f"invalid TZA tensor {index} name length {name_size}")
        try:
            name = reader.read(name_size, f"tensor {index} name").decode("utf-8")
        except UnicodeDecodeError as error:
            raise PipelineError(f"tensor {index} has an invalid UTF-8 name") from error
        if name in entries:
            raise PipelineError(f"duplicate TZA tensor name: {name}")

        (ndims,) = reader.unpack("<B", f"tensor {name} rank")
        if ndims == 0 or ndims > 8:
            raise PipelineError(f"tensor {name} has invalid rank {ndims}")
        shape = tuple(
            reader.unpack("<I", f"tensor {name} dimension {axis}")[0]
            for axis in range(ndims)
        )
        if any(dimension == 0 for dimension in shape):
            raise PipelineError(f"tensor {name} has a zero dimension")
        try:
            layout = reader.read(ndims, f"tensor {name} layout").decode("ascii")
            dtype_code = reader.read(1, f"tensor {name} dtype").decode("ascii")
        except UnicodeDecodeError as error:
            raise PipelineError(f"tensor {name} has non-ASCII metadata") from error
        if dtype_code not in _DTYPES:
            raise PipelineError(
                f"tensor {name} uses unsupported TZA dtype code {dtype_code!r}"
            )
        (offset,) = reader.unpack("<Q", f"tensor {name} data offset")
        element_count = 1
        for dimension in shape:
            element_count *= dimension
        size_bytes = element_count * _DTYPES[dtype_code].itemsize
        end = offset + size_bytes
        if offset < _TZA_HEADER_SIZE or end > table_offset:
            raise PipelineError(
                f"tensor {name} data range [{offset}, {end}) is outside the data area"
            )
        if offset % _TZA_ALIGNMENT:
            raise PipelineError(f"tensor {name} data is not 64-byte aligned")
        entries[name] = _TensorEntry(
            shape=shape,
            layout=layout,
            dtype_code=dtype_code,
            offset=offset,
            size_bytes=size_bytes,
        )
        spans.append((offset, end, name))

    if reader.offset != len(data):
        raise PipelineError(
            f"TZA has {len(data) - reader.offset} unexpected bytes after its table"
        )
    for previous, current in zip(sorted(spans), sorted(spans)[1:]):
        if previous[1] > current[0]:
            raise PipelineError(
                f"TZA tensor data overlaps: {previous[2]} and {current[2]}"
            )
    return (major, minor), entries


def _validate_expected_digest(value: str) -> str:
    normalized = value.lower()
    if len(normalized) != 64 or any(
        character not in "0123456789abcdef" for character in normalized
    ):
        raise ValueError("expected_sha256 must be a 64-character hexadecimal digest")
    return normalized


def resolve_official_weight_path(
    path: str | Path | None = None,
    *,
    environ: Mapping[str, str] | None = None,
) -> Path:
    """Resolve a local archive without downloading or changing it.

    Resolution is deterministic: an explicit path wins, then
    ``TAURAY_STEREO_OIDN_WEIGHTS``.  A directory value is interpreted as
    containing ``rt_hdr_calb_cnrm.tza``.  There is deliberately no
    machine-specific fallback.
    """

    environment = os.environ if environ is None else environ
    candidate: str | Path
    source: str
    if path is not None:
        candidate = path
        source = "explicit path"
    elif environment.get(WEIGHT_PATH_ENV):
        candidate = environment[WEIGHT_PATH_ENV]
        source = WEIGHT_PATH_ENV
    else:
        raise PipelineError(
            "official OIDN cleanAux weights require an explicit path "
            f"(--initial-weights in the CLI) or {WEIGHT_PATH_ENV}"
        )

    resolved = Path(candidate).expanduser()
    if resolved.is_dir():
        resolved = resolved / OFFICIAL_WEIGHT_FILENAME
    if not resolved.is_file():
        raise PipelineError(
            f"official OIDN cleanAux archive was not found at {resolved} "
            f"(selected from {source}); provide the API path/CLI "
            f"--initial-weights or set {WEIGHT_PATH_ENV}"
        )
    return resolved.resolve(strict=True)


def _archive_record(
    path: Path,
    data: bytes,
    version: tuple[int, int],
    entries: Mapping[str, _TensorEntry],
    digest: str,
) -> dict[str, Any]:
    return {
        "schema": INITIALIZATION_SCHEMA,
        "status": "validated",
        "source": {
            "kind": "official-oidn-tza",
            "registry_id": OFFICIAL_WEIGHT_REGISTRY_ID,
            "path": str(path),
            "filename": path.name,
            "expected_filename": OFFICIAL_WEIGHT_FILENAME,
            "size_bytes": len(data),
            "sha256": digest,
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
            "version": list(version),
            "tensor_count": len(entries),
            "matched_tensor_count": len(OFFICIAL_TENSOR_SPECS),
            "missing_keys": [],
            "unexpected_keys": [],
            "source_dtype": "float16",
            "weight_layout": "oihw",
            "bias_layout": "x",
        },
        "application": None,
    }


def _validated_archive(
    path: str | Path | None,
    *,
    expected_sha256: str,
    expected_size: int,
) -> tuple[Path, bytes, OrderedDict[str, _TensorEntry], dict[str, Any]]:
    resolved = resolve_official_weight_path(path)
    data = resolved.read_bytes()
    if data.startswith(b"version https://git-lfs.github.com/spec/v1"):
        raise PipelineError(
            f"{resolved} is a Git LFS pointer, not the {OFFICIAL_WEIGHT_SIZE_BYTES}-byte "
            "OIDN archive; materialize the LFS object first"
        )
    if len(data) != expected_size:
        raise PipelineError(
            f"official OIDN archive size mismatch: got {len(data)}, "
            f"expected {expected_size} bytes"
        )
    expected_digest = _validate_expected_digest(expected_sha256)
    digest = hashlib.sha256(data).hexdigest()
    if digest != expected_digest:
        raise PipelineError(
            f"official OIDN archive SHA256 mismatch: got {digest}, "
            f"expected {expected_digest}"
        )

    version, entries = _parse_tza(data)
    actual_names = set(entries)
    expected_names = set(OFFICIAL_TENSOR_SPECS)
    missing = sorted(expected_names - actual_names)
    unexpected = sorted(actual_names - expected_names)
    if missing or unexpected or len(entries) != len(OFFICIAL_TENSOR_SPECS):
        raise PipelineError(
            "official OIDN archive must match exactly 32/32 mono tensors; "
            f"missing={missing}, unexpected={unexpected}, count={len(entries)}"
        )
    for name, expected in OFFICIAL_TENSOR_SPECS.items():
        actual = entries[name]
        if actual.shape != expected.shape:
            raise PipelineError(
                f"official tensor {name} shape mismatch: got {actual.shape}, "
                f"expected {expected.shape}"
            )
        if actual.layout != expected.layout:
            raise PipelineError(
                f"official tensor {name} layout mismatch: got {actual.layout!r}, "
                f"expected {expected.layout!r}"
            )
        if actual.dtype_code != expected.dtype_code:
            raise PipelineError(
                f"official tensor {name} dtype mismatch: got {actual.dtype_code!r}, "
                f"expected {expected.dtype_code!r} (float16)"
            )
    return resolved, data, entries, _archive_record(
        resolved, data, version, entries, digest
    )


def validate_official_weight_archive(
    path: str | Path | None = None,
    *,
    expected_sha256: str = OFFICIAL_WEIGHT_SHA256,
    expected_size: int = OFFICIAL_WEIGHT_SIZE_BYTES,
) -> dict[str, Any]:
    """Validate pinned provenance plus all 32 names, shapes, layouts and dtypes."""

    _, _, _, record = _validated_archive(
        path,
        expected_sha256=expected_sha256,
        expected_size=expected_size,
    )
    return record


_STEREO_STATE_COUNTS = {
    "decision": 23,
    "adapter": 10,
    "centered": 34,
    "centered_trunk": 17,
    "centered_trunk_fast": 17,
}


def _model_application(model_id: str) -> tuple[str, str, int]:
    components = model_components(model_id)
    if not components:
        return "OIDNBalancedUNet", "", 0
    if centered_trunk_split_scale(model_id) is not None:
        target_class = "CenteredTrunkStereoOIDN"
        stereo_count = _STEREO_STATE_COUNTS[
            "centered_trunk_fast"
            if model_id == "centered-trunk-h4-fast-splat"
            else "centered_trunk"
        ]
        return target_class, "mono.", stereo_count
    if components == {"decision"}:
        target_class = "DecisionRoutingStereoOIDN"
    elif components == {"adapter"}:
        target_class = "StereoAdapterOIDN"
    elif components == {"centered"}:
        target_class = "CenteredFeatureStereoOIDN"
    else:
        target_class = "ComposedStereoOIDN"
    stereo_count = sum(_STEREO_STATE_COUNTS[name] for name in components)
    return target_class, "mono.", stereo_count


_MODEL_APPLICATIONS: Mapping[str, tuple[str, str, int]] = MappingProxyType(
    {model_id: _model_application(model_id) for model_id in MODEL_IDS}
)


def _metadata_error(field: str, actual: Any, expected: Any) -> PipelineError:
    return PipelineError(
        f"invalid official OIDN initialization metadata at {field}: "
        f"got {actual!r}, expected {expected!r}"
    )


def _require_mapping(container: Mapping[str, Any], field: str) -> Mapping[str, Any]:
    value = container.get(field)
    if not isinstance(value, Mapping):
        raise _metadata_error(field, value, "mapping")
    return value


def _require_equal(
    container: Mapping[str, Any], field: str, expected: Any, *, prefix: str = ""
) -> None:
    actual = container.get(field)
    if actual != expected:
        raise _metadata_error(f"{prefix}{field}", actual, expected)


def validate_official_initialization_record(
    record: Mapping[str, Any],
    *,
    model_id: str | None = None,
) -> dict[str, Any]:
    """Validate saved initializer metadata without reopening the TZA archive.

    This is the resume/evaluate/export gate.  It binds metadata to the pinned
    cleanAux registry entry, exact 32/32 archive and target coverage, and the
    model-specific backbone prefix.  The returned copy is JSON-normalized and
    therefore safe to embed in manifests and safetensors sidecars.
    """

    if not isinstance(record, Mapping):
        raise _metadata_error("record", record, "mapping")
    try:
        normalized = json.loads(json.dumps(record, sort_keys=True))
    except (TypeError, ValueError) as error:
        raise PipelineError(
            f"official OIDN initialization metadata is not JSON-serializable: {error}"
        ) from error
    if not isinstance(normalized, dict):
        raise _metadata_error("record", normalized, "mapping")

    _require_equal(normalized, "schema", INITIALIZATION_SCHEMA)
    _require_equal(normalized, "status", "applied")
    source = _require_mapping(normalized, "source")
    _require_equal(source, "kind", "official-oidn-tza", prefix="source.")
    _require_equal(
        source,
        "registry_id",
        OFFICIAL_WEIGHT_REGISTRY_ID,
        prefix="source.",
    )
    _require_equal(
        source, "filename", OFFICIAL_WEIGHT_FILENAME, prefix="source."
    )
    _require_equal(
        source,
        "expected_filename",
        OFFICIAL_WEIGHT_FILENAME,
        prefix="source.",
    )
    _require_equal(
        source,
        "size_bytes",
        OFFICIAL_WEIGHT_SIZE_BYTES,
        prefix="source.",
    )
    _require_equal(
        source, "sha256", OFFICIAL_WEIGHT_SHA256, prefix="source."
    )
    _require_equal(source, "url", OFFICIAL_WEIGHT_URL, prefix="source.")
    source_path = source.get("path")
    if not isinstance(source_path, str) or not source_path:
        raise _metadata_error("source.path", source_path, "non-empty string")

    oidn = _require_mapping(normalized, "oidn")
    for field, expected in (
        ("version", OIDN_VERSION),
        ("source_commit", OIDN_SOURCE_COMMIT),
        ("weights_commit", OIDN_WEIGHTS_COMMIT),
        ("filter", "RT"),
        ("features", ["hdr", "clean_albedo", "clean_normal"]),
    ):
        _require_equal(oidn, field, expected, prefix="oidn.")

    license_record = _require_mapping(normalized, "license")
    _require_equal(license_record, "spdx", "Apache-2.0", prefix="license.")
    _require_equal(
        license_record, "url", OFFICIAL_LICENSE_URL, prefix="license."
    )

    archive = _require_mapping(normalized, "archive")
    for field, expected in (
        ("format", "TZA"),
        ("version", [2, 0]),
        ("tensor_count", 32),
        ("matched_tensor_count", 32),
        ("missing_keys", []),
        ("unexpected_keys", []),
        ("source_dtype", "float16"),
        ("weight_layout", "oihw"),
        ("bias_layout", "x"),
    ):
        _require_equal(archive, field, expected, prefix="archive.")

    application = _require_mapping(normalized, "application")
    for field, expected in (
        ("target_tensor_count", 32),
        ("matched_tensor_count", 32),
        ("missing_keys", []),
        ("unexpected_keys", []),
        ("source_dtype", "float16"),
        ("stereo_state_preserved_bitwise", True),
    ):
        _require_equal(application, field, expected, prefix="application.")

    if model_id is not None:
        if model_id not in _MODEL_APPLICATIONS:
            raise PipelineError(
                f"unknown model id {model_id!r} for official initialization metadata"
            )
        expected_class, expected_prefix, stereo_count = _MODEL_APPLICATIONS[model_id]
        for field, expected in (
            ("target_class", expected_class),
            ("target_prefix", expected_prefix),
            ("stereo_tensor_count", stereo_count),
        ):
            _require_equal(application, field, expected, prefix="application.")
    else:
        target_class = application.get("target_class")
        target_prefix = application.get("target_prefix")
        stereo_count = application.get("stereo_tensor_count")
        valid_applications = set(_MODEL_APPLICATIONS.values())
        if (target_class, target_prefix, stereo_count) not in valid_applications:
            raise _metadata_error(
                "application.(target_class,target_prefix,stereo_tensor_count)",
                (target_class, target_prefix, stereo_count),
                sorted(valid_applications),
            )

    target_dtypes = application.get("target_dtypes")
    if (
        not isinstance(target_dtypes, list)
        or not target_dtypes
        or not all(isinstance(value, str) and value for value in target_dtypes)
    ):
        raise _metadata_error(
            "application.target_dtypes", target_dtypes, "non-empty string list"
        )
    return normalized


def official_initialization_identity(record: Mapping[str, Any]) -> dict[str, Any]:
    """Return a stable cross-model lineage identity and its canonical hash.

    The identity intentionally excludes the absolute local path and all target
    model/application fields, allowing every registered model to prove that
    they started from the same registered official source.
    """

    normalized = validate_official_initialization_record(record)
    source = normalized["source"]
    oidn = normalized["oidn"]
    archive = normalized["archive"]
    license_record = normalized["license"]
    payload = {
        "schema": "tauray.stereo-oidn.oidn-lineage.v1",
        "source": {
            "kind": source["kind"],
            "registry_id": source["registry_id"],
            "expected_filename": source["expected_filename"],
            "size_bytes": source["size_bytes"],
            "sha256": source["sha256"],
        },
        "oidn": dict(oidn),
        "license": dict(license_record),
        "archive": dict(archive),
    }
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return {**payload, "identity_sha256": hashlib.sha256(encoded).hexdigest()}


def _select_mono_backbone(model: Any) -> tuple[Any, str]:
    try:
        from .models import OIDNBalancedUNet
    except ImportError as error:  # pragma: no cover - train extra is required
        raise PipelineError(
            "official OIDN weight application requires the train dependencies"
        ) from error

    if isinstance(model, OIDNBalancedUNet):
        return model, ""
    mono = getattr(model, "mono", None)
    if isinstance(mono, OIDNBalancedUNet):
        return mono, "mono."
    raise PipelineError(
        "official OIDN weights can only initialize OIDNBalancedUNet or a "
        "stereo wrapper whose .mono is OIDNBalancedUNet"
    )


def apply_official_mono_weights(
    model: Any,
    path: str | Path | None = None,
    *,
    expected_sha256: str = OFFICIAL_WEIGHT_SHA256,
    expected_size: int = OFFICIAL_WEIGHT_SIZE_BYTES,
) -> dict[str, Any]:
    """Strictly initialize a mono backbone and preserve every stereo tensor.

    The source archive is decoded as FP16 and ``load_state_dict`` performs the
    normal destination-dtype conversion.  Validation of the complete source
    and destination schemas happens before the first parameter is modified.
    """

    _, data, entries, record = _validated_archive(
        path,
        expected_sha256=expected_sha256,
        expected_size=expected_size,
    )
    backbone, target_prefix = _select_mono_backbone(model)
    target_state = backbone.state_dict()
    target_names = set(target_state)
    expected_names = set(OFFICIAL_TENSOR_SPECS)
    missing_target = sorted(expected_names - target_names)
    unexpected_target = sorted(target_names - expected_names)
    if missing_target or unexpected_target or len(target_state) != 32:
        raise PipelineError(
            "target mono backbone does not match the official 32-tensor schema; "
            f"missing={missing_target}, unexpected={unexpected_target}, "
            f"count={len(target_state)}"
        )
    for name, expected in OFFICIAL_TENSOR_SPECS.items():
        if tuple(target_state[name].shape) != expected.shape:
            raise PipelineError(
                f"target mono tensor {name} shape mismatch: "
                f"got {tuple(target_state[name].shape)}, expected {expected.shape}"
            )

    complete_state = model.state_dict()
    stereo_keys = (
        [name for name in complete_state if not name.startswith(target_prefix)]
        if target_prefix
        else []
    )
    stereo_before = {
        name: complete_state[name].detach().cpu().clone() for name in stereo_keys
    }

    try:
        import torch
    except ImportError as error:  # pragma: no cover - train extra is required
        raise PipelineError(
            "official OIDN weight application requires torch (install the train extra)"
        ) from error
    source_state: "OrderedDict[str, Any]" = OrderedDict()
    for name in OFFICIAL_TENSOR_SPECS:
        entry = entries[name]
        source = np.frombuffer(
            data,
            dtype=_DTYPES[entry.dtype_code],
            count=int(np.prod(entry.shape, dtype=np.int64)),
            offset=entry.offset,
        ).reshape(entry.shape)
        if not np.isfinite(source).all():
            raise PipelineError(f"official tensor {name} contains non-finite values")
        # Copy makes the tensor writable and independent from the archive bytes.
        source_state[name] = torch.from_numpy(source.copy())

    incompatible = backbone.load_state_dict(source_state, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise PipelineError(
            "strict official mono load unexpectedly returned incompatible keys: "
            f"missing={incompatible.missing_keys}, "
            f"unexpected={incompatible.unexpected_keys}"
        )

    complete_after = model.state_dict()
    stereo_preserved = all(
        torch.equal(stereo_before[name], complete_after[name].detach().cpu())
        for name in stereo_keys
    )
    if not stereo_preserved:
        raise PipelineError("official mono initialization changed stereo-only state")

    record["status"] = "applied"
    record["application"] = {
        "target_class": type(model).__name__,
        "target_prefix": target_prefix,
        "target_tensor_count": len(target_state),
        "matched_tensor_count": len(source_state),
        "missing_keys": [],
        "unexpected_keys": [],
        "source_dtype": "float16",
        "target_dtypes": sorted({str(tensor.dtype) for tensor in target_state.values()}),
        "stereo_tensor_count": len(stereo_keys),
        "stereo_state_preserved_bitwise": stereo_preserved,
    }
    return record


__all__ = [
    "DEFAULT_LOCAL_PATH",
    "INITIALIZATION_SCHEMA",
    "NATIVE_WEIGHT_EXPORT_SCHEMA",
    "OFFICIAL_TENSOR_SPECS",
    "OFFICIAL_LICENSE_URL",
    "OFFICIAL_WEIGHT_FILENAME",
    "OFFICIAL_WEIGHT_REGISTRY_ID",
    "OFFICIAL_WEIGHT_SHA256",
    "OFFICIAL_WEIGHT_SIZE_BYTES",
    "OFFICIAL_WEIGHT_URL",
    "OIDN_SOURCE_COMMIT",
    "OIDN_VERSION",
    "OIDN_WEIGHTS_COMMIT",
    "TensorSpec",
    "WEIGHT_PATH_ENV",
    "apply_official_mono_weights",
    "export_checkpoint_mono_tza",
    "export_mono_state_tza",
    "official_initialization_identity",
    "resolve_official_weight_path",
    "validate_official_weight_archive",
    "validate_official_initialization_record",
]
