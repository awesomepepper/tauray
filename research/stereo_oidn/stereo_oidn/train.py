"""Deterministic training entry point for all registered experiment models."""

from __future__ import annotations

from contextlib import nullcontext
import json
import os
import random
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

from . import (
    ALL_MODEL_IDS,
    MODEL_IDS,
    centered_route_mode,
    centered_trunk_geometry_scales,
    centered_trunk_split_scale,
    model_components,
)
from .dataset import (
    DatasetFields,
    StereoDataset,
    stereo_collate_torch,
    verify_dataset_archives,
)
from .io import (
    DATASET_SCHEMA,
    TRAIN_SCHEMA,
    PipelineError,
    file_record,
    load_checkpoint,
    load_training_state,
    provenance,
    read_json,
    read_manifest,
    save_checkpoint,
    save_training_state,
    sha256_json,
    verify_file_record,
    write_manifest,
)
from .oidn_weights import (
    OFFICIAL_WEIGHT_REGISTRY_ID,
    apply_official_mono_weights,
    validate_official_initialization_record,
    validate_official_weight_archive,
)


BUNDLE_GEOMETRY_FIELDS = (
    "target_to_source_grid",
    "target_to_source_mask",
    "eye_to_center_grid",
    "eye_to_center_mask",
    "center_to_eye_grid",
    "center_to_eye_mask",
    "eye_to_center_splat",
    "eye_to_center_splat_mask",
    "depth",
    "gate_features",
)
AUX_GEOMETRY_FIELDS = (
    "stereo_safe_mask",
    "risk_mask",
    "target_to_source_tap_weights",
    "target_to_source_tap_validity",
    "target_to_source_coverage",
    "target_to_source_confidence",
)
GEOMETRY_FIELDS = BUNDLE_GEOMETRY_FIELDS + AUX_GEOMETRY_FIELDS
DEFAULT_INPUT_CONTRACT = {
    "public_io": "linear_hdr",
    "color_transfer": "oidn-pu2-v2.5.1",
    "peak_luminance": 100.0,
    "exposure_convention": "unity_linear_exposure_no_autoexposure",
    "peak_luminance_role": "compatibility_scale_100_means_multiplier_1",
    "albedo": "finite_clamp_0_1",
    "normal": "finite_unit_or_zero_clip_minus1_1_then_remap_0_1",
    "target": "linear_hdr_encoded_to_normalized_oidn_pu2_clamp_max_1_for_loss",
    "network_output": "normalized_oidn_pu2_clamp_min_0_then_decode_to_linear_hdr",
    "loss_domain": "normalized_OIDN_PU2_target_clamp_max1_0.16_L1_plus_0.84_MS_SSIM",
}
OIDN_UPSTREAM = {
    "version": "2.5.1",
    "commit": "6602ee2ca38a1a2a02135beed8f6e68eed630180",
    "color_transfer": "oidn-pu2-v2.5.1",
}


def _official_initializer_config(training: Mapping[str, Any]) -> dict[str, Any]:
    """Validate the pinned, local-only official initializer configuration."""

    value = training.get("official_initializer")
    if not isinstance(value, Mapping):
        raise PipelineError(
            "training.official_initializer must be a mapping that requires the "
            "pinned OIDN 2.5.1 cleanAux initializer"
        )
    initializer = dict(value)
    if initializer.get("required") is not True:
        raise PipelineError("training.official_initializer.required must be true")
    registry_id = initializer.get("registry_id")
    if registry_id != OFFICIAL_WEIGHT_REGISTRY_ID:
        raise PipelineError(
            "training.official_initializer.registry_id does not match the pinned "
            f"registry entry: got {registry_id!r}, expected "
            f"{OFFICIAL_WEIGHT_REGISTRY_ID!r}"
        )
    configured_path = initializer.get("path")
    if configured_path is not None and (
        not isinstance(configured_path, str) or not configured_path.strip()
    ):
        raise PipelineError(
            "training.official_initializer.path must be a non-empty local path"
        )
    return initializer


def _require_resume_initialization(
    metadata: Mapping[str, Any], model_id: str, registry_id: str
) -> dict[str, Any]:
    """Authenticate saved lineage without reopening the original TZA archive."""

    record = metadata.get("initialization")
    if not isinstance(record, Mapping):
        raise PipelineError(
            "resume checkpoint has no official OIDN initialization lineage"
        )
    normalized = validate_official_initialization_record(record, model_id=model_id)
    if normalized["source"]["registry_id"] != registry_id:
        raise PipelineError(
            "resume checkpoint official initializer registry_id does not match "
            "the training configuration"
        )
    return normalized
EXACT_REQUIRED_MAPS = (
    "eye_to_center_grid",
    "eye_to_center_mask",
    "center_to_eye_grid",
    "center_to_eye_mask",
)
SPLAT_REQUIRED_MAPS = (
    "eye_to_center_splat",
    "eye_to_center_splat_mask",
    "center_to_eye_grid",
    "center_to_eye_mask",
    "depth",
)

_TARGET_ROUTE_FIELDS = frozenset(
    {"target_to_source_grid", "target_to_source_mask"}
)
_CENTER_EXACT_FIELDS = frozenset(
    {"eye_to_center_grid", "eye_to_center_mask"}
)
_CENTER_SPLAT_FIELDS = frozenset(
    {"eye_to_center_splat", "eye_to_center_splat_mask", "depth"}
)
_CENTER_RETURN_FIELDS = frozenset(
    {"center_to_eye_grid", "center_to_eye_mask"}
)
_STEREO_VETO_FIELDS = frozenset({"stereo_safe_mask", "risk_mask"})
TRAIN_GEOMETRY_FIELDS: dict[str, frozenset[str]] = {}
for _model_id in MODEL_IDS:
    # Mono still needs correspondence and the safe mask for the residual
    # binocular-consistency loss used by the formal training profile.
    _fields = _TARGET_ROUTE_FIELDS | {"stereo_safe_mask"}
    _components = model_components(_model_id)
    if _components:
        _fields = _fields | _STEREO_VETO_FIELDS
    _route_mode = centered_route_mode(_model_id)
    if _route_mode == "exact":
        _fields = _fields | _CENTER_EXACT_FIELDS | _CENTER_RETURN_FIELDS
    elif _route_mode == "splat":
        _fields = _fields | _CENTER_SPLAT_FIELDS | _CENTER_RETURN_FIELDS
    TRAIN_GEOMETRY_FIELDS[_model_id] = frozenset(_fields)
_TRAIN_SAMPLE_FIELDS = frozenset({"color", "albedo", "normal"})
_TRAIN_STATIC_FIELDS = frozenset({"target"})


def training_geometry_fields(model_id: str) -> frozenset[str]:
    """Return the exact forward/loss geometry closure for a model."""

    if model_id in ("centered-trunk-h16-h16-scf-splat", "centered-trunk-h16-h16-scf-local-direct-splat"):
        raise PipelineError("SCF-H16 requires a depth/camera-aware SCFGeometry loader")
    if model_id in ("centered-trunk-h4-h4-scf-local-direct-splat", "centered-trunk-h4-h4-scf-local-residual-splat", "centered-trunk-h8-h8-scf-splat", "centered-trunk-h8-h8-scf-local-direct-splat", "centered-trunk-h1-h1-scf-splat", "centered-trunk-h1-h1-scf-local-direct-splat", "centered-trunk-h4-h2-scf-splat", "centered-trunk-h4-h4-scf-splat", "centered-trunk-h2-h2-scf-splat", "centered-trunk-h2-h2-scf-local-direct-splat"):
        raise PipelineError(
            "SCF-OIDN requires a depth/camera-aware loader building SCFGeometry; "
            "the legacy PA NPZ geometry loader is not compatible"
        )
    try:
        return TRAIN_GEOMETRY_FIELDS[model_id]
    except KeyError as error:
        raise PipelineError(f"unknown training model id: {model_id!r}") from error


def training_cross_eye_modes(
    model_id: str,
    configured: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Return an explicit, resume-stable training intervention contract."""

    if model_id not in ALL_MODEL_IDS:
        raise PipelineError(f"unknown training model id: {model_id!r}")
    from .models import normalize_cross_eye_modes

    components = tuple(
        name
        for name in ("decision", "adapter", "centered")
        if name in model_components(model_id)
    )
    try:
        return normalize_cross_eye_modes(
            configured, components, allow_source_only=False
        )
    except (TypeError, ValueError) as error:
        raise PipelineError(f"invalid training.cross_eye_modes: {error}") from error


def _archive_field_names(
    dataset_path: Path, record: Mapping[str, Any], scope: str
) -> frozenset[str]:
    """Read only an NPZ directory to resolve the legacy archive layout."""

    path = Path(str(record.get("path", "")))
    if not path.is_absolute():
        path = dataset_path.parent / path
    path = path.resolve()
    try:
        with np.load(path, allow_pickle=False) as archive:
            return frozenset(archive.files)
    except (OSError, ValueError) as error:
        raise PipelineError(f"cannot inspect legacy {scope} archive {path}: {error}") from error


def training_dataset_fields(
    dataset_path: str | Path,
    manifest: Mapping[str, Any],
    model_id: str,
    *,
    splits: Iterable[str] = ("train", "validation"),
) -> DatasetFields:
    """Resolve a strict archive projection for synchronous or legacy data.

    Synchronous captures have a fixed three-archive contract. Legacy captures
    put albedo, normal, and any available target-eye geometry in the static
    archive and keep color in the sample archive. The latter is inspected once
    so old/minimal manifests retain their previous optional-geometry behavior.
    """

    source = Path(dataset_path).resolve()
    selected_splits = frozenset(str(split) for split in splits)
    samples = [
        sample
        for sample in manifest.get("samples", [])
        if str(sample.get("split")) in selected_splits
    ]
    if not samples:
        # StereoDataset will retain the existing, more specific empty-split
        # diagnostic. A projection still has to be well-defined here.
        return DatasetFields(
            static=_TRAIN_STATIC_FIELDS,
            geometry=training_geometry_fields(model_id),
            sample=_TRAIN_SAMPLE_FIELDS,
        )

    geometry_presence = [
        isinstance(sample.get("geometry_archive"), Mapping) for sample in samples
    ]
    if any(geometry_presence) and not all(geometry_presence):
        raise PipelineError(
            "training split mixes synchronous and legacy archive layouts"
        )
    geometry_fields = training_geometry_fields(model_id)
    if all(geometry_presence):
        return DatasetFields(
            static=_TRAIN_STATIC_FIELDS,
            geometry=geometry_fields,
            sample=_TRAIN_SAMPLE_FIELDS,
        )

    representative = samples[0]
    static_record = representative.get("static_archive")
    sample_record = representative.get("sample_archive")
    if not isinstance(static_record, Mapping) or not isinstance(sample_record, Mapping):
        raise PipelineError("legacy training sample has invalid archive records")
    static_names = _archive_field_names(source, static_record, "static")
    sample_names = _archive_field_names(source, sample_record, "sample")
    desired = (
        _TRAIN_STATIC_FIELDS | _TRAIN_SAMPLE_FIELDS | geometry_fields
    )
    static_fields = desired.intersection(static_names)
    sample_fields = desired.intersection(sample_names)
    available = static_fields | sample_fields
    required_inputs = _TRAIN_STATIC_FIELDS | _TRAIN_SAMPLE_FIELDS
    missing = sorted(required_inputs.difference(available))
    if missing:
        raise PipelineError(
            "legacy training archives are missing model inputs: "
            + ", ".join(missing)
        )
    return DatasetFields(
        static=static_fields,
        geometry=frozenset(),
        sample=sample_fields,
    )


def _training_loader_options(
    *, batch_size: int, workers: int, pin_memory: bool
) -> dict[str, Any]:
    options: dict[str, Any] = {
        "batch_size": batch_size,
        "num_workers": workers,
        "collate_fn": stereo_collate_torch,
        "pin_memory": pin_memory,
    }
    # PyTorch rejects persistent_workers=True with num_workers=0.
    if workers > 0:
        options["persistent_workers"] = True
    return options


def _distributed_environment(
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Parse the standard torchrun environment without importing torch."""

    source = os.environ if environ is None else environ

    def integer(name: str, default: int) -> int:
        raw = source.get(name)
        if raw is None:
            return default
        try:
            return int(raw)
        except ValueError as error:
            raise PipelineError(
                f"distributed environment {name} must be an integer, got {raw!r}"
            ) from error

    world_size = integer("WORLD_SIZE", 1)
    rank = integer("RANK", 0)
    local_rank = integer("LOCAL_RANK", 0)
    local_world_size = integer("LOCAL_WORLD_SIZE", world_size)
    if world_size < 1:
        raise PipelineError("distributed WORLD_SIZE must be at least one")
    if not 0 <= rank < world_size:
        raise PipelineError(
            f"distributed RANK {rank} is outside WORLD_SIZE {world_size}"
        )
    if local_world_size < 1:
        raise PipelineError("distributed LOCAL_WORLD_SIZE must be at least one")
    if not 0 <= local_rank < local_world_size:
        raise PipelineError(
            "distributed LOCAL_RANK is outside LOCAL_WORLD_SIZE: "
            f"{local_rank} vs {local_world_size}"
        )
    return {
        "enabled": world_size > 1,
        "world_size": world_size,
        "rank": rank,
        "local_rank": local_rank,
        "local_world_size": local_world_size,
    }


def _distributed_training_contract(
    launch: Mapping[str, Any],
    *,
    batch_size: int,
    backend: str | None,
    gradient_accumulation_steps: int = 1,
) -> dict[str, Any]:
    """Return the checkpointed data/gradient semantics of this launch."""

    enabled = bool(launch["enabled"])
    world_size = int(launch["world_size"])
    accumulation_steps = int(gradient_accumulation_steps)
    if accumulation_steps < 1:
        raise PipelineError("gradient accumulation steps must be at least one")
    return {
        "enabled": enabled,
        "backend": backend if enabled else None,
        "world_size": world_size,
        "local_world_size": int(launch["local_world_size"]),
        "per_rank_batch_size": int(batch_size),
        "gradient_accumulation_steps": accumulation_steps,
        "global_batch_size": int(batch_size) * world_size * accumulation_steps,
        "sampler": (
            "torch.utils.data.DistributedSampler" if enabled else "single-process"
        ),
        "gradient_reduction": "mean" if enabled else None,
        "checkpoint_writer_rank": 0,
        "epoch_seed_formula": (
            "training_seed + epoch * world_size + rank" if enabled else None
        ),
    }


def _require_resume_distributed_contract(
    metadata: Mapping[str, Any], current: Mapping[str, Any]
) -> None:
    """Reject accidental world-size or effective-batch changes on DDP resume."""

    recorded = metadata.get("distributed")
    if recorded is None:
        # Legacy single-process checkpoints predate this authenticated field.
        return
    if not isinstance(recorded, Mapping):
        raise PipelineError("resume checkpoint distributed contract is invalid")
    compared = (
        "enabled",
        "backend",
        "world_size",
        "per_rank_batch_size",
        "gradient_accumulation_steps",
        "global_batch_size",
        "sampler",
        "gradient_reduction",
        "epoch_seed_formula",
    )

    def recorded_value(name: str) -> Any:
        # Contracts written before accumulation support implicitly used one step.
        if name == "gradient_accumulation_steps":
            return recorded.get(name, 1)
        return recorded.get(name)

    mismatches = [
        name for name in compared if recorded_value(name) != current.get(name)
    ]
    if mismatches:
        raise PipelineError(
            "resume checkpoint distributed contract does not match: "
            + ", ".join(mismatches)
        )


def _require_resume_dataset_projection(
    metadata: Mapping[str, Any], dataset_projection: Mapping[str, Any]
) -> None:
    if metadata.get("dataset_projection") != dict(dataset_projection):
        raise PipelineError(
            "resume checkpoint dataset projection is missing or does not match"
        )


def resolve_model_output_root(value: str | Path, model_id: str) -> Path:
    """Resolve the sole supported run-directory placeholder without ``format``.

    Model IDs come from the fixed registry, and literal replacement avoids
    allowing arbitrary format fields or attribute/index traversal in a config.
    """

    if model_id not in ALL_MODEL_IDS:
        raise PipelineError(f"unknown model id in output path: {model_id!r}")
    rendered = str(value).replace("{model_id}", model_id)
    if "{" in rendered or "}" in rendered:
        raise PipelineError(
            "training output_root supports only the {model_id} placeholder"
        )
    return Path(rendered).resolve()


def resolve_checkpoint_model_id(
    requested: str | None,
    metadata: Mapping[str, Any],
    *,
    operation: str,
) -> str:
    """Require an unambiguous, exact model/checkpoint identity match."""

    recorded = metadata.get("model_id")
    if not isinstance(recorded, str) or recorded not in ALL_MODEL_IDS:
        raise PipelineError(f"{operation} checkpoint has no valid model_id metadata")
    if requested is not None and str(requested) != recorded:
        raise PipelineError(
            f"{operation} model_id mismatch: requested {requested!r}, "
            f"checkpoint records {recorded!r}"
        )
    return recorded


def validate_checkpoint_model_config(
    model_id: str,
    metadata: Mapping[str, Any],
    expected: Mapping[str, Any],
    *,
    operation: str,
) -> None:
    """Bind new performance variants to their recorded architecture config.

    Canonical warm-start training appends provenance to ``model_config``, so
    consumers compare the base architecture fields as a subset while also
    authenticating the complete recorded configuration with its stored hash.
    Older model families retain their existing metadata compatibility; the
    new fast variant always requires both records.
    """

    required = model_id in {
        "centered-trunk-h16-h16-scf-local-direct-splat",
        "centered-trunk-h16-h16-scf-splat",
        "centered-trunk-h4-h4-scf-local-direct-splat",
        "centered-trunk-h4-h4-scf-local-residual-splat",
        "centered-trunk-h8-h8-scf-splat",
        "centered-trunk-h8-h8-scf-local-direct-splat",
        "centered-trunk-h1-h1-scf-splat",
        "centered-trunk-h1-h1-scf-local-direct-splat",
        "centered-trunk-h2-h2-scf-local-direct-splat",
        "centered-trunk-h2-h2-scf-splat",
        "centered-trunk-h4-h2-scf-splat",
        "centered-trunk-h4-fast-splat",
        "centered-trunk-h4-h2-splat",
        "centered-trunk-h4-h2-compact-splat",
        "centered-trunk-h4-h2-pa-splat",
    }
    recorded = metadata.get("model_config")
    recorded_hash = metadata.get("model_config_sha256")
    if not isinstance(recorded, Mapping):
        if isinstance(recorded_hash, str):
            if recorded_hash != sha256_json(dict(expected)):
                raise PipelineError(
                    f"{operation} checkpoint model configuration does not match"
                )
            return
        if required:
            raise PipelineError(
                f"{operation} checkpoint has no model_config for {model_id!r}"
            )
        return
    if not isinstance(recorded_hash, str):
        if required:
            raise PipelineError(
                f"{operation} checkpoint has no model_config_sha256 for "
                f"{model_id!r}"
            )
        return
    elif recorded_hash != sha256_json(dict(recorded)):
        raise PipelineError(
            f"{operation} checkpoint model_config_sha256 is invalid"
        )
    mismatched = [
        name for name, value in expected.items() if recorded.get(name) != value
    ]
    if mismatched:
        raise PipelineError(
            f"{operation} checkpoint architecture configuration does not match "
            + ", ".join(sorted(mismatched))
        )


def validate_dataset_for_model(
    dataset_path: str | Path,
    model_id: str,
    *,
    splits: tuple[str, ...] | None = None,
    archives_authenticated: bool = False,
) -> dict[str, Any]:
    """Fail early when a centered route is unavailable or incomplete.

    ``archives_authenticated`` is only for a caller that has already run
    :func:`verify_dataset_archives` over the same split. It skips the duplicate
    digest but still opens every unique geometry archive and checks its members.
    """

    manifest_path = Path(dataset_path).resolve()
    manifest = read_manifest(manifest_path, DATASET_SCHEMA)
    route_mode = centered_route_mode(model_id)
    if route_mode is None:
        return manifest
    samples = [
        sample for sample in manifest.get("samples", [])
        if splits is None or str(sample.get("split")) in splits
    ]
    if route_mode == "exact":
        scenes = sorted({str(sample.get("scene")) for sample in samples})
        capability = manifest.get("geometry_contract", {}).get(
            "exact_center_available", {}
        )
        if isinstance(capability, Mapping):
            per_scene = {
                str(name): bool(value)
                for name, value in dict(capability.get("per_scene", {})).items()
            }
            all_available = bool(capability.get("all", False))
        else:
            # A legacy scalar cannot prove per-scene completeness.
            per_scene = {}
            all_available = False
        unavailable = [scene for scene in scenes if not per_scene.get(scene, False)]
        if unavailable or (splits is None and not all_available):
            detail = ", ".join(unavailable) if unavailable else "dataset-wide contract"
            raise PipelineError(
                f"{model_id} requires offline midpoint maps for every "
                f"selected scene; unavailable: {detail}"
            )
        required_maps = EXACT_REQUIRED_MAPS
        route_label = "exact"
    else:
        required_maps = SPLAT_REQUIRED_MAPS
        route_label = "splat"
    checked: set[Path] = set()
    for sample in samples:
        record = sample.get("geometry_archive")
        if not isinstance(record, Mapping):
            raise PipelineError(
                f"{model_id} requires a per-sample geometry_archive; legacy or "
                "incomplete centered data is unsupported for sample "
                f"{sample.get('id')!r}"
            )
        if archives_authenticated:
            archive = Path(str(record.get("path", "")))
            if not archive.is_absolute():
                archive = manifest_path.parent / archive
            archive = archive.resolve()
            if not archive.is_file():
                raise PipelineError(
                    f"authenticated geometry archive is missing: {archive}"
                )
        else:
            archive = verify_file_record(record, manifest_path.parent)
        if archive in checked:
            continue
        checked.add(archive)
        try:
            with np.load(archive, allow_pickle=False) as values:
                missing = [name for name in required_maps if name not in values]
        except (OSError, ValueError) as error:
            raise PipelineError(
                f"cannot inspect {route_label} geometry archive {archive}: {error}"
            ) from error
        if missing:
            raise PipelineError(
                f"{route_label} geometry archive {archive} is missing maps: {missing}"
            )
    return manifest


def build_model(model_id: str) -> tuple[Any, dict[str, Any]]:
    """Build against either a future core factory or the current class API."""

    if model_id not in ALL_MODEL_IDS:
        raise PipelineError(f"unknown model id {model_id!r}; expected one of {ALL_MODEL_IDS}")
    from . import models

    if model_id == "centered-trunk-h2-h2-scf-local-direct-splat":
        from .scf_h2_localskip_model import H2LocalSkipDirectOIDN
        return H2LocalSkipDirectOIDN(), dict(
            model_id=model_id, architecture="scf-h2-local-direct-v1", route_mode="splat",
            geometry_contract="scf-physical-center-v1", centering_scale=2, branching_scale=2,
            source_channels=32, return_channels=64, native_skip="pool1,raw-input",
            fusion="96-64-64", residual=False, private_deep_trunks=0)
    if model_id == "centered-trunk-h1-h1-scf-local-direct-splat":
        from .scf_h1_localskip_model import H1LocalSkipDirectOIDN
        return H1LocalSkipDirectOIDN(), dict(
            model_id=model_id, architecture="scf-h1-local-direct-v1", route_mode="splat",
            geometry_contract="scf-physical-center-v1", centering_scale=1, branching_scale=1,
            source_channels=32, return_channels=64, native_skip="enc_conv1_relu,raw-input",
            fusion="96-64-64", residual=False, private_deep_trunks=0)
    if model_id in ("centered-trunk-h4-h4-scf-local-direct-splat", "centered-trunk-h4-h4-scf-local-residual-splat"):
        from .scf_h4_localskip_model import H4LocalSkipDirectOIDN, H4LocalSkipResidualOIDN, DIRECT_ID
        cls = H4LocalSkipDirectOIDN if model_id == DIRECT_ID else H4LocalSkipResidualOIDN
        return cls(), dict(model_id=model_id, architecture="scf-h4-local-skip-v1", route_mode="splat",
                          geometry_contract="scf-physical-center-v1", centering_scale=4, branching_scale=4,
                          native_skip="pool2,pool1,raw-input", fusion="144-96-96", residual=cls.residual,
                          private_deep_trunks=0)
    if model_id == "centered-trunk-h8-h8-scf-local-direct-splat":
        from .scf_h8_localskip_model import H8LocalSkipDirectOIDN
        return H8LocalSkipDirectOIDN(), dict(
            model_id=model_id, architecture="scf-h8-local-direct-v1", route_mode="splat",
            geometry_contract="scf-physical-center-v1", centering_scale=8, branching_scale=8,
            source_channels=64, return_channels=112, native_skip="pool3,pool2,pool1,raw-input",
            fusion="176-112-112", residual=False, private_deep_trunks=0)
    if model_id == "centered-trunk-h16-h16-scf-local-direct-splat":
        from .scf_h16_localskip_model import H16LocalSkipDirectOIDN
        return H16LocalSkipDirectOIDN(), dict(
            model_id=model_id, architecture="scf-h16-local-direct-v1", route_mode="splat",
            geometry_contract="scf-physical-center-v1", centering_scale=16, branching_scale=16,
            source_channels=80, return_channels=96, native_skip="pool4,pool3,pool2,pool1,raw-input",
            fusion="176-96-96", residual=False, private_deep_trunks=0)
    if model_id == "centered-trunk-h16-h16-scf-splat":
        from .scf_h16_model import H16StereoCenterFusionOIDN
        return H16StereoCenterFusionOIDN(), dict(
            model_id=model_id, architecture="scf-h16-parallel-return-v1", route_mode="splat",
            geometry_contract="scf-physical-center-v1", centering_scale=16, branching_scale=16,
            source_channels=80, return_channels=96, center_skip=None,
            native_skip="pool3,pool2,pool1,raw-input", private_deep_trunks=0,
            gather_after="enc_conv5b_relu", upsample_space="native-eye")
    if model_id == "centered-trunk-h8-h8-scf-splat":
        from .scf_h8_model import H8StereoCenterFusionOIDN
        return H8StereoCenterFusionOIDN(), {
            "model_id": model_id, "architecture": "scf-h8-parallel-return-v1",
            "route_mode": "splat", "geometry_contract": "scf-physical-center-v1",
            "centering_scale": 8, "branching_scale": 8,
            "source_channels": 64, "return_channels": 112,
            "center_skip": "fused-pool3-64ch", "native_skip": "pool2,pool1,raw-input",
            "private_deep_trunks": 0,
        }
    if model_id == "centered-trunk-h1-h1-scf-splat":
        from .scf_h1_model import H1StereoCenterFusionOIDN
        return H1StereoCenterFusionOIDN(), {
            "model_id": model_id, "architecture": "scf-h-full-resolution-v1",
            "route_mode": "splat", "geometry_contract": "scf-physical-center-v1",
            "centering_scale": 1, "branching_scale": 1,
            "source_channels": 32, "return_channels": 64,
            "native_skip": "raw-input-9ch", "private_deep_trunks": 0,
        }
    if model_id == "centered-trunk-h2-h2-scf-splat":
        from .scf_h2_model import H2StereoCenterFusionOIDN
        return H2StereoCenterFusionOIDN(), {
            "model_id": model_id,
            "architecture": "stereo-centerfusion-h2-parallel-return-v1",
            "route_mode": "splat", "geometry_contract": "scf-physical-center-v1",
            "centering_scale": 2, "branching_scale": 2,
            "return": "gather-64ch-after-dec-conv2b-relu-before-native-upsample",
            "center_skip": "fused-pool1-32ch", "native_skip": "raw-input-9ch",
            "private_deep_trunks": 0,
        }
    if model_id == "centered-trunk-h4-h4-scf-splat":
        from .scf_h4_model import H4ReturnStereoCenterFusionOIDN
        return H4ReturnStereoCenterFusionOIDN(), {
            "model_id": model_id,
            "architecture": "stereo-centerfusion-h4-return-v1",
            "route_mode": "splat",
            "geometry_contract": "scf-physical-center-v1",
            "centering_scale": 4,
            "branching_scale": 4,
            "return": "gather-96ch-h4-then-native-upsample-concat-local-32ch",
            "private_deep_trunks": 0,
        }
    if model_id == "centered-trunk-h4-h2-scf-splat":
        from .scf_model import StereoCenterFusionOIDN
        return StereoCenterFusionOIDN(), {
            "model_id": model_id,
            "architecture": "stereo-centerfusion-oidn-v1",
            "route_mode": "splat",
            "geometry_contract": "scf-physical-center-v1",
            "centering_scale": 4,
            "branching_scale": 2,
            "importance": "source-geometry-4-16-1-tanh12",
            "splat": "fp32-normalized-exp-importance-no-hard-z-cutoff",
            "fusion": "symmetric-concat-residual-98-48-48",
            "center_trunk": "single-official-pool2-to-h4",
            "return": "gather-96ch-h2-then-concat-local-32ch",
            "eye_decoder": "official-dec-conv2a-2b-then-output",
            "private_deep_trunks": 0,
            "visibility": "importance-input-not-hard-veto",
            "alignment": 16,
        }

    factory = getattr(models, "build_model", None)
    if callable(factory):
        try:
            value = factory(model_id)
        except TypeError:
            value = factory(model_id=model_id, config={})
        if isinstance(value, tuple):
            return value[0], dict(value[1])
        return value, {"model_id": model_id}
    components = model_components(model_id)
    if model_id == "mono":
        model = models.OIDNBalancedUNet()
    elif model_id == "decision":
        model = models.DecisionRoutingStereoOIDN()
    elif model_id == "adapter-h4":
        model = models.StereoAdapterOIDN()
    elif model_id == "centered-trunk-h4-h2-splat":
        model = models.H4H2CenteredTrunkStereoOIDN()
    elif model_id == "centered-trunk-h4-h2-pa-splat":
        model = models.PreActivationH4H2CenteredTrunkStereoOIDN()
    elif model_id == "centered-trunk-h4-h2-compact-splat":
        model = models.CompactH4H2CenteredTrunkStereoOIDN(
            transfer_channels=16
        )
    elif centered_trunk_split_scale(model_id) is not None:
        model = models.CenteredTrunkStereoOIDN(
            split_scale=centered_trunk_split_scale(model_id),
            fast_fusion=model_id == "centered-trunk-h4-fast-splat",
        )
    elif model_id in {"centered-h8-h16-splat", "centered-h8-h16-exact"}:
        model = models.CenteredFeatureStereoOIDN()
    else:
        model = models.ComposedStereoOIDN(
            use_decision="decision" in components,
            use_adapter="adapter" in components,
            use_centered="centered" in components,
        )
    model_config: dict[str, Any] = {
        "model_id": model_id,
        "route_mode": centered_route_mode(model_id),
    }
    split_scale = centered_trunk_split_scale(model_id)
    if model_id == "centered-trunk-h4-h2-pa-splat":
        model_config.update({
            "architecture": "centered-trunk-h4-h2-pa-v1",
            "split_scale": 2,
            "centering_scale": 4,
            "branching_scale": 2,
            "routing_scales": [4],
            "center_trunk_scales": list(model.center_trunk_scales),
            "local_skip_scales": list(model.local_skip_scales),
            "transfer_scale": 2,
            "transfer_channels": 64,
            "transfer_compressed": False,
            "transfer": "signed-preactivation-without-bias",
            "eye_decoder": "pool1-conv-plus-bias-before-relu-then-dec-conv2b",
            "fallback": "local-pool1-h2-decoder-not-mono",
            "gate": "h4-rezero-suppressor-nearest-h2-geometry-veto",
        })
    elif model_id in {
        "centered-trunk-h4-h2-splat",
        "centered-trunk-h4-h2-compact-splat",
    }:
        compressed = model_id == "centered-trunk-h4-h2-compact-splat"
        model_config.update(
            {
                "architecture": (
                    "centered-trunk-h4-h2-compact-v1"
                    if compressed
                    else "centered-trunk-h4-h2-v1"
                ),
                "split_scale": 2,
                "centering_scale": 4,
                "branching_scale": 2,
                "routing_scales": [4],
                "center_trunk_scales": list(model.center_trunk_scales),
                "local_skip_scales": list(model.local_skip_scales),
                "transfer_scale": 2,
                "transfer_channels": model.transfer_channels,
                "transfer": (
                    "center-h2-compact-latent"
                    if compressed
                    else "center-h2-full-feature"
                ),
                "fallback": (
                    "shared-pool1-plus-compact-1x1"
                    if compressed
                    else "shared-pool1-plus-center-1x1"
                ),
                "gate": "h4-rezero-suppressor-nearest-h2-geometry-veto",
            }
        )
        if not compressed:
            model_config["transfer_compressed"] = False
    elif split_scale is not None:
        fast_fusion = model_id == "centered-trunk-h4-fast-splat"
        model_config.update(
            {
                "architecture": (
                    "centered-trunk-fast-v1"
                    if fast_fusion
                    else "centered-trunk-v1"
                ),
                "split_scale": split_scale,
                "routing_scales": [split_scale],
                "center_trunk_scales": list(model.center_trunk_scales),
                "local_skip_scales": list(model.local_skip_scales),
                "fallback": (
                    "shared-shallow-local-projection-64ch-statistical-gate"
                    if fast_fusion
                    else "shared-shallow-local-projection"
                ),
            }
        )
        if fast_fusion:
            model_config["performance_variant"] = (
                "oidn-cuda-inspired-low-width-fusion"
            )
    # Preserve the byte-for-byte single-path configuration contract so an
    # existing formal checkpoint can resume after composition support lands.
    if len(components) > 1:
        model_config.update(
            {
                "components": sorted(components),
                "composition_semantics": "immutable-mono-parallel-residuals",
            }
        )
    return model, model_config


def normalize_model_features(
    color: Any, albedo: Any, normal: Any, contract: Mapping[str, Any]
) -> Any:
    import torch
    from .losses import pu_encode

    color = torch.nan_to_num(color)
    if contract.get("color_transfer") != "oidn-pu2-v2.5.1":
        raise PipelineError(
            f"unsupported color transfer: {contract.get('color_transfer')}"
        )
    color = pu_encode(
        color.clamp_min(0.0),
        peak_luminance=float(contract.get("peak_luminance", 100.0)),
    ).clamp_max(1.0)
    albedo = torch.nan_to_num(albedo).clamp(0.0, 1.0)
    normal = torch.nan_to_num(normal)
    length = torch.linalg.vector_norm(normal, dim=2, keepdim=True)
    unit = torch.where(
        length > 1.0e-8,
        normal / length.clamp_min(1.0e-8),
        torch.zeros_like(normal),
    )
    normal = unit.clamp(-1.0, 1.0) * 0.5 + 0.5
    return torch.cat((color, albedo, normal), dim=2)


def batch_to_torch(
    batch: Mapping[str, Any],
    device: Any,
    input_contract: Mapping[str, Any] | None = None,
    *,
    geometry_fields: Iterable[str] | None = None,
    require_geometry_fields: bool = False,
) -> tuple[Any, Any, Any]:
    import torch
    from .geometry import GeometryBundle

    def tensor(name: str) -> Any:
        source = batch[name]
        value = source if torch.is_tensor(source) else torch.from_numpy(np.asarray(source))
        return value.to(device=device, dtype=torch.float32, non_blocking=True)

    contract = dict(DEFAULT_INPUT_CONTRACT)
    contract.update(dict(input_contract or {}))
    value = normalize_model_features(
        tensor("color"), tensor("albedo"), tensor("normal"), contract
    )
    target = tensor("target")
    selected_geometry = frozenset(
        GEOMETRY_FIELDS if geometry_fields is None else geometry_fields
    )
    unknown = sorted(selected_geometry.difference(GEOMETRY_FIELDS))
    if unknown:
        raise PipelineError(
            "batch_to_torch received unknown geometry fields: " + ", ".join(unknown)
        )
    if require_geometry_fields:
        missing = sorted(selected_geometry.difference(batch))
        if missing:
            raise PipelineError(
                "training batch is missing required geometry fields: "
                + ", ".join(missing)
            )
    fields = {
        name: tensor(name)
        for name in BUNDLE_GEOMETRY_FIELDS
        if name in selected_geometry and name in batch
    }
    geometry = GeometryBundle(**fields)
    for name in AUX_GEOMETRY_FIELDS:
        if name in selected_geometry and name in batch:
            setattr(geometry, name, tensor(name))
    return value, target, geometry


def _forward_network(
    model: Any,
    model_id: str,
    value: Any,
    geometry: Any,
    *,
    return_debug: bool = False,
    network_kwargs: Mapping[str, Any] | None = None,
) -> Any:
    """Run the core in its native normalized-PU domain."""

    if model_id == "mono":
        if network_kwargs:
            raise PipelineError("mono forward does not accept stereo interventions")
        batch = value.shape[0]
        result = model(
            value.reshape(batch * 2, *value.shape[2:]),
            return_debug=return_debug,
        )
        if return_debug:
            output, debug = result
            return output.reshape(batch, 2, *output.shape[1:]), debug
        return result.reshape(batch, 2, *result.shape[1:])
    kwargs: dict[str, Any] = dict(network_kwargs or {})
    kwargs["return_debug"] = return_debug
    route_mode = centered_route_mode(model_id)
    if route_mode is not None:
        configured_route = kwargs.setdefault("route_mode", route_mode)
        if configured_route != route_mode:
            raise PipelineError(
                f"checkpoint model {model_id!r} requires route_mode={route_mode!r}"
            )
    result = model(value, geometry, **kwargs)
    return result


def _forward_network_aligned(
    model: Any,
    model_id: str,
    value: Any,
    geometry: Any,
    *,
    return_debug: bool = False,
    network_kwargs: Mapping[str, Any] | None = None,
) -> Any:
    """Pad the public tensor/geometry contract, run the core, then crop it."""

    if model_id in ("centered-trunk-h16-h16-scf-splat", "centered-trunk-h16-h16-scf-local-direct-splat"):
        return _forward_network(model, model_id, value, geometry,
                                return_debug=return_debug, network_kwargs=network_kwargs)
    if model_id in ("centered-trunk-h4-h4-scf-local-direct-splat", "centered-trunk-h4-h4-scf-local-residual-splat", "centered-trunk-h8-h8-scf-splat", "centered-trunk-h8-h8-scf-local-direct-splat", "centered-trunk-h1-h1-scf-splat", "centered-trunk-h1-h1-scf-local-direct-splat", "centered-trunk-h4-h2-scf-splat", "centered-trunk-h4-h4-scf-splat", "centered-trunk-h2-h2-scf-splat", "centered-trunk-h2-h2-scf-local-direct-splat"):
        # SCF has independently reconstructed geometry. Never downsample or
        # silently reinterpret a PA GeometryBundle as its projection validity.
        return _forward_network(model, model_id, value, geometry,
                                return_debug=return_debug, network_kwargs=network_kwargs)

    from .geometry import (
        StereoPadInfo,
        crop_stereo_tensor,
        crop_top_level_debug,
        materialize_geometry_pyramid,
        pad_stereo_to_alignment,
    )

    # OIDN keeps an already aligned image in device memory and executes its
    # committed graph without first cloning every input buffer.  Preserve the
    # public padding helper's copy semantics, but take the same zero-copy fast
    # path here when no padding is actually required.
    size = (int(value.shape[-2]), int(value.shape[-1]))
    if size[0] % 16 == 0 and size[1] % 16 == 0:
        padded_value = value
        padded_geometry = geometry
        pad = StereoPadInfo(size, size)
    else:
        padded_value, padded_geometry, pad = pad_stereo_to_alignment(
            value, geometry
        )

    # Materializing all five geometry levels every frame is analogous to
    # rebuilding work that a committed OIDN graph has already pruned.  Keep
    # the general pyramid API unchanged, but build only levels consumed by the
    # selected network. Full-resolution-only paths use the original tensors.
    split_scale = centered_trunk_split_scale(model_id)
    pyramid_scales: set[int] = set(centered_trunk_geometry_scales(model_id))
    if split_scale is None:
        components = model_components(model_id)
        if "adapter" in components:
            pyramid_scales.add(4)
        if "centered" in components:
            pyramid_scales.update((8, 16))
        # A composed Decision path needs its full-resolution entry after the
        # geometry fields have been converted from tensors to scale mappings.
        if "decision" in components and pyramid_scales:
            pyramid_scales.add(1)
    if padded_geometry is not None and pyramid_scales:
        padded_geometry = materialize_geometry_pyramid(
            padded_geometry, scales=tuple(sorted(pyramid_scales))
        )
    result = _forward_network(
        model,
        model_id,
        padded_value,
        padded_geometry,
        return_debug=return_debug,
        network_kwargs=network_kwargs,
    )
    if return_debug:
        output, debug = result
        return (
            crop_stereo_tensor(output, pad),
            crop_top_level_debug(debug, pad)
            if isinstance(debug, Mapping) else debug,
        )
    return crop_stereo_tensor(result, pad)


def decode_model_output(
    value: Any,
    input_contract: Mapping[str, Any] | None = None,
) -> Any:
    """OIDN inference decode: clamp negative PU only; preserve HDR above PU=1."""

    from .losses import pu_decode

    contract = dict(DEFAULT_INPUT_CONTRACT)
    contract.update(dict(input_contract or {}))
    return pu_decode(
        value.clamp_min(0.0),
        peak_luminance=float(contract.get("peak_luminance", 100.0)),
        clamp=False,
    )


def forward_model(
    model: Any,
    model_id: str,
    value: Any,
    geometry: Any,
    *,
    return_debug: bool = False,
    input_contract: Mapping[str, Any] | None = None,
    cross_eye_modes: Mapping[str, str] | None = None,
    branch_gate_overrides: Mapping[str, Any] | None = None,
    branch_enable_overrides: Mapping[str, Any] | None = None,
) -> Any:
    """Public linear-HDR forward; the core itself remains normalized PU2."""

    contract = dict(DEFAULT_INPUT_CONTRACT)
    contract.update(dict(input_contract or {}))
    network_kwargs: dict[str, Any] = {}
    if cross_eye_modes is not None:
        network_kwargs["cross_eye_modes"] = dict(cross_eye_modes)
    if branch_gate_overrides is not None:
        network_kwargs["branch_gate_overrides"] = dict(branch_gate_overrides)
    if branch_enable_overrides is not None:
        network_kwargs["branch_enable_overrides"] = dict(
            branch_enable_overrides
        )
    result = _forward_network_aligned(
        model,
        model_id,
        value,
        geometry,
        return_debug=return_debug,
        network_kwargs=network_kwargs,
    )
    if return_debug:
        output, debug = result
        output = decode_model_output(output, contract)
        if isinstance(debug, dict):
            debug = dict(debug)
            for name in ("mono", "local"):
                if debug.get(name) is not None:
                    debug[name] = decode_model_output(debug[name], contract)
        return output, debug
    return decode_model_output(result, contract)


def _objective(config: Mapping[str, Any]) -> Any:
    from .losses import StereoLossWeights, StereoObjective

    weights = StereoLossWeights(**dict(config.get("loss_weights", {})))
    return StereoObjective(weights)


def _set_seed(seed: int, torch: Any) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, Mapping):
        return {str(name): _json_safe(item) for name, item in value.items()}
    raise PipelineError(f"optimizer state contains unsupported scalar {type(value)!r}")


def _nested_tuple(value: Any) -> Any:
    return tuple(_nested_tuple(item) for item in value) if isinstance(value, list) else value


def _pack_training_state(
    optimizer: Any,
    generator: Any,
    torch: Any,
    *,
    epoch: int,
    history: list[dict[str, Any]],
    best: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Flatten AdamW and process RNG state into safetensors + JSON metadata."""

    tensors: dict[str, Any] = {
        "rng.torch_cpu": torch.get_rng_state(),
        "rng.loader": generator.get_state(),
    }
    if torch.cuda.is_available():
        for index, state in enumerate(torch.cuda.get_rng_state_all()):
            tensors[f"rng.torch_cuda.{index}"] = state
    optimizer_state = optimizer.state_dict()
    serialized_state: dict[str, Any] = {}
    for parameter_id, values in optimizer_state["state"].items():
        serialized_values: dict[str, Any] = {}
        for name, value in values.items():
            if hasattr(value, "detach"):
                tensor_name = f"optimizer.{parameter_id}.{name}"
                tensors[tensor_name] = value
                serialized_values[str(name)] = {"tensor": tensor_name}
            else:
                serialized_values[str(name)] = {"value": _json_safe(value)}
        serialized_state[str(parameter_id)] = serialized_values
    numpy_state = np.random.get_state()
    tensors["rng.numpy_keys"] = torch.from_numpy(
        np.asarray(numpy_state[1], dtype=np.int64).copy()
    )
    metadata = {
        "schema": "tauray.stereo-oidn.training-state.v1",
        "epoch": int(epoch),
        "history": list(history),
        "best_validation_total": float(best),
        "optimizer": {
            "type": type(optimizer).__name__,
            "state": serialized_state,
            "param_groups": _json_safe(optimizer_state["param_groups"]),
        },
        "rng": {
            "python": _json_safe(random.getstate()),
            "numpy": {
                "algorithm": str(numpy_state[0]),
                "position": int(numpy_state[2]),
                "has_gauss": int(numpy_state[3]),
                "cached_gaussian": float(numpy_state[4]),
            },
            "cuda_states": len(torch.cuda.get_rng_state_all()) if torch.cuda.is_available() else 0,
        },
    }
    return tensors, metadata


def _restore_training_state(
    optimizer: Any,
    generator: Any,
    torch: Any,
    tensors: Mapping[str, Any],
    metadata: Mapping[str, Any],
) -> None:
    if metadata.get("schema") != "tauray.stereo-oidn.training-state.v1":
        raise PipelineError("resume training-state schema is missing or unsupported")
    optimizer_metadata = metadata.get("optimizer")
    if not isinstance(optimizer_metadata, Mapping):
        raise PipelineError("resume checkpoint has no optimizer state")
    if optimizer_metadata.get("type") != type(optimizer).__name__:
        raise PipelineError(
            "resume optimizer type does not match: "
            f"{optimizer_metadata.get('type')!r} vs {type(optimizer).__name__!r}"
        )
    restored_state: dict[int, dict[str, Any]] = {}
    for parameter_id, values in dict(optimizer_metadata.get("state", {})).items():
        restored_values: dict[str, Any] = {}
        for name, specification in dict(values).items():
            if "tensor" in specification:
                tensor_name = str(specification["tensor"])
                if tensor_name not in tensors:
                    raise PipelineError(
                        f"resume training state is missing tensor {tensor_name!r}"
                    )
                restored_values[str(name)] = tensors[tensor_name]
            else:
                restored_values[str(name)] = specification.get("value")
        restored_state[int(parameter_id)] = restored_values
    optimizer.load_state_dict(
        {
            "state": restored_state,
            "param_groups": list(optimizer_metadata.get("param_groups", [])),
        }
    )
    for required in ("rng.torch_cpu", "rng.loader", "rng.numpy_keys"):
        if required not in tensors:
            raise PipelineError(f"resume training state is missing {required}")
    torch.set_rng_state(tensors["rng.torch_cpu"].to(dtype=torch.uint8))
    generator.set_state(tensors["rng.loader"].to(dtype=torch.uint8))
    rng_metadata = metadata.get("rng", {})
    cuda_count = int(rng_metadata.get("cuda_states", 0))
    if cuda_count:
        if not torch.cuda.is_available():
            raise PipelineError("resume checkpoint contains CUDA RNG state but CUDA is unavailable")
        cuda_states = []
        for index in range(cuda_count):
            name = f"rng.torch_cuda.{index}"
            if name not in tensors:
                raise PipelineError(f"resume training state is missing {name}")
            cuda_states.append(tensors[name].to(dtype=torch.uint8))
        torch.cuda.set_rng_state_all(cuda_states)
    numpy_metadata = rng_metadata.get("numpy", {})
    np.random.set_state(
        (
            str(numpy_metadata["algorithm"]),
            tensors["rng.numpy_keys"].cpu().numpy().astype(np.uint32, copy=False),
            int(numpy_metadata["position"]),
            int(numpy_metadata["has_gauss"]),
            float(numpy_metadata["cached_gaussian"]),
        )
    )
    random.setstate(_nested_tuple(rng_metadata["python"]))


def _fusion_contract(model_id: str, model_config: Mapping[str, Any]) -> dict[str, Any]:
    components = model_components(model_id)
    scales = []
    if "adapter" in components:
        scales.append(4)
    split_scale = centered_trunk_split_scale(model_id)
    if split_scale is not None:
        scales.extend(model_config["center_trunk_scales"])
    elif "centered" in components:
        scales.extend((8, 16))
    result = {
        "scales": scales,
        "feature_normalization": "normalized_pu2_color_albedo_0_1_normal_0_1",
        "configuration": dict(model_config),
        "configuration_sha256": sha256_json(dict(model_config)),
    }
    if split_scale is not None:
        result.update(
            {
                "split_scale": split_scale,
                "routing_scales": list(model_config["routing_scales"]),
                "center_trunk_scales": list(model_config["center_trunk_scales"]),
                "local_skip_scales": list(model_config["local_skip_scales"]),
            }
        )
        for name in (
            "centering_scale",
            "branching_scale",
            "transfer_scale",
            "transfer_channels",
            "transfer_compressed",
            "transfer",
            "gate",
        ):
            if name in model_config:
                result[name] = model_config[name]
    return result


def _erode_eye_mask(mask: Any, radius: int) -> Any:
    if radius <= 0:
        return mask
    import torch.nn.functional as F

    batch, eyes, channels, height, width = mask.shape
    flat = mask.reshape(batch * eyes, channels, height, width)
    invalid = 1.0 - flat.clamp(0.0, 1.0)
    dilated_invalid = F.max_pool2d(
        invalid, kernel_size=2 * radius + 1, stride=1, padding=radius
    )
    return (1.0 - dilated_invalid).clamp(0.0, 1.0).reshape_as(mask)


def regularize_geometry(
    geometry: Any,
    *,
    dropout_probability: float,
    erosion_radius: int,
    torch: Any,
) -> Any:
    if not 0.0 <= dropout_probability <= 1.0:
        raise PipelineError("cross_eye_dropout_probability must be in [0,1]")
    mask_names = (
        "target_to_source_mask",
        "eye_to_center_mask",
        "center_to_eye_mask",
        "eye_to_center_splat_mask",
        "stereo_safe_mask",
    )
    reference = next(
        (getattr(geometry, name, None) for name in mask_names if getattr(geometry, name, None) is not None),
        None,
    )
    keep = None
    if reference is not None and dropout_probability > 0:
        keep = (
            torch.rand(reference.shape[0], 2, 1, 1, 1, device=reference.device)
            >= dropout_probability
        ).to(reference.dtype)
    for name in mask_names:
        value = getattr(geometry, name, None)
        if value is None:
            continue
        value = _erode_eye_mask(value, erosion_radius)
        if keep is not None:
            value = value * keep
        setattr(geometry, name, value)
    return geometry


def _loss_components(
    objective: Any,
    model: Any,
    model_id: str,
    value: Any,
    target: Any,
    geometry: Any,
    *,
    swap_training: bool,
    input_contract: Mapping[str, Any],
    cross_eye_modes: Mapping[str, str] | None = None,
) -> tuple[Any, Mapping[str, Any]]:
    import torch.nn.functional as F
    from .losses import (
        conservative_gate_loss,
        fallback_loss,
        ms_ssim,
        pu_encode,
        residual_binocular_consistency_loss,
        swap_equivariance_loss,
    )

    peak_luminance = float(input_contract.get("peak_luminance", 100.0))
    prediction_pu, debug = _forward_network_aligned(
        model,
        model_id,
        value,
        geometry,
        return_debug=True,
        network_kwargs=(
            {"cross_eye_modes": cross_eye_modes}
            if cross_eye_modes
            else None
        ),
    )
    prediction = decode_model_output(prediction_pu, input_contract)
    swapped = None
    if swap_training and model_id != "mono":
        swapped_pu = _forward_network_aligned(
            model,
            model_id,
            value.flip(1),
            geometry.swapped(),
            return_debug=False,
            network_kwargs=(
                {"cross_eye_modes": cross_eye_modes}
                if cross_eye_modes
                else None
            ),
        )
        swapped = decode_model_output(swapped_pu, input_contract)
    fallback_output_pu = None
    if isinstance(debug, Mapping):
        fallback_output_pu = debug.get("mono")
        if fallback_output_pu is None:
            fallback_output_pu = debug.get("local")
    fallback_output = (
        decode_model_output(fallback_output_pu, input_contract)
        if fallback_output_pu is not None else None
    )
    gate = debug.get("gate") if isinstance(debug, Mapping) else None
    if gate is None and isinstance(debug, Mapping):
        gate = debug.get("gate_learned")
    if gate is None and isinstance(debug, Mapping):
        nested = [
            debug[level].get("gate")
            for level in ("h8", "h16")
            if isinstance(debug.get(level), Mapping)
            and debug[level].get("gate") is not None
        ]
        if nested:
            gate = nested[0]
            for value_at_level in nested[1:]:
                if value_at_level.shape[-2:] != gate.shape[-2:]:
                    import torch.nn.functional as F

                    batch, eyes = value_at_level.shape[:2]
                    value_at_level = F.interpolate(
                        value_at_level.reshape(batch * eyes, 1, *value_at_level.shape[-2:]),
                        size=gate.shape[-2:],
                        mode="nearest",
                    ).reshape(batch, eyes, 1, *gate.shape[-2:])
                gate = gate.maximum(value_at_level)
    valid = debug.get("valid_mask") if isinstance(debug, Mapping) else None
    safe_mask = getattr(geometry, "stereo_safe_mask", None)
    risk = getattr(geometry, "risk_mask", None)
    if gate is not None and gate.shape[-2:] != prediction.shape[-2:]:
        import torch.nn.functional as F

        batch, eyes = gate.shape[:2]
        gate = F.interpolate(
            gate.reshape(batch * eyes, 1, *gate.shape[-2:]),
            size=prediction.shape[-2:],
            mode="nearest",
        ).reshape(batch, eyes, 1, *prediction.shape[-2:])
    target_pu = pu_encode(target, peak_luminance=peak_luminance).clamp_max(1.0)
    prediction_flat = prediction_pu.flatten(0, 1)
    target_flat = target_pu.flatten(0, 1)
    reconstruction = (
        0.16 * F.l1_loss(prediction_flat, target_flat)
        + 0.84 * (1.0 - ms_ssim(prediction_flat, target_flat))
    )
    residual = residual_binocular_consistency_loss(
        prediction, target, geometry, safe_mask
    )
    swap = (
        prediction.new_zeros(()) if swapped is None
        else swap_equivariance_loss(prediction, swapped)
    )
    fallback = (
        prediction.new_zeros(()) if fallback_output is None
        else fallback_loss(prediction, fallback_output, valid, gate)
    )
    gate_term = (
        prediction.new_zeros(()) if gate is None
        else conservative_gate_loss(gate, risk, valid)
    )
    weights = objective.weights
    total = (
        reconstruction
        + weights.residual_consistency * residual
        + weights.swap * swap
        + weights.fallback * fallback
        + weights.gate * gate_term
    )
    components = {
        "total": total,
        "reconstruction": reconstruction,
        "residual_consistency": residual,
        "swap": swap,
        "fallback": fallback,
        "gate": gate_term,
    }
    return prediction, components


def _mean_logs(logs: list[Mapping[str, float]]) -> dict[str, float]:
    if not logs:
        return {}
    return {
        key: float(np.mean([entry[key] for entry in logs]))
        for key in logs[0]
    }


def _distributed_mean_logs(
    logs: list[Mapping[str, float]],
    *,
    torch: Any,
    device: Any,
    enabled: bool,
) -> dict[str, float]:
    """Average scalar batch logs across all ranks with one NCCL reduction."""

    if not enabled:
        return _mean_logs(logs)
    names = sorted(logs[0]) if logs else []
    totals = [sum(float(entry[name]) for entry in logs) for name in names]
    payload = torch.tensor(
        [*totals, float(len(logs))],
        dtype=torch.float64,
        device=device,
    )
    torch.distributed.all_reduce(payload)
    count = float(payload[-1].item())
    if count == 0:
        return {}
    return {
        name: float(payload[index].item() / count)
        for index, name in enumerate(names)
    }


def _write_manifest_on_primary(
    is_primary: bool,
    path: str | Path,
    payload: Mapping[str, Any],
) -> None:
    if is_primary:
        write_manifest(path, payload)


def train_model(
    config_path: str | Path,
    *,
    dataset_manifest: str | Path | None = None,
    output_root: str | Path | None = None,
    model_id: str | None = None,
    device: str | None = None,
    resume: str | Path | None = None,
    initial_weights: str | Path | None = None,
    repo: str | Path | None = None,
) -> Path:
    config_source = Path(config_path).resolve()
    config = read_json(config_source)
    training = dict(config.get("training", config))
    distributed_launch = _distributed_environment()
    distributed_enabled = bool(distributed_launch["enabled"])
    rank = int(distributed_launch["rank"])
    is_primary = rank == 0
    selected_model = str(model_id or training.get("model_id", "mono"))
    configured_cross_eye_modes = training.get("cross_eye_modes")
    if configured_cross_eye_modes is not None and not isinstance(
        configured_cross_eye_modes, Mapping
    ):
        raise PipelineError("training.cross_eye_modes must be a mapping")
    cross_eye_modes = training_cross_eye_modes(
        selected_model, configured_cross_eye_modes
    )
    seed = int(training.get("seed", 20260824))
    verify_hashes = training.get("verify_hashes", True)
    if verify_hashes is not True:
        raise PipelineError(
            "training requires verify_hashes=true so every selected dataset "
            "archive is authenticated before optimization"
        )
    initializer_config = _official_initializer_config(training)
    if resume is not None and initial_weights is not None:
        raise PipelineError(
            "--initial-weights cannot be used when resuming; resume inherits "
            "the authenticated initialization lineage from the checkpoint"
        )
    configured_initial_weights = initializer_config.get("path")
    requested_initial_weights = (
        initial_weights if initial_weights is not None else configured_initial_weights
    )
    if resume is None and requested_initial_weights is None:
        raise PipelineError(
            "fresh training requires a local official OIDN archive through "
            "--initial-weights or training.official_initializer.path"
        )
    epochs = int(training.get("epochs", 1))
    start_epoch = 0
    history: list[dict[str, Any]] = []
    best = float("inf")
    dataset_path = Path(
        dataset_manifest or training.get("dataset_manifest", "")
    ).resolve()
    if not dataset_path.is_file():
        raise PipelineError(f"dataset manifest is missing: {dataset_path}")
    input_contract = dict(DEFAULT_INPUT_CONTRACT)
    input_contract.update(dict(training.get("input_contract", {})))
    dataset_record = file_record(dataset_path)
    config_record = file_record(config_source)
    configured_model = str(training.get("model_id", "mono"))
    configured_output = training.get("output_root", "runs/{model_id}")
    output_value = output_root if output_root is not None else configured_output
    if (
        output_root is None
        and selected_model != configured_model
        and "{model_id}" not in str(output_value)
    ):
        raise PipelineError(
            "overriding training model_id requires output_root to contain "
            "{model_id}, or an explicit --output-root, to prevent checkpoint "
            "overwrite"
        )
    destination = resolve_model_output_root(output_value, selected_model)

    # Authenticate the small initializer lineage before hashing a potentially
    # very large formal dataset. Fresh runs validate the local TZA; resumes
    # validate checkpoint metadata only and deliberately never reopen the TZA.
    initialization: dict[str, Any] | None = None
    archive_validation: dict[str, Any] | None = None
    resume_metadata: dict[str, Any] | None = None
    resume_path: Path | None = None
    resume_state: Any | None = None
    if resume is None:
        archive_validation = validate_official_weight_archive(
            requested_initial_weights
        )
        if (
            archive_validation["source"]["registry_id"]
            != initializer_config["registry_id"]
        ):
            raise PipelineError(
                "validated official initializer registry_id does not match the "
                "training configuration"
            )
    else:
        resume_path = Path(resume).resolve()
        resume_state, metadata = load_checkpoint(resume_path)
        resolve_checkpoint_model_id(selected_model, metadata, operation="resume")
        initialization = _require_resume_initialization(
            metadata, selected_model, initializer_config["registry_id"]
        )
        if metadata.get("dataset_manifest_sha256") != dataset_record["sha256"]:
            raise PipelineError("resume checkpoint dataset manifest hash does not match")
        if dict(metadata.get("input_contract", {})) != input_contract:
            raise PipelineError("resume checkpoint input contract does not match")
        recorded_cross_eye_modes = metadata.get("cross_eye_modes")
        if recorded_cross_eye_modes is not None and not isinstance(
            recorded_cross_eye_modes, Mapping
        ):
            raise PipelineError("resume checkpoint cross-eye modes are invalid")
        if training_cross_eye_modes(
            selected_model, recorded_cross_eye_modes
        ) != cross_eye_modes:
            raise PipelineError("resume checkpoint cross-eye modes do not match")
        if int(metadata.get("training_seed", seed)) != seed:
            raise PipelineError("resume checkpoint training seed does not match")
        resume_metadata = dict(metadata)
        start_epoch = int(resume_metadata.get("epoch", -1)) + 1
        history = list(resume_metadata.get("history", []))
        best = float(
            resume_metadata.get("best_validation_total", float("inf"))
        )

    if start_epoch >= epochs:
        raise PipelineError(
            f"resume start_epoch {start_epoch} is not below configured epochs {epochs}"
        )

    dataset_verification = verify_dataset_archives(
        dataset_path,
        splits=("train", "validation"),
    )
    validated_manifest = validate_dataset_for_model(
        dataset_path,
        selected_model,
        splits=("train", "validation"),
        archives_authenticated=True,
    )

    try:
        import torch
        from torch.utils.data import DataLoader
        from torch.utils.data.distributed import DistributedSampler
    except ImportError as error:
        raise PipelineError(
            "PyTorch is required for training. Install with: "
            "pip install -e '.[train]'"
        ) from error
    distributed_backend: str | None = None
    requested_device = device or training.get("device")
    if distributed_enabled:
        if requested_device not in (None, "cuda"):
            raise PipelineError(
                "torchrun assigns one CUDA device per rank; omit --device or use "
                "--device cuda instead of an indexed device"
            )
        if not torch.distributed.is_available():
            raise PipelineError("this PyTorch build has no distributed support")
        if not torch.cuda.is_available():
            raise PipelineError("multi-process distributed training requires CUDA")
        local_rank = int(distributed_launch["local_rank"])
        if local_rank >= torch.cuda.device_count():
            raise PipelineError(
                f"LOCAL_RANK {local_rank} has no visible CUDA device; "
                f"device_count={torch.cuda.device_count()}"
            )
        torch.cuda.set_device(local_rank)
        selected_device = torch.device("cuda", local_rank)
        distributed_backend = str(training.get("distributed_backend", "nccl"))
        try:
            if not torch.distributed.is_initialized():
                torch.distributed.init_process_group(
                    backend=distributed_backend,
                    init_method="env://",
                )
        except (RuntimeError, ValueError) as error:
            raise PipelineError(
                f"cannot initialize distributed process group: {error}"
            ) from error
        if (
            torch.distributed.get_world_size()
            != int(distributed_launch["world_size"])
            or torch.distributed.get_rank() != rank
        ):
            raise PipelineError("initialized process group does not match torchrun")
    else:
        selected_device = torch.device(
            requested_device
            or ("cuda" if torch.cuda.is_available() else "cpu")
        )
    _set_seed(seed, torch)
    model, model_config = build_model(selected_model)
    if resume_metadata is not None:
        validate_checkpoint_model_config(
            selected_model,
            resume_metadata,
            model_config,
            operation="resume",
        )
    if resume is None:
        initialization = validate_official_initialization_record(
            apply_official_mono_weights(model, requested_initial_weights),
            model_id=selected_model,
        )
        if (
            initialization["source"]["registry_id"]
            != initializer_config["registry_id"]
        ):
            raise PipelineError(
                "applied official initializer registry_id does not match the "
                "training configuration"
            )
        for section in ("source", "oidn", "archive"):
            if (
                archive_validation is None
                or initialization[section] != archive_validation[section]
            ):
                raise PipelineError(
                    "applied official initializer does not match its authenticated "
                    f"preflight record at {section}"
                )
    else:
        if resume_state is None or initialization is None:
            raise AssertionError("resume preflight did not produce model lineage")
        model.load_state_dict(resume_state, strict=True)
    model.to(selected_device)
    checkpoint_model = model

    if bool(training.get("freeze_mono", False)) and hasattr(checkpoint_model, "mono"):
        for parameter in checkpoint_model.mono.parameters():
            parameter.requires_grad_(False)
    if distributed_enabled:
        local_rank = int(distributed_launch["local_rank"])
        model = torch.nn.parallel.DistributedDataParallel(
            checkpoint_model,
            device_ids=[local_rank],
            output_device=local_rank,
        )
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not parameters:
        raise PipelineError("training configuration froze every model parameter")
    optimizer = torch.optim.AdamW(
        parameters,
        lr=float(training.get("learning_rate", 1.0e-4)),
        weight_decay=float(training.get("weight_decay", 1.0e-4)),
    )
    objective = _objective(training).to(selected_device)
    dataset_fields = training_dataset_fields(
        dataset_path,
        validated_manifest,
        selected_model,
        splits=("train", "validation"),
    )
    geometry_fields = training_geometry_fields(selected_model)
    active_geometry_fields = geometry_fields.intersection(
        dataset_fields.static | dataset_fields.geometry | dataset_fields.sample
    )
    dataset_projection = {
        "static": sorted(dataset_fields.static),
        "geometry": sorted(dataset_fields.geometry),
        "sample": sorted(dataset_fields.sample),
        "batch_geometry": sorted(active_geometry_fields),
    }
    if resume_metadata is not None:
        _require_resume_dataset_projection(resume_metadata, dataset_projection)
    # Hashes were verified once above during process startup. Rehashing from
    # DataLoader workers and once per epoch would be redundant and costly.
    train_dataset = StereoDataset(
        dataset_path,
        split="train",
        verify_hashes=False,
        fields=dataset_fields,
    )
    validation_dataset = StereoDataset(
        dataset_path,
        split="validation",
        verify_hashes=False,
        fields=dataset_fields,
    )
    batch_size = int(training.get("batch_size", 1))
    if batch_size < 1:
        raise PipelineError("training.batch_size must be at least one")
    gradient_accumulation_steps = int(training.get("gradient_accumulation_steps", 1))
    if gradient_accumulation_steps < 1:
        raise PipelineError("training.gradient_accumulation_steps must be at least one")
    distributed_contract = _distributed_training_contract(
        distributed_launch,
        batch_size=batch_size,
        backend=distributed_backend,
        gradient_accumulation_steps=gradient_accumulation_steps,
    )
    if resume_metadata is not None:
        _require_resume_distributed_contract(
            resume_metadata, distributed_contract
        )
    loader_options = _training_loader_options(
        batch_size=batch_size,
        workers=int(training.get("workers", 0)),
        pin_memory=selected_device.type == "cuda",
    )
    generator = torch.Generator().manual_seed(seed + rank)
    train_sampler = (
        DistributedSampler(
            train_dataset,
            num_replicas=int(distributed_launch["world_size"]),
            rank=rank,
            shuffle=True,
            seed=seed,
            drop_last=False,
        )
        if distributed_enabled
        else None
    )
    validation_sampler = (
        DistributedSampler(
            validation_dataset,
            num_replicas=int(distributed_launch["world_size"]),
            rank=rank,
            shuffle=False,
            seed=seed,
            drop_last=False,
        )
        if distributed_enabled
        else None
    )
    train_loader = DataLoader(
        train_dataset,
        shuffle=train_sampler is None,
        sampler=train_sampler,
        generator=generator,
        **loader_options,
    )
    validation_loader = DataLoader(
        validation_dataset,
        shuffle=False,
        sampler=validation_sampler,
        **loader_options,
    )
    if len(train_dataset) == 0:
        raise PipelineError("the scene split produced no training samples")
    if resume_metadata is not None:
        state_record = resume_metadata.get("training_state")
        if not isinstance(state_record, Mapping) or resume_path is None:
            raise PipelineError(
                "resume checkpoint has no safe optimizer/RNG training-state companion"
            )
        state_path = verify_file_record(state_record, resume_path.parent)
        training_tensors, training_metadata = load_training_state(state_path)
        if int(training_metadata.get("epoch", -1)) != start_epoch - 1:
            raise PipelineError("resume training-state epoch does not match checkpoint")
        if training_metadata.get("model_id") != selected_model:
            raise PipelineError("resume training-state model_id does not match")
        if training_metadata.get("dataset_manifest_sha256") != dataset_record["sha256"]:
            raise PipelineError("resume training-state dataset hash does not match")
        if training_metadata.get("input_contract_sha256") != sha256_json(input_contract):
            raise PipelineError("resume training-state input contract does not match")
        companion_cross_eye_modes = training_metadata.get("cross_eye_modes")
        if companion_cross_eye_modes is not None and not isinstance(
            companion_cross_eye_modes, Mapping
        ):
            raise PipelineError("resume training-state cross-eye modes are invalid")
        if training_cross_eye_modes(
            selected_model, companion_cross_eye_modes
        ) != cross_eye_modes:
            raise PipelineError("resume training-state cross-eye modes do not match")
        if int(training_metadata.get("training_seed", seed)) != seed:
            raise PipelineError("resume training-state seed does not match")
        if training_metadata.get("dataset_projection") != dataset_projection:
            raise PipelineError("resume training-state dataset projection does not match")
        _require_resume_distributed_contract(
            training_metadata, distributed_contract
        )
        companion_initialization = training_metadata.get("initialization")
        if not isinstance(companion_initialization, Mapping):
            raise PipelineError(
                "resume training state has no official OIDN initialization lineage"
            )
        companion_initialization = validate_official_initialization_record(
            companion_initialization, model_id=selected_model
        )
        if companion_initialization != initialization:
            raise PipelineError(
                "resume checkpoint and training-state initialization lineage disagree"
            )
        try:
            _restore_training_state(
                optimizer, generator, torch, training_tensors, training_metadata
            )
        except (KeyError, RuntimeError, TypeError, ValueError) as error:
            raise PipelineError(f"cannot restore optimizer/RNG training state: {error}") from error
        companion_history = list(training_metadata.get("history", []))
        companion_best = float(
            training_metadata.get("best_validation_total", float("inf"))
        )
        if companion_history != history or companion_best != best:
            raise PipelineError("resume checkpoint and training-state history/best disagree")
    max_steps = int(training.get("max_steps", 0))
    swap_training = bool(training.get("swap_training", True))
    dropout_probability = float(training.get("cross_eye_dropout_probability", 0.20))
    erosion_radius = int(training.get("mask_erosion_radius", 1))
    destination.mkdir(parents=True, exist_ok=True)
    run_provenance = provenance(repo)
    fusion = _fusion_contract(selected_model, model_config)

    def save_epoch_checkpoint(label: str, epoch: int) -> None:
        if not is_primary:
            return
        training_tensors, training_metadata = _pack_training_state(
            optimizer,
            generator,
            torch,
            epoch=epoch,
            history=history,
            best=best,
        )
        training_metadata.update(
            {
                "model_id": selected_model,
                "dataset_manifest_sha256": dataset_record["sha256"],
                "input_contract_sha256": sha256_json(input_contract),
                "cross_eye_modes": cross_eye_modes,
                "training_seed": seed,
                "dataset_verification": dataset_verification,
                "dataset_projection": dataset_projection,
                "initialization": initialization,
                "distributed": distributed_contract,
            }
        )
        state_path = destination / f"{label}.training.safetensors"
        save_training_state(state_path, training_tensors, training_metadata)
        metadata = {
            "schema": "tauray.stereo-oidn.checkpoint.v1",
            "model_id": selected_model,
            "model_config": model_config,
            "model_config_sha256": sha256_json(model_config),
            "epoch": epoch,
            "history": history,
            "best_validation_total": best,
            "dataset_manifest_sha256": dataset_record["sha256"],
            "dataset_verification": dataset_verification,
            "dataset_projection": dataset_projection,
            "training_config_sha256": config_record["sha256"],
            "weights_only": True,
            "input_contract": input_contract,
            "input_contract_sha256": sha256_json(input_contract),
            "cross_eye_modes": cross_eye_modes,
            "training_seed": seed,
            "distributed": distributed_contract,
            "geometry_regularization": {
                "cross_eye_dropout_probability": dropout_probability,
                "mask_erosion_radius": erosion_radius,
            },
            "initialization": initialization,
            "fusion": fusion,
            "oidn_upstream": OIDN_UPSTREAM,
            "tauray_provenance": run_provenance,
            "training_state": file_record(state_path, relative_to=destination),
        }
        save_checkpoint(
            destination / f"{label}.safetensors",
            checkpoint_model.state_dict(),
            metadata,
        )

    def run_epoch(loader: Any, optimize: bool) -> dict[str, float]:
        model.train(optimize)
        logs: list[dict[str, float]] = []
        context = torch.enable_grad() if optimize else torch.no_grad()
        total_steps = len(loader)
        if max_steps > 0:
            total_steps = min(total_steps, max_steps)
        with context:
            for step, batch in enumerate(loader):
                if step >= total_steps:
                    break
                value, target, geometry = batch_to_torch(
                    batch,
                    selected_device,
                    input_contract,
                    geometry_fields=active_geometry_fields,
                    require_geometry_fields=True,
                )
                if optimize:
                    geometry = regularize_geometry(
                        geometry,
                        dropout_probability=dropout_probability,
                        erosion_radius=erosion_radius,
                        torch=torch,
                    )
                accumulation_steps = gradient_accumulation_steps if optimize else 1
                group_start = (step // accumulation_steps) * accumulation_steps
                group_size = min(accumulation_steps, total_steps - group_start)
                should_step = step + 1 == group_start + group_size
                if optimize:
                    if step == group_start:
                        optimizer.zero_grad(set_to_none=True)
                synchronize = (
                    model.no_sync()
                    if optimize and distributed_enabled and not should_step
                    else nullcontext()
                )
                with synchronize:
                    _, components = _loss_components(
                        objective,
                        model,
                        selected_model,
                        value,
                        target,
                        geometry,
                        swap_training=swap_training and optimize,
                        input_contract=input_contract,
                        cross_eye_modes=cross_eye_modes,
                    )
                    if optimize:
                        (components["total"] / group_size).backward()
                if optimize and should_step:
                    torch.nn.utils.clip_grad_norm_(
                        parameters, float(training.get("gradient_clip", 1.0))
                    )
                    optimizer.step()
                logs.append(
                    {name: float(component.detach().cpu()) for name, component in components.items()}
                )
        return _distributed_mean_logs(
            logs,
            torch=torch,
            device=selected_device,
            enabled=distributed_enabled,
        )

    for epoch in range(start_epoch, epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        if validation_sampler is not None:
            validation_sampler.set_epoch(epoch)
        if distributed_enabled:
            epoch_seed = seed + epoch * int(distributed_launch["world_size"]) + rank
            _set_seed(epoch_seed, torch)
        train_log = run_epoch(train_loader, True)
        validation_log = (
            run_epoch(validation_loader, False) if len(validation_dataset) else {}
        )
        score = validation_log.get("total", train_log["total"])
        entry = {"epoch": epoch, "train": train_log, "validation": validation_log}
        history.append(entry)
        improved = score < best
        if improved:
            best = score
        save_epoch_checkpoint("last", epoch)
        if improved:
            save_epoch_checkpoint("best", epoch)
        _write_manifest_on_primary(
            is_primary,
            destination / "train_manifest.json",
            {
                "schema": TRAIN_SCHEMA,
                "model_id": selected_model,
                "model_config": model_config,
                "input_contract": input_contract,
                "cross_eye_modes": cross_eye_modes,
                "training_seed": seed,
                "distributed": distributed_contract,
                "output_contract": {
                    "domain": "linear_hdr",
                    "training_loss": input_contract["loss_domain"],
                },
                "config": file_record(config_source),
                "dataset": dataset_record,
                "dataset_verification": dataset_verification,
                "dataset_projection": dataset_projection,
                "initialization": initialization,
                "history": history,
                "best_validation_total": best,
                "fusion": fusion,
                "oidn_upstream": OIDN_UPSTREAM,
                "provenance": run_provenance,
            },
        )
        if distributed_enabled:
            torch.distributed.barrier()
    result = destination / "best.safetensors"
    if distributed_enabled and torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()
    return result


__all__ = [
    "DEFAULT_INPUT_CONTRACT",
    "EXACT_REQUIRED_MAPS",
    "GEOMETRY_FIELDS",
    "OIDN_UPSTREAM",
    "SPLAT_REQUIRED_MAPS",
    "TRAIN_GEOMETRY_FIELDS",
    "batch_to_torch",
    "build_model",
    "decode_model_output",
    "forward_model",
    "normalize_model_features",
    "resolve_checkpoint_model_id",
    "resolve_model_output_root",
    "training_dataset_fields",
    "training_cross_eye_modes",
    "training_geometry_fields",
    "train_model",
    "validate_checkpoint_model_config",
    "validate_dataset_for_model",
]
