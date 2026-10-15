"""Train one stereo OIDN model from a frozen fine-tuned Mono checkpoint.

This wrapper makes A/B/C initialization comparable across the full 2^3
factorial experiment.  A component receives the same deterministic initial
state whether it is trained alone or inside AB/AC/BC/ABC.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Callable, Mapping

import torch

from stereo_oidn import MODEL_IDS, model_components
from stereo_oidn import train as training
from stereo_oidn.io import PipelineError, load_checkpoint
from stereo_oidn.oidn_weights import (
    official_initialization_identity,
    validate_official_initialization_record,
)


COMPONENT_SPECS = {
    "h4-h2-pa": {
        "model_id": "centered-trunk-h4-h2-pa-splat",
        "seed_offset": 909,
        "prefixes": ("center_fusion.", "transfer_gate."),
        "requires_stereo_strength": False,
    },
    "decision": {
        "model_id": "decision",
        "seed_offset": 101,
        "prefixes": ("experts.", "router.", "gate."),
        "requires_stereo_strength": True,
    },
    "adapter": {
        "model_id": "adapter-h4",
        "seed_offset": 202,
        "prefixes": ("source_projection.", "adapter."),
        "requires_stereo_strength": True,
    },
    "centered": {
        "model_id": "centered-h8-h16-splat",
        "seed_offset": 303,
        "prefixes": ("center_h8.", "center_h16."),
        "requires_stereo_strength": True,
    },
    "c1": {
        "model_id": "centered-trunk-h4-splat",
        "seed_offset": 404,
        "prefixes": ("center_fusion.", "return_blend."),
        "requires_stereo_strength": False,
    },
    "c1-fast": {
        "model_id": "centered-trunk-h4-fast-splat",
        "seed_offset": 505,
        "prefixes": ("center_fusion.", "return_blend."),
        "requires_stereo_strength": False,
    },
    "h4-h2-compact": {
        "model_id": "centered-trunk-h4-h2-compact-splat",
        "seed_offset": 606,
        "prefixes": (
            "center_fusion.",
            "transfer_compress.",
            "transfer_gate.",
            "eye_fusion.",
        ),
        "requires_stereo_strength": False,
    },
    "h4-h2": {
        "model_id": "centered-trunk-h4-h2-splat",
        "seed_offset": 808,
        "prefixes": (
            "center_fusion.",
            "transfer_gate.",
            "eye_fusion.",
        ),
        "requires_stereo_strength": False,
    },
    "h2": {
        "model_id": "centered-trunk-h2-splat",
        "seed_offset": 707,
        "prefixes": ("center_fusion.", "return_blend."),
        "requires_stereo_strength": False,
    },
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def state_sha256(state: Mapping[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name in sorted(state):
        tensor = state[name].detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(b"\0")
        digest.update(json.dumps(list(tensor.shape)).encode("ascii"))
        digest.update(b"\0")
        digest.update(tensor.numpy().tobytes(order="C"))
    return digest.hexdigest()


def component_subset(
    state: Mapping[str, torch.Tensor], prefixes: tuple[str, ...]
) -> dict[str, torch.Tensor]:
    selected = {
        name: tensor
        for name, tensor in state.items()
        if name.startswith(prefixes)
    }
    if not selected:
        raise RuntimeError(f"no state tensors matched prefixes {prefixes!r}")
    return selected


def canonical_component_state(
    component: str,
    *,
    base_seed: int,
    build_model: Callable[[str], tuple[torch.nn.Module, dict]],
) -> tuple[dict[str, torch.Tensor], dict[str, object]]:
    spec = COMPONENT_SPECS[component]
    seed = base_seed + int(spec["seed_offset"])
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        source, _ = build_model(str(spec["model_id"]))
    prefixes = tuple(spec["prefixes"])
    selected = {
        name: tensor.detach().cpu().clone()
        for name, tensor in component_subset(source.state_dict(), prefixes).items()
    }
    del source
    return selected, {
        "component": component,
        "standalone_model_id": str(spec["model_id"]),
        "seed": seed,
        "prefixes": list(prefixes),
        "tensor_count": len(selected),
        "element_count": int(sum(tensor.numel() for tensor in selected.values())),
        "sha256_before_strength_override": state_sha256(selected),
    }


def canonicalize_model_components(
    model: torch.nn.Module,
    model_id: str,
    *,
    base_seed: int,
    stereo_strength: float,
    build_model: Callable[[str], tuple[torch.nn.Module, dict]],
) -> dict[str, dict[str, object]]:
    # The deployable H/4 centered trunk is evaluated as C1. Its parameters are
    # deliberately isolated from legacy path C's H/8/H/16 residual modules.
    if model_id == "centered-trunk-h4-splat":
        components = ["c1"]
    elif model_id == "centered-trunk-h4-fast-splat":
        components = ["c1-fast"]
    elif model_id == "centered-trunk-h4-h2-compact-splat":
        components = ["h4-h2-compact"]
    elif model_id == "centered-trunk-h4-h2-splat":
        components = ["h4-h2"]
    elif model_id == "centered-trunk-h4-h2-pa-splat":
        components = ["h4-h2-pa"]
    elif model_id == "centered-trunk-h2-splat":
        components = ["h2"]
    else:
        components = sorted(model_components(model_id))
    if not components:
        raise RuntimeError(f"{model_id} has no stereo component")
    destination = model.state_dict()
    records: dict[str, dict[str, object]] = {}
    for component in components:
        selected, record = canonical_component_state(
            component, base_seed=base_seed, build_model=build_model
        )
        for name, tensor in selected.items():
            if name not in destination:
                raise RuntimeError(
                    f"{model_id} has no destination tensor for {component}: {name}"
                )
            if destination[name].shape != tensor.shape:
                raise RuntimeError(
                    f"shape mismatch for {model_id}/{name}: "
                    f"{tuple(destination[name].shape)} != {tuple(tensor.shape)}"
                )
            destination[name] = tensor
        records[component] = record
    model.load_state_dict(destination, strict=True)

    strength_names: list[str] = []
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith("stereo_strength"):
                parameter.fill_(stereo_strength)
                strength_names.append(name)
    requires_strength = any(
        bool(COMPONENT_SPECS[component]["requires_stereo_strength"])
        for component in components
    )
    if requires_strength and not strength_names:
        raise RuntimeError(f"{model_id} exposes no stereo_strength parameter")

    final_state = model.state_dict()
    for component in components:
        prefixes = tuple(COMPONENT_SPECS[component]["prefixes"])
        subset = component_subset(final_state, prefixes)
        records[component].update(
            {
                "sha256": state_sha256(subset),
                "stereo_strength": (
                    stereo_strength
                    if COMPONENT_SPECS[component]["requires_stereo_strength"]
                    else None
                ),
                "strength_parameters": [
                    name for name in strength_names if name.startswith(prefixes)
                ],
            }
        )
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--dataset-manifest", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--model-id", required=True, choices=MODEL_IDS)
    parser.add_argument("--mono-checkpoint", required=True)
    parser.add_argument("--initial-weights", required=True)
    parser.add_argument("--stereo-strength", type=float, default=0.05)
    parser.add_argument("--paired-initializer")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--repo", required=True)
    parser.add_argument("--resume")
    args = parser.parse_args()
    if args.model_id == "mono":
        raise SystemExit("canonical warm-start is only for stereo model IDs")

    config_path = Path(args.config).resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    training_config = dict(config.get("training", config))
    base_seed = int(training_config.get("seed", 20260825))
    if training_config.get("freeze_mono") is not True:
        raise SystemExit("canonical warm-start requires training.freeze_mono=true")

    mono_checkpoint = Path(args.mono_checkpoint).resolve()
    mono_state, mono_metadata = load_checkpoint(mono_checkpoint)
    if mono_metadata.get("model_id") != "mono":
        raise SystemExit("--mono-checkpoint is not a mono checkpoint")
    mono_initialization = validate_official_initialization_record(
        mono_metadata.get("initialization", {}), model_id="mono"
    )
    paired_initializer = (
        Path(args.paired_initializer).resolve()
        if args.paired_initializer
        else None
    )
    paired_state = None
    paired_metadata: Mapping[str, object] | None = None
    if paired_initializer is not None:
        paired_state, loaded_metadata = load_checkpoint(paired_initializer)
        paired_metadata = dict(loaded_metadata)
        if paired_metadata.get("schema") != (
            "tauray.stereo-oidn.causal-paired-initializer.v1"
        ):
            raise SystemExit("--paired-initializer has an unsupported schema")
        if paired_metadata.get("model_id") != args.model_id:
            raise SystemExit("--paired-initializer model_id does not match")
        if int(paired_metadata.get("training_seed", -1)) != base_seed:
            raise SystemExit("--paired-initializer training seed does not match")
        if paired_metadata.get("mono_checkpoint_sha256") != sha256(mono_checkpoint):
            raise SystemExit("--paired-initializer Mono checkpoint does not match")

    base_build_model = training.build_model
    base_apply_official = training.apply_official_mono_weights
    built_models: list[torch.nn.Module] = []

    def build_warm_model(model_id: str):
        model, model_config = base_build_model(model_id)
        if not hasattr(model, "mono"):
            raise RuntimeError(f"{model_id} has no mono backbone")
        canonical = canonicalize_model_components(
            model,
            model_id,
            base_seed=base_seed,
            stereo_strength=args.stereo_strength,
            build_model=base_build_model,
        )
        if paired_state is not None and paired_metadata is not None:
            recorded_components = dict(
                paired_metadata.get("canonical_components", {})
            )
            expected_hashes = {
                name: record["sha256"] for name, record in canonical.items()
            }
            recorded_hashes = {
                name: dict(record).get("sha256")
                for name, record in recorded_components.items()
            }
            if recorded_hashes != expected_hashes:
                raise RuntimeError(
                    "paired initializer canonical component hashes do not match"
                )
            model.load_state_dict(paired_state, strict=True)
        config_record = dict(model_config)
        config_record["warm_start"] = {
            "mono_checkpoint": str(mono_checkpoint),
            "mono_checkpoint_sha256": sha256(mono_checkpoint),
            "mono_epoch": int(mono_metadata.get("epoch", -1)),
            "mono_initialization_identity": official_initialization_identity(
                mono_initialization
            ),
            "freeze_mono": True,
            "stereo_strength_initial": args.stereo_strength,
            "canonical_component_base_seed": base_seed,
            "canonical_components": canonical,
            "ordering": (
                "canonical_stereo_components_then_official_tza_then_"
                "finetuned_mono_checkpoint"
            ),
        }
        if paired_initializer is not None:
            config_record["warm_start"]["paired_initializer"] = {
                "path": str(paired_initializer),
                "sha256": sha256(paired_initializer),
            }
        built_models.append(model)
        return model, config_record

    def apply_official_then_warm(model, source):
        record = base_apply_official(model, source)
        source_identity = official_initialization_identity(record)
        mono_identity = official_initialization_identity(mono_initialization)
        if source_identity != mono_identity:
            raise PipelineError(
                "official archive does not match the Mono checkpoint initializer"
            )
        model.mono.load_state_dict(mono_state, strict=True)
        return record

    training.build_model = build_warm_model
    training.apply_official_mono_weights = apply_official_then_warm
    try:
        result = training.train_model(
            config_path,
            dataset_manifest=args.dataset_manifest,
            output_root=args.output_root,
            model_id=args.model_id,
            device=args.device,
            resume=args.resume,
            initial_weights=None if args.resume else args.initial_weights,
            repo=args.repo,
        )
    finally:
        training.build_model = base_build_model
        training.apply_official_mono_weights = base_apply_official
    if len(built_models) != 1:
        raise RuntimeError(f"expected exactly one model build, got {len(built_models)}")
    print(result, flush=True)


if __name__ == "__main__":
    main()
