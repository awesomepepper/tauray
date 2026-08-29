"""Run the Kitchen 720p C1 overfit experiment without mutating its baseline.

The schedule and frozen fine-tuned Mono warm start exactly match
``run_stereo_oidn_seven_overfit.py``.  C1 artifacts live in a separate root;
the sealed seven-model experiment is read only and recorded by hash.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping

import torch

from stereo_oidn.io import load_checkpoint
from stereo_oidn.oidn_weights import validate_official_initialization_record

from train_stereo_oidn_canonical_warmstart import (
    component_subset,
    state_sha256,
)


MODEL_ID = "centered-trunk-h4-splat"
H2_MODEL_ID = "centered-trunk-h2-splat"
H4_H2_MODEL_ID = "centered-trunk-h4-h2-splat"
H4_H2_COMPACT_MODEL_ID = "centered-trunk-h4-h2-compact-splat"
DEFAULT_ROOT = Path(r"G:\stereo-oidn-kitchen-720p-c1-h4-overfit")
DEFAULT_H2_ROOT = Path(r"G:\stereo-oidn-kitchen-720p-h2-overfit")
DEFAULT_H4_H2_ROOT = Path(r"G:\stereo-oidn-kitchen-720p-h4-h2-overfit")
DEFAULT_H4_H2_COMPACT_ROOT = Path(
    r"G:\stereo-oidn-kitchen-720p-h4-h2-compact-overfit"
)
DEFAULT_REFERENCE = Path(
    r"G:\stereo-oidn-kitchen-720p-seven-model-overfit"
)
DEFAULT_SOURCE = Path(
    r"G:\stereo-oidn-kitchen-720p-official-finetune-overfit"
)
DEFAULT_DATASET = Path(
    r"G:\stereo-oidn-kitchen-720p-overfit\dataset\dataset_manifest.json"
)
C1_PREFIXES = ("center_fusion.", "return_blend.")
H4_H2_COMPACT_PREFIXES = (
    "center_fusion.",
    "transfer_compress.",
    "transfer_gate.",
    "eye_fusion.",
)
H4_H2_PREFIXES = (
    "center_fusion.",
    "transfer_gate.",
    "eye_fusion.",
)
MODEL_SPECS = {
    MODEL_ID: {
        "slug": "c1",
        "architecture": "centered-trunk-h4-splat",
        "canonical_component": "c1",
        "prefixes": C1_PREFIXES,
        "schema_slug": "c1",
    },
    H2_MODEL_ID: {
        "slug": "h2",
        "architecture": "centered-trunk-v1",
        "canonical_component": "h2",
        "prefixes": C1_PREFIXES,
        "schema_slug": "h2",
    },
    H4_H2_COMPACT_MODEL_ID: {
        "slug": "h4-h2-compact",
        "architecture": "centered-trunk-h4-h2-compact-v1",
        "canonical_component": "h4-h2-compact",
        "prefixes": H4_H2_COMPACT_PREFIXES,
        "schema_slug": "h4-h2-compact",
    },
    H4_H2_MODEL_ID: {
        "slug": "h4-h2",
        "architecture": "centered-trunk-h4-h2-v1",
        "canonical_component": "h4-h2",
        "prefixes": H4_H2_PREFIXES,
        "schema_slug": "h4-h2",
    },
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def file_record(path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": sha256(path),
    }


def write_json(path: Path, value: Mapping[str, Any]) -> None:
    payload = json.dumps(value, indent=2, ensure_ascii=False) + "\n"
    if path.exists() and path.read_text(encoding="utf-8") != payload:
        raise RuntimeError(f"refusing to overwrite a different artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(payload, encoding="utf-8")


def _profile(
    *,
    root: Path,
    source: Path,
    dataset: Path,
    smoke: bool,
    model_id: str = MODEL_ID,
) -> dict[str, Any]:
    specification = MODEL_SPECS[model_id]
    slug = str(specification["slug"])
    output_group = "smoke" if smoke else "training"
    return {
        "schema": "tauray.stereo-oidn.pipeline-profile.v1",
        "name": (
            f"kitchen-720p-{slug}-smoke"
            if smoke
            else f"kitchen-720p-{slug}-overfit-300"
        ),
        "training": {
            "model_id": model_id,
            "dataset_manifest": str(dataset),
            "output_root": str(root / output_group / "{model_id}"),
            "seed": 20260825,
            "epochs": 1 if smoke else 50,
            "max_steps": 1 if smoke else 0,
            "batch_size": 1,
            "workers": 0,
            "verify_hashes": True,
            "learning_rate": 0.001,
            "weight_decay": 0.0,
            "gradient_clip": 1.0,
            "freeze_mono": True,
            "swap_training": False,
            "cross_eye_dropout_probability": 0.0,
            "mask_erosion_radius": 0,
            "official_initializer": {
                "required": True,
                "registry_id": (
                    "oidn-2.5.1-rt-hdr-calb-cnrm-balanced"
                ),
                "path": str(
                    source
                    / "official"
                    / "oidn-2.5.1"
                    / "rt_hdr_calb_cnrm.tza"
                ),
            },
            "input_contract": {
                "color_transfer": "oidn-pu2-v2.5.1",
                "peak_luminance": 100.0,
                "exposure_convention": (
                    "unity_linear_exposure_no_autoexposure"
                ),
            },
            "loss_weights": {
                "residual_consistency": 0.0,
                "swap": 0.0,
                "fallback": 0.0,
                "gate": 0.0,
            },
        },
        "evaluation": {
            "dataset_manifest": str(dataset),
            "output_root": str(root / "evaluation" / f"{slug}-internal"),
            "split": "train",
            "batch_size": 1,
            "workers": 0,
            "verify_hashes": True,
            "bootstrap_replicates": 200,
            "bootstrap_seed": 20260825,
            "require_four_grid": False,
            "min_paired_scenes": 0,
            "include_no_denoise": False,
            "checkpoints": [
                {
                    "model_id": model_id,
                    "path": str(
                        root / "training" / model_id / "best.safetensors"
                    ),
                }
            ],
        },
    }


def prepare(
    root: Path,
    reference: Path,
    source: Path,
    dataset: Path,
    repo: Path,
    model_id: str = MODEL_ID,
) -> Path:
    specification = MODEL_SPECS[model_id]
    required = (
        dataset,
        reference / "evaluation" / "comparison.json",
        reference / "visuals" / "overall-comparison.png",
        source / "training" / "mono" / "best.safetensors",
        source / "official" / "oidn-2.5.1" / "rt_hdr_calb_cnrm.tza",
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise RuntimeError(f"required artifacts are missing: {missing}")
    for name in (
        "config",
        "run-logs",
        "smoke",
        "training",
        "validation",
        "predictions",
        "evaluation",
        "timing",
        "visuals",
        "report",
    ):
        (root / name).mkdir(parents=True, exist_ok=True)
    write_json(
        root / "config" / "pipeline.json",
        _profile(
            root=root,
            source=source,
            dataset=dataset,
            smoke=False,
            model_id=model_id,
        ),
    )
    write_json(
        root / "config" / "smoke.json",
        _profile(
            root=root,
            source=source,
            dataset=dataset,
            smoke=True,
            model_id=model_id,
        ),
    )
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    dirty = bool(
        subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=repo,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    )
    manifest = {
        "schema": (
            f"tauray.stereo-oidn.{specification['schema_slug']}-"
            "overfit-experiment.v1"
        ),
        "root": str(root),
        "model_id": model_id,
        "architecture": specification["architecture"],
        "training_updates": 300,
        "schedule": "50 complete epochs x 6 stereo pairs",
        "resolution": {"width": 1280, "height": 720},
        "reference_spp": 4096,
        "dataset": file_record(dataset),
        "mono_checkpoint": file_record(
            source / "training" / "mono" / "best.safetensors"
        ),
        "official_weights": file_record(
            source
            / "official"
            / "oidn-2.5.1"
            / "rt_hdr_calb_cnrm.tza"
        ),
        "sealed_reference_experiment": {
            "root": str(reference),
            "comparison": file_record(
                reference / "evaluation" / "comparison.json"
            ),
            "visual": file_record(
                reference / "visuals" / "overall-comparison.png"
            ),
        },
        "repository": {
            "path": str(repo),
            "revision": revision,
            "dirty_at_prepare": dirty,
        },
    }
    destination = root / "experiment_manifest.json"
    write_json(destination, manifest)
    print(destination, flush=True)
    return destination


def checkpoint_complete(path: Path, expected_epoch: int) -> bool:
    if not path.is_file():
        return False
    _, metadata = load_checkpoint(path)
    return int(metadata.get("epoch", -1)) == expected_epoch


def run_training(
    *,
    stage: str,
    root: Path,
    source: Path,
    dataset: Path,
    repo: Path,
    model_id: str = MODEL_ID,
) -> None:
    if stage not in {"smoke", "training"}:
        raise ValueError(stage)
    expected_epoch = 0 if stage == "smoke" else 49
    destination = root / stage / model_id
    last = destination / "last.safetensors"
    if checkpoint_complete(last, expected_epoch):
        print(f"SKIP {stage} {model_id}: complete", flush=True)
        return
    wrapper = repo / "tools" / "train_stereo_oidn_canonical_warmstart.py"
    command = [
        sys.executable,
        str(wrapper),
        "--config",
        str(root / "config" / ("smoke.json" if stage == "smoke" else "pipeline.json")),
        "--dataset-manifest",
        str(dataset),
        "--output-root",
        str(root / stage / "{model_id}"),
        "--model-id",
        model_id,
        "--mono-checkpoint",
        str(source / "training" / "mono" / "best.safetensors"),
        "--initial-weights",
        str(
            source
            / "official"
            / "oidn-2.5.1"
            / "rt_hdr_calb_cnrm.tza"
        ),
        "--device",
        "cuda",
        "--repo",
        str(repo),
    ]
    if last.is_file():
        command.extend(("--resume", str(last)))
    log_path = root / "run-logs" / f"{stage}-{model_id}.log"
    print(f"START {stage} {model_id}", flush=True)
    with log_path.open("a", encoding="utf-8") as log:
        log.write("COMMAND " + subprocess.list2cmdline(command) + "\n")
        log.flush()
        result = subprocess.run(
            command,
            cwd=repo,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
        )
    if result.returncode:
        raise RuntimeError(
            f"{stage} failed with code {result.returncode}; see {log_path}"
        )
    if not checkpoint_complete(last, expected_epoch):
        raise RuntimeError(f"{stage} returned without a complete checkpoint")
    print(f"DONE {stage} {model_id}", flush=True)


def _finite_history(history: list[Mapping[str, Any]]) -> bool:
    return all(
        math.isfinite(float(value))
        for entry in history
        for section in ("train", "validation")
        for value in dict(entry.get(section, {})).values()
    )


def audit(
    *,
    stage: str,
    root: Path,
    source: Path,
    model_id: str = MODEL_ID,
) -> Path:
    specification = MODEL_SPECS[model_id]
    expected_epoch = 0 if stage == "smoke" else 49
    expected_history = 1 if stage == "smoke" else 50
    mono_path = source / "training" / "mono" / "best.safetensors"
    mono_state, mono_metadata = load_checkpoint(mono_path)
    best_path = root / stage / model_id / "best.safetensors"
    last_path = root / stage / model_id / "last.safetensors"
    best_state, best_metadata = load_checkpoint(best_path)
    last_state, last_metadata = load_checkpoint(last_path)
    history = list(last_metadata.get("history", []))
    if int(last_metadata.get("epoch", -1)) != expected_epoch:
        raise RuntimeError(f"incomplete {stage} epoch")
    if len(history) != expected_history or not _finite_history(history):
        raise RuntimeError(f"invalid {stage} history")
    for label, state in (("best", best_state), ("last", last_state)):
        for name, tensor in mono_state.items():
            if not torch.equal(state[f"mono.{name}"], tensor):
                raise RuntimeError(f"{label} changed frozen Mono tensor {name}")

    warm = dict(best_metadata.get("model_config", {}).get("warm_start", {}))
    canonical = dict(warm.get("canonical_components", {}))
    canonical_component = str(specification["canonical_component"])
    if set(canonical) != {canonical_component}:
        raise RuntimeError(
            f"unexpected {model_id} canonical record: {set(canonical)}"
        )
    record = dict(canonical[canonical_component])
    if record.get("strength_parameters") != []:
        raise RuntimeError(f"{model_id} must not claim a path-C stereo_strength")
    initial_hash = str(record.get("sha256"))
    prefixes = tuple(specification["prefixes"])
    final_hash = state_sha256(component_subset(last_state, prefixes))
    if stage == "training" and initial_hash == final_hash:
        raise RuntimeError(f"{model_id} trainable state did not change after 300 updates")
    initialization = validate_official_initialization_record(
        best_metadata.get("initialization", {}), model_id=model_id
    )
    component_fields = (
        {
            "canonical_c1": record,
            "initial_c1_sha256": initial_hash,
            "final_c1_sha256": final_hash,
        }
        if model_id == MODEL_ID
        else {
            "canonical_component": record,
            "initial_component_sha256": initial_hash,
            "final_component_sha256": final_hash,
        }
    )
    report = {
        "schema": (
            f"tauray.stereo-oidn.{specification['schema_slug']}-overfit-audit.v1"
        ),
        "status": "pass",
        "stage": stage,
        "model_id": model_id,
        "best_checkpoint": file_record(best_path),
        "best_epoch": int(best_metadata.get("epoch", -1)),
        "last_checkpoint": file_record(last_path),
        "last_epoch": int(last_metadata.get("epoch", -1)),
        "epochs": len(history),
        "updates": len(history) * (1 if stage == "smoke" else 6),
        "finite_history": True,
        "mono_checkpoint": {
            **file_record(mono_path),
            "epoch": int(mono_metadata.get("epoch", -1)),
        },
        "frozen_mono_bitwise_equal": True,
        **component_fields,
        "trainable_state_changed": initial_hash != final_hash,
        "official_initialization": initialization,
        "exact_mono_fallback_claimed": False,
    }
    destination = root / "validation" / f"{stage}_audit.json"
    write_json(destination, report)
    print(destination, flush=True)
    return destination


def evaluate(
    root: Path, repo: Path, model_id: str = MODEL_ID
) -> None:
    slug = str(MODEL_SPECS[model_id]["slug"])
    config = root / "config" / "pipeline.json"
    checkpoint = root / "training" / model_id / "best.safetensors"
    command = [
        sys.executable,
        "-m",
        "stereo_oidn",
        "evaluate",
        "--config",
        str(config),
        "--output-root",
        str(root / "evaluation" / f"{slug}-internal"),
        "--checkpoint",
        f"{model_id}={checkpoint}",
        "--model-id",
        model_id,
        "--device",
        "cuda",
        "--repo",
        str(repo),
    ]
    log_path = root / "run-logs" / f"evaluate-{slug}-internal.log"
    with log_path.open("a", encoding="utf-8") as log:
        log.write("COMMAND " + subprocess.list2cmdline(command) + "\n")
        log.flush()
        result = subprocess.run(
            command,
            cwd=repo,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
        )
    if result.returncode:
        raise RuntimeError(f"{model_id} evaluation failed; see {log_path}")
    print(root / "evaluation" / f"{slug}-internal" / "summary.json", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command",
        choices=(
            "prepare",
            "smoke",
            "train",
            "audit-smoke",
            "audit-training",
            "evaluate",
            "all",
        ),
    )
    parser.add_argument(
        "--model-id", choices=tuple(MODEL_SPECS), default=MODEL_ID
    )
    parser.add_argument("--root", type=Path)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    default_root = (
        DEFAULT_H4_H2_COMPACT_ROOT
        if args.model_id == H4_H2_COMPACT_MODEL_ID
        else DEFAULT_H4_H2_ROOT
        if args.model_id == H4_H2_MODEL_ID
        else DEFAULT_H2_ROOT
        if args.model_id == H2_MODEL_ID
        else DEFAULT_ROOT
    )
    root = (args.root or default_root).resolve()
    reference = args.reference.resolve()
    source = args.source.resolve()
    dataset = args.dataset.resolve()
    repo = args.repo.resolve()
    if args.command in {"prepare", "all"}:
        prepare(root, reference, source, dataset, repo, args.model_id)
    if args.command in {"smoke", "all"}:
        run_training(
            stage="smoke",
            root=root,
            source=source,
            dataset=dataset,
            repo=repo,
            model_id=args.model_id,
        )
    if args.command in {"audit-smoke", "all"}:
        audit(
            stage="smoke", root=root, source=source, model_id=args.model_id
        )
    if args.command in {"train", "all"}:
        run_training(
            stage="training",
            root=root,
            source=source,
            dataset=dataset,
            repo=repo,
            model_id=args.model_id,
        )
    if args.command in {"audit-training", "all"}:
        audit(
            stage="training", root=root, source=source, model_id=args.model_id
        )
    if args.command in {"evaluate", "all"}:
        evaluate(root, repo, args.model_id)


if __name__ == "__main__":
    main()
