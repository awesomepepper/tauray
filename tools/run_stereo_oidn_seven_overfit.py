"""Orchestrate the seven-model Kitchen 720p stereo OIDN overfit study."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping

import torch

from stereo_oidn.io import load_checkpoint


SEVEN_MODELS = (
    "decision",
    "adapter-h4",
    "centered-h8-h16-splat",
    "decision-adapter-h4",
    "decision-centered-h8-h16-splat",
    "adapter-h4-centered-h8-h16-splat",
    "decision-adapter-h4-centered-h8-h16-splat",
)
COMPONENTS = {
    "decision": "decision",
    "adapter": "adapter-h4",
    "centered": "centered-h8-h16-splat",
}
DEFAULT_ROOT = Path(r"G:\stereo-oidn-kitchen-720p-seven-model-overfit")
DEFAULT_SOURCE = Path(
    r"G:\stereo-oidn-kitchen-720p-official-finetune-overfit"
)
DEFAULT_DATASET = Path(
    r"G:\stereo-oidn-kitchen-720p-overfit\dataset\dataset_manifest.json"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: Mapping[str, Any]) -> None:
    payload = json.dumps(value, indent=2, ensure_ascii=False) + "\n"
    if path.exists() and path.read_text(encoding="utf-8") != payload:
        raise RuntimeError(f"refusing to overwrite a different artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(payload, encoding="utf-8")


def _training_profile(
    *, root: Path, source: Path, dataset: Path, smoke: bool
) -> dict[str, Any]:
    official = source / "official" / "oidn-2.5.1" / "rt_hdr_calb_cnrm.tza"
    epochs = 1 if smoke else 50
    max_steps = 1 if smoke else 0
    output_group = "smoke" if smoke else "training"
    return {
        "schema": "tauray.stereo-oidn.pipeline-profile.v1",
        "name": (
            "kitchen-720p-seven-model-canonical-smoke"
            if smoke
            else "kitchen-720p-seven-model-canonical-overfit-300"
        ),
        "training": {
            "model_id": "decision",
            "dataset_manifest": str(dataset),
            "output_root": str(root / output_group / "{model_id}"),
            "seed": 20260825,
            "epochs": epochs,
            "max_steps": max_steps,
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
                "registry_id": "oidn-2.5.1-rt-hdr-calb-cnrm-balanced",
                "path": str(official),
            },
            "input_contract": {
                "color_transfer": "oidn-pu2-v2.5.1",
                "peak_luminance": 100.0,
                "exposure_convention": "unity_linear_exposure_no_autoexposure",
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
            "output_root": str(root / "evaluation" / "stereo-internal"),
            "split": "train",
            "batch_size": 1,
            "workers": 0,
            "verify_hashes": True,
            "bootstrap_replicates": 200,
            "bootstrap_seed": 20260825,
            "require_four_grid": False,
            "min_paired_scenes": 0,
            "include_no_denoise": True,
            "checkpoints": [
                {
                    "model_id": "mono",
                    "path": str(source / "training" / "mono" / "best.safetensors"),
                },
                *[
                    {
                        "model_id": model_id,
                        "path": str(
                            root / "training" / model_id / "best.safetensors"
                        ),
                    }
                    for model_id in SEVEN_MODELS
                ],
            ],
        },
    }


def prepare(root: Path, source: Path, dataset: Path, repo: Path) -> None:
    required = (
        dataset,
        source / "training" / "mono" / "best.safetensors",
        source / "official" / "oidn-2.5.1" / "rt_hdr_calb_cnrm.tza",
        source / "visuals" / "predictions" / "inputs.npz",
        source / "visuals" / "predictions" / "official-pretrained.npz",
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
        "visuals",
        "report",
    ):
        (root / name).mkdir(parents=True, exist_ok=True)
    pipeline = _training_profile(
        root=root, source=source, dataset=dataset, smoke=False
    )
    smoke = _training_profile(root=root, source=source, dataset=dataset, smoke=True)
    write_json(root / "config" / "pipeline.json", pipeline)
    write_json(root / "config" / "smoke.json", smoke)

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
        "schema": "tauray.stereo-oidn.seven-overfit-experiment.v1",
        "root": str(root),
        "models": list(SEVEN_MODELS),
        "excluded": [
            "centered-h8-h16-exact",
            "decision-centered-h8-h16-exact",
            "adapter-h4-centered-h8-h16-exact",
            "decision-adapter-h4-centered-h8-h16-exact",
        ],
        "training_updates": 300,
        "schedule": "50 complete epochs x 6 stereo pairs",
        "dataset": {
            "path": str(dataset),
            "sha256": sha256(dataset),
        },
        "mono_checkpoint": {
            "path": str(source / "training" / "mono" / "best.safetensors"),
            "sha256": sha256(
                source / "training" / "mono" / "best.safetensors"
            ),
        },
        "official_weights": {
            "path": str(
                source / "official" / "oidn-2.5.1" / "rt_hdr_calb_cnrm.tza"
            ),
            "sha256": sha256(
                source / "official" / "oidn-2.5.1" / "rt_hdr_calb_cnrm.tza"
            ),
        },
        "baseline_predictions": {
            name: {
                "path": str(source / "visuals" / "predictions" / filename),
                "sha256": sha256(
                    source / "visuals" / "predictions" / filename
                ),
            }
            for name, filename in (
                ("inputs", "inputs.npz"),
                ("official_oidn", "official-pretrained.npz"),
            )
        },
        "repository": {
            "path": str(repo),
            "revision": revision,
            "dirty_at_prepare": dirty,
        },
    }
    write_json(root / "experiment_manifest.json", manifest)
    print(root / "experiment_manifest.json", flush=True)


def checkpoint_complete(path: Path, expected_epoch: int) -> bool:
    if not path.is_file():
        return False
    _, metadata = load_checkpoint(path)
    return int(metadata.get("epoch", -1)) == expected_epoch


def _run_one(
    *,
    model_id: str,
    stage: str,
    root: Path,
    source: Path,
    dataset: Path,
    repo: Path,
) -> None:
    if stage not in {"smoke", "training"}:
        raise ValueError(stage)
    expected_epoch = 0 if stage == "smoke" else 49
    destination = root / stage / model_id
    last = destination / "last.safetensors"
    if checkpoint_complete(last, expected_epoch):
        print(f"SKIP {stage} {model_id}: complete", flush=True)
        return
    resume = last if last.is_file() else None
    config_name = "smoke.json" if stage == "smoke" else "pipeline.json"
    wrapper = repo / "tools" / "train_stereo_oidn_canonical_warmstart.py"
    command = [
        sys.executable,
        str(wrapper),
        "--config",
        str(root / "config" / config_name),
        "--dataset-manifest",
        str(dataset),
        "--output-root",
        str(root / stage / "{model_id}"),
        "--model-id",
        model_id,
        "--mono-checkpoint",
        str(source / "training" / "mono" / "best.safetensors"),
        "--initial-weights",
        str(source / "official" / "oidn-2.5.1" / "rt_hdr_calb_cnrm.tza"),
        "--stereo-strength",
        "0.05",
        "--device",
        "cuda",
        "--repo",
        str(repo),
    ]
    if resume is not None:
        command.extend(("--resume", str(resume)))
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
            f"{stage} failed for {model_id} with code {result.returncode}; "
            f"see {log_path}"
        )
    if not checkpoint_complete(last, expected_epoch):
        raise RuntimeError(f"{stage} {model_id} returned without a complete checkpoint")
    print(f"DONE {stage} {model_id}", flush=True)


def run_stage(
    stage: str, root: Path, source: Path, dataset: Path, repo: Path
) -> None:
    for model_id in SEVEN_MODELS:
        _run_one(
            model_id=model_id,
            stage=stage,
            root=root,
            source=source,
            dataset=dataset,
            repo=repo,
        )
    audit(root=root, source=source, stage=stage)


def _finite_history(history: list[Mapping[str, Any]]) -> bool:
    return all(
        math.isfinite(float(value))
        for entry in history
        for section in ("train", "validation")
        for value in dict(entry.get(section, {})).values()
    )


def audit(*, root: Path, source: Path, stage: str) -> Path:
    if stage not in {"smoke", "training"}:
        raise ValueError(stage)
    expected_epoch = 0 if stage == "smoke" else 49
    expected_history = 1 if stage == "smoke" else 50
    mono_state, mono_metadata = load_checkpoint(
        source / "training" / "mono" / "best.safetensors"
    )
    records = []
    component_hashes: dict[str, set[str]] = {name: set() for name in COMPONENTS}
    for model_id in SEVEN_MODELS:
        best_path = root / stage / model_id / "best.safetensors"
        last_path = root / stage / model_id / "last.safetensors"
        best_state, best_metadata = load_checkpoint(best_path)
        last_state, last_metadata = load_checkpoint(last_path)
        history = list(last_metadata.get("history", []))
        if int(last_metadata.get("epoch", -1)) != expected_epoch:
            raise RuntimeError(f"{model_id}: incomplete {stage} epoch")
        if len(history) != expected_history or not _finite_history(history):
            raise RuntimeError(f"{model_id}: invalid {stage} history")
        for label, state in (("best", best_state), ("last", last_state)):
            for name, tensor in mono_state.items():
                if not torch.equal(state[f"mono.{name}"], tensor):
                    raise RuntimeError(
                        f"{model_id}: {label} changed frozen Mono tensor {name}"
                    )
        warm = dict(best_metadata.get("model_config", {}).get("warm_start", {}))
        canonical = dict(warm.get("canonical_components", {}))
        expected_components = {
            name for name, token in COMPONENTS.items() if token in model_id
        }
        if set(canonical) != expected_components:
            raise RuntimeError(
                f"{model_id}: canonical components {set(canonical)} != "
                f"{expected_components}"
            )
        for component, record in canonical.items():
            component_hashes[component].add(str(record["sha256"]))
        records.append(
            {
                "model_id": model_id,
                "best_checkpoint": str(best_path),
                "best_sha256": sha256(best_path),
                "best_epoch": int(best_metadata.get("epoch", -1)),
                "last_checkpoint": str(last_path),
                "last_sha256": sha256(last_path),
                "last_epoch": int(last_metadata.get("epoch", -1)),
                "epochs": len(history),
                "updates": len(history) * (1 if stage == "smoke" else 6),
                "finite_history": True,
                "frozen_mono_bitwise_equal": True,
                "canonical_components": canonical,
            }
        )
    bad = {name: values for name, values in component_hashes.items() if len(values) != 1}
    if bad:
        raise RuntimeError(f"canonical component initialization differs: {bad}")
    exact_present = sorted(
        str(path)
        for path in (root / stage).glob("*exact*")
        if path.exists()
    )
    if exact_present:
        raise RuntimeError(f"exact models unexpectedly present: {exact_present}")
    report = {
        "schema": "tauray.stereo-oidn.seven-overfit-audit.v1",
        "status": "pass",
        "stage": stage,
        "mono_checkpoint": {
            "path": str(source / "training" / "mono" / "best.safetensors"),
            "sha256": sha256(
                source / "training" / "mono" / "best.safetensors"
            ),
            "epoch": int(mono_metadata.get("epoch", -1)),
        },
        "canonical_component_hashes": {
            name: next(iter(values)) for name, values in component_hashes.items()
        },
        "checkpoints": records,
        "exact_models_present": False,
    }
    destination = root / "validation" / f"{stage}_audit.json"
    destination.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(destination, flush=True)
    return destination


def evaluate(root: Path, repo: Path) -> None:
    config = json.loads((root / "config" / "pipeline.json").read_text())
    command = [
        sys.executable,
        "-m",
        "stereo_oidn",
        "evaluate",
        "--config",
        str(root / "config" / "pipeline.json"),
        "--output-root",
        str(root / "evaluation" / "stereo-internal"),
        "--device",
        "cuda",
        "--repo",
        str(repo),
    ]
    for item in config["evaluation"]["checkpoints"]:
        command.extend(
            ("--checkpoint", f"{item['model_id']}={item['path']}")
        )
    log_path = root / "run-logs" / "evaluate-stereo-internal.log"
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
        raise RuntimeError(f"evaluation failed; see {log_path}")
    summary = root / "evaluation" / "stereo-internal" / "summary.json"
    if not summary.is_file():
        raise RuntimeError("evaluation returned without summary.json")
    print(summary, flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command", choices=("prepare", "smoke", "train", "audit", "evaluate")
    )
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument(
        "--repo", type=Path, default=Path(__file__).resolve().parents[1]
    )
    parser.add_argument(
        "--stage", choices=("smoke", "training"), default="training"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    source = args.source.resolve()
    dataset = args.dataset.resolve()
    repo = args.repo.resolve()
    if args.command == "prepare":
        prepare(root, source, dataset, repo)
    elif args.command == "smoke":
        run_stage("smoke", root, source, dataset, repo)
    elif args.command == "train":
        run_stage("training", root, source, dataset, repo)
    elif args.command == "audit":
        audit(root=root, source=source, stage=args.stage)
    elif args.command == "evaluate":
        evaluate(root, repo)


if __name__ == "__main__":
    main()
