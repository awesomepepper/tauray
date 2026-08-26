"""Orchestrate the seven-model cross-eye causal training experiment.

The existing Kitchen overfit checkpoints are immutable inputs.  This runner
creates authenticated paired initializers, performs the 14 one-step smoke
runs, and then trains 7 models x 2 causal modes x 3 seeds with safe resume.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping

import torch

from stereo_oidn import model_components
from stereo_oidn.io import (
    PipelineError,
    load_checkpoint,
    save_checkpoint,
)
from stereo_oidn.train import build_model, training_cross_eye_modes

from train_stereo_oidn_canonical_warmstart import (
    canonicalize_model_components,
)


SEVEN_MODELS = (
    "decision",
    "adapter-h4",
    "centered-h8-h16-splat",
    "decision-adapter-h4",
    "decision-centered-h8-h16-splat",
    "adapter-h4-centered-h8-h16-splat",
    "decision-adapter-h4-centered-h8-h16-splat",
)
MODES = ("full-stereo", "target-only-control")
SEEDS = (20260825, 20260826, 20260827)
DEFAULT_ROOT = Path(
    r"G:\stereo-oidn-kitchen-720p-seven-model-cross-eye-causal"
)
DEFAULT_SOURCE = Path(
    r"G:\stereo-oidn-kitchen-720p-official-finetune-overfit"
)
DEFAULT_LEGACY = Path(
    r"G:\stereo-oidn-kitchen-720p-seven-model-overfit"
)
DEFAULT_DATASET = Path(
    r"G:\stereo-oidn-kitchen-720p-overfit\dataset\dataset_manifest.json"
)
DEFAULT_REPO = Path(r"C:\code\tauray-stereo-oidn-three-paths")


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


def write_csv(path: Path, rows: list[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({str(key) for row in rows for key in row})
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def causal_modes(model_id: str, mode: str) -> dict[str, str]:
    if mode not in MODES:
        raise ValueError(mode)
    selected = "stereo" if mode == "full-stereo" else "target-only"
    configured = {
        component: selected
        for component in ("decision", "adapter", "centered")
        if component in model_components(model_id)
    }
    return training_cross_eye_modes(model_id, configured)


def initializer_path(root: Path, seed: int, model_id: str) -> Path:
    return root / "initializers" / f"seed-{seed}" / f"{model_id}.safetensors"


def config_path(
    root: Path, stage: str, seed: int, mode: str, model_id: str
) -> Path:
    return root / "config" / stage / f"seed-{seed}" / mode / f"{model_id}.json"


def run_root(root: Path, stage: str, seed: int, mode: str, model_id: str) -> Path:
    return root / stage / f"seed-{seed}" / mode / model_id


def _load_mono(source: Path) -> tuple[dict[str, torch.Tensor], Mapping[str, Any], Path]:
    path = source / "training" / "mono" / "best.safetensors"
    state, metadata = load_checkpoint(path)
    if metadata.get("model_id") != "mono":
        raise RuntimeError(f"not a Mono checkpoint: {path}")
    return state, metadata, path


def prepare_initializer(
    *, root: Path, source: Path, model_id: str, seed: int
) -> Path:
    destination = initializer_path(root, seed, model_id)
    mono_state, mono_metadata, mono_path = _load_mono(source)
    if destination.is_file():
        _, metadata = load_checkpoint(destination)
        expected = {
            "schema": "tauray.stereo-oidn.causal-paired-initializer.v1",
            "model_id": model_id,
            "training_seed": seed,
            "mono_checkpoint_sha256": sha256(mono_path),
        }
        if any(metadata.get(name) != value for name, value in expected.items()):
            raise RuntimeError(f"existing paired initializer differs: {destination}")
        return destination

    torch.manual_seed(seed)
    model, model_config = build_model(model_id)
    canonical = canonicalize_model_components(
        model,
        model_id,
        base_seed=seed,
        stereo_strength=0.05,
        build_model=build_model,
    )
    if not hasattr(model, "mono"):
        raise RuntimeError(f"{model_id} has no Mono backbone")
    model.mono.load_state_dict(mono_state, strict=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    save_checkpoint(
        destination,
        model.state_dict(),
        {
            "schema": "tauray.stereo-oidn.causal-paired-initializer.v1",
            "model_id": model_id,
            "model_config": model_config,
            "training_seed": seed,
            "mono_checkpoint": str(mono_path),
            "mono_checkpoint_sha256": sha256(mono_path),
            "mono_epoch": int(mono_metadata.get("epoch", -1)),
            "canonical_components": canonical,
            "stereo_strength": 0.05,
        },
    )
    return destination


def training_profile(
    *,
    root: Path,
    source: Path,
    dataset: Path,
    stage: str,
    seed: int,
    mode: str,
    model_id: str,
) -> dict[str, Any]:
    if stage not in {"smoke", "training"}:
        raise ValueError(stage)
    official = source / "official" / "oidn-2.5.1" / "rt_hdr_calb_cnrm.tza"
    return {
        "schema": "tauray.stereo-oidn.pipeline-profile.v1",
        "name": f"kitchen-720p-cross-eye-causal-{stage}-{seed}-{mode}-{model_id}",
        "training": {
            "model_id": model_id,
            "dataset_manifest": str(dataset),
            "output_root": str(run_root(root, stage, seed, mode, model_id)),
            "seed": seed,
            "epochs": 1 if stage == "smoke" else 50,
            "max_steps": 1 if stage == "smoke" else 0,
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
            "cross_eye_modes": causal_modes(model_id, mode),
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
    }


def prepare(
    *, root: Path, source: Path, legacy: Path, dataset: Path, repo: Path
) -> Path:
    required = [
        dataset,
        source / "training" / "mono" / "best.safetensors",
        source / "official" / "oidn-2.5.1" / "rt_hdr_calb_cnrm.tza",
        source / "visuals" / "predictions" / "inputs.npz",
        source / "visuals" / "predictions" / "official-pretrained.npz",
        legacy / "experiment_manifest.json",
        *[
            legacy / "training" / model_id / "best.safetensors"
            for model_id in SEVEN_MODELS
        ],
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise RuntimeError(f"required inputs are missing: {missing}")
    for name in (
        "config",
        "initializers",
        "run-logs",
        "smoke",
        "training",
        "validation",
        "evaluation",
        "visuals",
        "report",
    ):
        (root / name).mkdir(parents=True, exist_ok=True)

    initializer_records = []
    for seed in SEEDS:
        for model_id in SEVEN_MODELS:
            path = prepare_initializer(
                root=root, source=source, model_id=model_id, seed=seed
            )
            initializer_records.append(
                {"seed": seed, "model_id": model_id, **file_record(path)}
            )
            for stage in ("smoke", "training"):
                if stage == "smoke" and seed != SEEDS[0]:
                    continue
                for mode in MODES:
                    profile = training_profile(
                        root=root,
                        source=source,
                        dataset=dataset,
                        stage=stage,
                        seed=seed,
                        mode=mode,
                        model_id=model_id,
                    )
                    write_json(
                        config_path(root, stage, seed, mode, model_id), profile
                    )

    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    status = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    tracked_dirty = [line for line in status if not line.startswith("??")]
    manifest = {
        "schema": "tauray.stereo-oidn.cross-eye-causal-experiment.v1",
        "root": str(root),
        "models": list(SEVEN_MODELS),
        "excluded": ["*-exact"],
        "modes": list(MODES),
        "seeds": list(SEEDS),
        "training_updates": 300,
        "dataset": file_record(dataset),
        "source_experiment": file_record(legacy / "experiment_manifest.json"),
        "mono_checkpoint": file_record(
            source / "training" / "mono" / "best.safetensors"
        ),
        "initializers": initializer_records,
        "repository": {
            "path": str(repo),
            "revision": revision,
            "tracked_dirty_at_prepare": bool(tracked_dirty),
            "ignored_untracked": [
                line[3:] for line in status if line.startswith("??")
            ],
        },
    }
    destination = root / "experiment_manifest.json"
    write_json(destination, manifest)
    print(destination, flush=True)
    return destination


def checkpoint_complete(
    path: Path, *, expected_epoch: int, seed: int, mode: str, model_id: str
) -> bool:
    if not path.is_file():
        return False
    try:
        _, metadata = load_checkpoint(path)
        return (
            int(metadata.get("epoch", -1)) == expected_epoch
            and metadata.get("model_id") == model_id
            and int(metadata.get("training_seed", -1)) == seed
            and dict(metadata.get("cross_eye_modes", {}))
            == causal_modes(model_id, mode)
        )
    except (OSError, PipelineError, TypeError, ValueError):
        return False


def run_one(
    *,
    root: Path,
    source: Path,
    dataset: Path,
    repo: Path,
    stage: str,
    seed: int,
    mode: str,
    model_id: str,
) -> None:
    expected_epoch = 0 if stage == "smoke" else 49
    destination = run_root(root, stage, seed, mode, model_id)
    last = destination / "last.safetensors"
    if checkpoint_complete(
        last,
        expected_epoch=expected_epoch,
        seed=seed,
        mode=mode,
        model_id=model_id,
    ):
        print(f"SKIP {stage} seed={seed} {mode} {model_id}", flush=True)
        return
    resume = last if last.is_file() else None
    command = [
        sys.executable,
        str(repo / "tools" / "train_stereo_oidn_canonical_warmstart.py"),
        "--config",
        str(config_path(root, stage, seed, mode, model_id)),
        "--dataset-manifest",
        str(dataset),
        "--output-root",
        str(destination),
        "--model-id",
        model_id,
        "--mono-checkpoint",
        str(source / "training" / "mono" / "best.safetensors"),
        "--initial-weights",
        str(source / "official" / "oidn-2.5.1" / "rt_hdr_calb_cnrm.tza"),
        "--paired-initializer",
        str(initializer_path(root, seed, model_id)),
        "--stereo-strength",
        "0.05",
        "--device",
        "cuda",
        "--repo",
        str(repo),
    ]
    if resume is not None:
        command.extend(("--resume", str(resume)))
    log_path = (
        root
        / "run-logs"
        / f"{stage}-seed-{seed}-{mode}-{model_id}.log"
    )
    print(f"START {stage} seed={seed} {mode} {model_id}", flush=True)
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
    if not checkpoint_complete(
        last,
        expected_epoch=expected_epoch,
        seed=seed,
        mode=mode,
        model_id=model_id,
    ):
        raise RuntimeError(f"{stage} returned without a complete checkpoint: {last}")
    write_json(
        destination / "complete.json",
        {
            "schema": "tauray.stereo-oidn.causal-run-complete.v1",
            "stage": stage,
            "seed": seed,
            "mode": mode,
            "model_id": model_id,
            "last": file_record(last),
            "best": file_record(destination / "best.safetensors"),
            "initializer": file_record(initializer_path(root, seed, model_id)),
        },
    )
    print(f"DONE {stage} seed={seed} {mode} {model_id}", flush=True)


def run_stage(
    *, root: Path, source: Path, dataset: Path, repo: Path, stage: str
) -> None:
    seeds = (SEEDS[0],) if stage == "smoke" else SEEDS
    for seed in seeds:
        for model_id in SEVEN_MODELS:
            for mode in MODES:
                run_one(
                    root=root,
                    source=source,
                    dataset=dataset,
                    repo=repo,
                    stage=stage,
                    seed=seed,
                    mode=mode,
                    model_id=model_id,
                )
    audit(root=root, source=source, stage=stage)


def audit(*, root: Path, source: Path, stage: str) -> Path:
    expected_epoch = 0 if stage == "smoke" else 49
    seeds = (SEEDS[0],) if stage == "smoke" else SEEDS
    mono_state, _, mono_path = _load_mono(source)
    rows: list[dict[str, Any]] = []
    pair_hashes: dict[tuple[int, str], set[str]] = {}
    for seed in seeds:
        for model_id in SEVEN_MODELS:
            initializer = initializer_path(root, seed, model_id)
            initializer_hash = sha256(initializer)
            for mode in MODES:
                destination = run_root(root, stage, seed, mode, model_id)
                best = destination / "best.safetensors"
                last = destination / "last.safetensors"
                best_state, best_metadata = load_checkpoint(best)
                _, last_metadata = load_checkpoint(last)
                if int(last_metadata.get("epoch", -1)) != expected_epoch:
                    raise RuntimeError(f"incomplete {stage}: {last}")
                if int(last_metadata.get("training_seed", -1)) != seed:
                    raise RuntimeError(f"seed mismatch: {last}")
                if dict(last_metadata.get("cross_eye_modes", {})) != causal_modes(
                    model_id, mode
                ):
                    raise RuntimeError(f"causal mode mismatch: {last}")
                for name, tensor in mono_state.items():
                    if not torch.equal(best_state[f"mono.{name}"], tensor):
                        raise RuntimeError(f"frozen Mono changed: {best}/{name}")
                warm = dict(
                    dict(best_metadata.get("model_config", {})).get(
                        "warm_start", {}
                    )
                )
                paired = dict(warm.get("paired_initializer", {}))
                if paired.get("sha256") != initializer_hash:
                    raise RuntimeError(f"paired initializer mismatch: {best}")
                pair_hashes.setdefault((seed, model_id), set()).add(
                    str(paired.get("sha256"))
                )
                history = list(last_metadata.get("history", []))
                if not history or not all(
                    math.isfinite(float(value))
                    for entry in history
                    for section in ("train", "validation")
                    for value in dict(entry.get(section, {})).values()
                ):
                    raise RuntimeError(f"non-finite history: {last}")
                rows.append(
                    {
                        "stage": stage,
                        "seed": seed,
                        "mode": mode,
                        "model_id": model_id,
                        "epochs": len(history),
                        "updates": len(history) * (1 if stage == "smoke" else 6),
                        "best_epoch": int(best_metadata.get("epoch", -1)),
                        "best_checkpoint": str(best),
                        "best_sha256": sha256(best),
                        "last_checkpoint": str(last),
                        "last_sha256": sha256(last),
                        "initializer_sha256": initializer_hash,
                        "mono_sha256": sha256(mono_path),
                        "finite_history": True,
                        "frozen_mono_bitwise_equal": True,
                    }
                )
    if any(len(values) != 1 for values in pair_hashes.values()):
        raise RuntimeError("full/control pair initializer hashes differ")
    report = {
        "schema": "tauray.stereo-oidn.causal-training-audit.v1",
        "status": "pass",
        "stage": stage,
        "expected_runs": len(seeds) * len(SEVEN_MODELS) * len(MODES),
        "rows": rows,
    }
    destination = root / "validation" / f"{stage}-audit.json"
    write_json(destination, report)
    write_csv(root / "validation" / f"{stage}-audit.csv", rows)
    if stage == "training":
        write_json(root / "matched-training.json", report)
        write_csv(root / "matched-training.csv", rows)
    print(destination, flush=True)
    return destination


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command", choices=("prepare", "smoke", "train", "audit", "all")
    )
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--legacy", type=Path, default=DEFAULT_LEGACY)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    parser.add_argument("--stage", choices=("smoke", "training"), default="training")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    values = {
        "root": args.root.resolve(),
        "source": args.source.resolve(),
        "legacy": args.legacy.resolve(),
        "dataset": args.dataset.resolve(),
        "repo": args.repo.resolve(),
    }
    if args.command in {"prepare", "all"}:
        prepare(**values)
    if args.command in {"smoke", "all"}:
        run_stage(
            root=values["root"],
            source=values["source"],
            dataset=values["dataset"],
            repo=values["repo"],
            stage="smoke",
        )
    if args.command in {"train", "all"}:
        run_stage(
            root=values["root"],
            source=values["source"],
            dataset=values["dataset"],
            repo=values["repo"],
            stage="training",
        )
    if args.command == "audit":
        audit(root=values["root"], source=values["source"], stage=args.stage)


if __name__ == "__main__":
    main()
