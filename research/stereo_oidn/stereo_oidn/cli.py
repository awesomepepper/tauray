"""Command-line interface for the reproducible stereo OIDN pipeline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import MODEL_IDS, __version__
from .capture import run_capture
from .evaluate import evaluate_models
from .export import export_onnx
from .io import PipelineError
from .preprocess import preprocess_capture
from .train import train_model


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPO = Path(__file__).resolve().parents[3]


def resolve_config(value: str) -> Path:
    path = Path(value)
    if path.is_file():
        return path.resolve()
    candidate = PACKAGE_ROOT / "configs" / f"{value}.json"
    if candidate.is_file():
        return candidate.resolve()
    raise PipelineError(f"configuration not found: {value}")


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    capture = subparsers.add_parser("capture", help="render paired RAW/AOV captures")
    capture.add_argument("--config", default="smoke")
    capture.add_argument("--repo", default=str(DEFAULT_REPO))
    capture.add_argument("--output-root")
    capture.add_argument("--exe")
    capture.add_argument("--metrics-exe")
    capture.add_argument("--scene-root")
    capture.add_argument("--dry-run", action="store_true")

    preprocess = subparsers.add_parser(
        "preprocess", help="seal captures or single-view images into an NPZ dataset"
    )
    preprocess_source = preprocess.add_mutually_exclusive_group(required=True)
    preprocess_source.add_argument("--capture-manifest")
    preprocess_source.add_argument("--single-view-manifest", help="four aligned EXR/NPY images per sample")
    preprocess.add_argument("--patch-size", type=int, help="optional single-view square patch size")
    preprocess.add_argument("--output-root", required=True)
    preprocess.add_argument("--repo", default=str(DEFAULT_REPO))
    preprocess.add_argument("--split-seed", type=int, default=20260824)
    preprocess.add_argument("--train-ratio", type=float, default=0.70)
    preprocess.add_argument("--validation-ratio", type=float, default=0.15)
    preprocess.add_argument("--test-ratio", type=float, default=0.15)
    preprocess.add_argument("--skip-hash-verification", action="store_true")

    train = subparsers.add_parser("train", help="train one registered model ID")
    train.add_argument("--config", default="smoke")
    train.add_argument("--dataset-manifest")
    train.add_argument("--output-root")
    train.add_argument("--model-id", choices=MODEL_IDS)
    train.add_argument("--device")
    train.add_argument("--resume")
    train.add_argument(
        "--initial-weights",
        help=(
            "local official OIDN 2.5.1 cleanAux TZA archive; required for a "
            "fresh run unless configured, and forbidden with --resume"
        ),
    )
    train.add_argument("--repo", default=str(DEFAULT_REPO))

    evaluate = subparsers.add_parser(
        "evaluate", help="write four-grid metrics and paired bootstrap reports"
    )
    evaluate.add_argument("--config", default="smoke")
    evaluate.add_argument("--dataset-manifest")
    evaluate.add_argument("--output-root")
    evaluate.add_argument(
        "--checkpoint",
        action="append",
        metavar="[MODEL_ID=]PATH",
        help=(
            "checkpoint override; repeat MODEL_ID=PATH to compare multiple "
            "models in one report"
        ),
    )
    evaluate.add_argument("--model-id", choices=MODEL_IDS)
    evaluate.add_argument("--device")
    evaluate.add_argument("--repo", default=str(DEFAULT_REPO))

    export = subparsers.add_parser(
        "export", help="export safe weights to ONNX and verify ORT parity"
    )
    export.add_argument("--config", default="smoke")
    export.add_argument("--checkpoint")
    export.add_argument("--output")
    export.add_argument("--model-id", choices=MODEL_IDS)
    export.add_argument("--skip-parity", action="store_true")
    export.add_argument("--repo", default=str(DEFAULT_REPO))
    return parser


def dispatch(args: argparse.Namespace) -> Path:
    if args.command == "capture":
        config = resolve_config(args.config)
        output_root = args.output_root or str(
            Path(args.repo).resolve() / "result" / "stereo-oidn" / "capture"
        )
        return run_capture(
            config,
            repo=args.repo,
            output_root=output_root,
            executable=args.exe,
            metrics_executable=args.metrics_exe,
            scene_root=args.scene_root,
            dry_run=args.dry_run,
        )
    if args.command == "preprocess":
        if args.single_view_manifest:
            from .single_view import preprocess_single_view

            return preprocess_single_view(
                args.single_view_manifest,
                args.output_root,
                split_seed=args.split_seed,
                split_ratios={"train": args.train_ratio, "validation": args.validation_ratio, "test": args.test_ratio},
                patch_size=args.patch_size,
                repo=args.repo,
            )
        if args.patch_size is not None:
            raise PipelineError("--patch-size requires --single-view-manifest")
        return preprocess_capture(
            args.capture_manifest,
            args.output_root,
            split_seed=args.split_seed,
            split_ratios={
                "train": args.train_ratio,
                "validation": args.validation_ratio,
                "test": args.test_ratio,
            },
            verify_hashes=not args.skip_hash_verification,
            repo=args.repo,
        )
    if args.command == "train":
        return train_model(
            resolve_config(args.config),
            dataset_manifest=args.dataset_manifest,
            output_root=args.output_root,
            model_id=args.model_id,
            device=args.device,
            resume=args.resume,
            initial_weights=args.initial_weights,
            repo=args.repo,
        )
    if args.command == "evaluate":
        return evaluate_models(
            resolve_config(args.config),
            dataset_manifest=args.dataset_manifest,
            output_root=args.output_root,
            checkpoint=args.checkpoint,
            model_id=args.model_id,
            device=args.device,
            repo=args.repo,
        )
    if args.command == "export":
        return export_onnx(
            resolve_config(args.config),
            checkpoint=args.checkpoint,
            output_path=args.output,
            model_id=args.model_id,
            skip_parity=args.skip_parity,
            repo=args.repo,
        )
    raise AssertionError(f"unhandled command: {args.command}")


def main(argv: list[str] | None = None) -> int:
    try:
        result = dispatch(make_parser().parse_args(argv))
        print(result)
        return 0
    except (PipelineError, OSError, ValueError, KeyError) as error:
        print(f"stereo-oidn failed: {error}", file=sys.stderr)
        return 1


__all__ = ["dispatch", "main", "make_parser", "resolve_config"]
