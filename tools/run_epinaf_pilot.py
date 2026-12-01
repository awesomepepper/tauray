"""Run or evaluate the matched Stereo-EpiNAFNet pilot variants."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research" / "stereo_oidn"))

from stereo_oidn.epinaf_pilot import PILOT_VARIANTS, PRIMARY_VARIANTS, evaluate_pilot_checkpoint, train_pilot_run
from stereo_oidn.epinaf_pilot_data import is_kitchen_scene, load_pilot_samples
from stereo_oidn.io import write_json


_SOURCE_ROOT = "research/migrations/selected_training_live_20261111/sources"
_H4_ON = "data2/syq/stereo-oidn-scf-h4-20261020/on"
_H4_OFF = "data2/syq/stereo-oidn-scf-h4-off-20261022/off"
_H8_ON = "data3/syq/stereo-oidn-scf-h8-20261028/on"
_H8_OFF = "data2/syq/stereo-oidn-missing-off-20261101/h8"
_EXTERNAL_REFERENCES = (
    ("Mono-FT", "on", 0.13358187912836136, 37.16688523370791, 0.9742438802495599, _H4_ON),
    ("Mono-FT", "off", 0.1360712611403807, 36.985110366967504, 0.9737094612792134, _H4_OFF),
    ("SCF H4→H4 WC", "on", 0.134252721885956, 37.4624481512658, 0.974510279484093, _H4_ON),
    ("SCF H4→H4 WC", "off", 0.133261162796219, 37.2349115259832, 0.973968857899308, _H4_OFF),
    ("SCF H8 WC", "on", 0.13556017590005, 37.3160670702955, 0.974273519590497, _H8_ON),
    ("SCF H8 WC", "off", 0.137550626665855, 36.9460091486689, 0.973568180575967, _H8_OFF),
)


def _recorded_references():
    return [
        {
            "variant": name, "reuse": f"reuse-{reuse}", "initialization": "OIDN 2.5.1 pretrained",
            "cohort": "kitchen", "pairs": 32, "epoch": 2000,
            "hdr_rmse": rmse, "recorded_srgb_psnr": psnr, "recorded_srgb_ssim": ssim,
            "source": f"{_SOURCE_ROOT}/{source}/results-summary.json",
        }
        for name, reuse, rmse, psnr, ssim, source in _EXTERNAL_REFERENCES
    ]


def build_comparison_table(evaluations, references=None):
    """Show matched pilot runs followed by archive metrics with their original protocol."""
    if references is None:
        references = _recorded_references()
    rows = [
        "# Stereo-EpiNAFNet pilot comparison",
        "",
        "## From-scratch controls on kitchen",
        "",
        "| Pilot | Pairs | HDR RMSE ↓ | HDR relative RMSE ↓ | sRGB PSNR ↑ | sRGB SSIM ↑ | Stereo sRGB RMSE ↓ | Stereo PU2 RMSE ↓ | Sobel L1 ↓ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    primary = (
        ("fast-stereo-nores", "primary", "fast-stereo-nores"),
        ("fast-mono-nores", "primary", "fast-mono-nores"),
        ("fast-stereo-nores", "causal_target_only", "fast-stereo-nores [causal target-only]"),
        ("fast-stereo-res005", "primary", "fast-stereo-res005"),
    )
    methods = (*primary, *((name, "primary", name) for name in evaluations if name not in PRIMARY_VARIANTS))
    columns = ("hdr_rmse", "hdr_rel_rmse", "srgb_psnr", "srgb_ssim", "stereo_residual_rmse_srgb",
               "stereo_residual_rmse_pu", "edge_l1_srgb")
    for method, run, label in methods:
        metrics = evaluations.get(method, {}).get("cohorts", {}).get("kitchen", {}).get(run)
        values = [str(metrics["pairs"]), *(f"{metrics[key]:.6g}" for key in columns)] if metrics else ["—"] * 8
        rows.append(f"| {label} | {' | '.join(values)} |")
    rows.extend((
        "",
        "## OIDN 2.5.1 pretrained references on kitchen",
        "",
        "These epoch-2000 OIDN-pretrained references use their archived evaluation protocol and cohort (not directly comparable to pilot 7x7 Gaussian SSIM or from-scratch training budget).",
        "",
        "| Reference | Capture reuse | Pairs | Recorded HDR RMSE ↓ | Recorded sRGB PSNR ↑ | Recorded sRGB SSIM ↑ |",
        "|---|---|---:|---:|---:|---:|",
    ))
    for record in references:
        rows.append(
            f"| {record['variant']} | {record['reuse']} | {record['pairs']} | {record['hdr_rmse']:.6f} | "
            f"{record['recorded_srgb_psnr']:.4f} | {record['recorded_srgb_ssim']:.6f} |"
        )
    return "\n".join(rows) + "\n"


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-manifest", type=Path, help="Tauray dataset manifest for the six training scenes")
    parser.add_argument("--kitchen-manifest", type=Path, help="Kitchen evaluation manifest (defaults to train manifest)")
    for cohort in ("oldnoise", "newnoise", "newpose"):
        parser.add_argument(f"--{cohort}-manifest", type=Path, help=f"Optional full-frame {cohort} cohort manifest")
    parser.add_argument("--capture-manifest", type=Path, help="External camera index for the training manifest")
    parser.add_argument("--eval-capture-manifest", type=Path, help="External camera index shared by explicit eval manifests")
    parser.add_argument("--output-dir", type=Path, required=True, help="Checkpoint and report directory")
    parser.add_argument("--variant", action="append", choices=PILOT_VARIANTS, help="Train this variant (repeatable, defaults to all three fast variants)")
    parser.add_argument("--checkpoint", action="append", type=Path, help="Evaluate an existing pilot checkpoint (repeatable)")
    parser.add_argument("--train-only", action="store_true", help="Save training checkpoints and skip evaluation")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--stop-after-epoch", type=int, help="Interrupt training at an epoch while preserving the planned schedule")
    parser.add_argument("--steps-per-epoch", type=int, help="Training minibatches per epoch (default one pass over selected pairs)")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--crop-size", type=int, default=384, help="Square training crop side in pixels")
    parser.add_argument("--gain-range", type=float, nargs=2, metavar=("MIN", "MAX"), default=(0.25, 4.0))
    parser.add_argument("--cross-eye-dropout", type=float, help="Override per-sample stereo dropout")
    parser.add_argument("--binocular-weight", type=float, help="Override the PU2 binocular loss weight")
    parser.add_argument("--hdr-rel-weight", type=float, default=0.02)
    parser.add_argument("--max-lr", type=float, default=3e-4)
    parser.add_argument("--max-pairs", type=int, default=96, help="Training pair budget, typically 96 or 192")
    parser.add_argument("--train-scene", action="append", help="Restrict training to these scenes (repeatable)")
    parser.add_argument("--train-reuse", choices=("on", "off"), help="Restrict training to one capture reuse setting")
    parser.add_argument("--eval-reuse", choices=("on", "off"), help="Restrict evaluation to one capture reuse setting")
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--workers", type=int, default=0, help="DataLoader workers for NPZ decoding")
    parser.add_argument("--device", help="Auto-select CUDA when omitted, or specify cpu, cuda, cuda:N")
    parser.add_argument("--resume", nargs="?", const=True, type=Path, default=False, help="Resume each latest.training.pth or one explicit checkpoint")
    parser.add_argument("--no-disparity-alignment", action="store_true")
    parser.add_argument("--no-activation-checkpointing", action="store_true")
    tlc = parser.add_mutually_exclusive_group()
    tlc.add_argument("--compare-no-tlc", action="store_true", help="Evaluate both TLC and global channel pooling")
    tlc.add_argument("--no-tlc", action="store_true", help="Use global channel pooling during evaluation")
    parser.add_argument("--tlc-patch-size", type=int, nargs="+", metavar="PIXELS", help="Override the inferred TLC patch size (one side or height and width)")
    return parser


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    if args.checkpoint and (args.variant or args.resume or args.train_only):
        parser.error("--checkpoint is for evaluation only")
    if not args.checkpoint and args.train_manifest is None:
        parser.error("training requires --train-manifest")
    if not args.train_only and args.kitchen_manifest is None and args.train_manifest is None:
        parser.error("evaluation requires --kitchen-manifest or a combined --train-manifest")
    variants = tuple(dict.fromkeys(args.variant or PRIMARY_VARIANTS))
    if isinstance(args.resume, Path) and len(variants) != 1:
        parser.error("an explicit --resume checkpoint requires one --variant")
    patch = args.tlc_patch_size
    if patch is not None and (len(patch) not in (1, 2) or min(patch) < 1):
        parser.error("--tlc-patch-size requires one or two positive integers")
    patch = tuple(patch * 2 if len(patch) == 1 else patch) if patch else None
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    def records(manifest, external_index, reuse):
        return [
            sample for sample in load_pilot_samples(manifest, cameras_map=external_index)
            if reuse is None or sample.reuse == reuse
        ]

    def resolve_eval_cameras(manifest: Path):
        if args.eval_capture_manifest is not None:
            return args.eval_capture_manifest
        resolved = manifest.resolve()
        sibling = resolved.with_name("capture_manifest.json")
        if sibling != resolved and sibling.is_file():
            return sibling
        return args.capture_manifest

    cohorts = {}
    if not args.train_only:
        kitchen = args.kitchen_manifest or args.train_manifest
        camera_index = resolve_eval_cameras(kitchen) if args.kitchen_manifest else args.capture_manifest
        cohorts["kitchen"] = [
            sample for sample in records(kitchen, camera_index, args.eval_reuse)
            if is_kitchen_scene(sample.scene) or is_kitchen_scene(sample.capture_scene or "")
        ]
        for cohort in ("oldnoise", "newnoise", "newpose"):
            manifest = getattr(args, f"{cohort}_manifest")
            if manifest is not None:
                cohorts[cohort] = records(manifest, resolve_eval_cameras(manifest), args.eval_reuse)
        for cohort, values in cohorts.items():
            if not values:
                parser.error(f"no matching evaluation pairs in {cohort}")

    training = {}
    checkpoints = list(args.checkpoint or ())
    if not args.checkpoint:
        samples = records(args.train_manifest, args.capture_manifest, args.train_reuse)
        for variant in variants:
            variant_dir = args.output_dir / variant
            resume = args.resume
            if resume is True and len(variants) > 1 and not (variant_dir / "latest.training.pth").is_file():
                resume = False
            training[variant] = train_pilot_run(
                samples, variant_dir, variant=variant, epochs=args.epochs,
                stop_after_epoch=args.stop_after_epoch, steps_per_epoch=args.steps_per_epoch,
                batch_size=args.batch_size, grad_accum=args.grad_accum, crop_size=args.crop_size,
                gain_range=args.gain_range, align_disparity=not args.no_disparity_alignment,
                cross_eye_dropout=args.cross_eye_dropout, binocular_weight=args.binocular_weight,
                hdr_rel_weight=args.hdr_rel_weight, max_lr=args.max_lr, max_pairs=args.max_pairs,
                seed=args.seed, resume=resume, device=args.device, num_workers=args.workers, train_scenes=args.train_scene,
                activation_checkpointing=not args.no_activation_checkpointing,
            )
            checkpoints.append(training[variant]["checkpoint"])
        write_json(args.output_dir / "training.json", training)
    if args.train_only:
        return 0

    evaluations = {}
    for checkpoint in checkpoints:
        result = evaluate_pilot_checkpoint(
            checkpoint, cohorts, device=args.device, tlc_patch_size=patch, use_tlc=not args.no_tlc,
            compare_no_tlc=args.compare_no_tlc,
        )
        if result["variant"] in evaluations:
            parser.error(f"received multiple checkpoints for {result['variant']}")
        evaluations[result["variant"]] = result
    references = _recorded_references()
    report = {
        "training": training, "evaluation": evaluations, "external_references": references,
        "capture_reuse_filter": {"training": args.train_reuse, "evaluation": args.eval_reuse},
    }
    write_json(args.output_dir / "report.json", report)
    table = build_comparison_table(evaluations, references)
    (args.output_dir / "comparison.md").write_text(table, encoding="utf-8")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    print(table, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
