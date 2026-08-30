"""Combine authenticated H4-to-H2 native benchmark runs into one table."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping


EAGER = "h4-h2-eager-fp32"
NATIVE_FP32 = "h4-h2-native-fp32"
NATIVE_FP16 = "h4-h2-native-fp16"
VARIANTS = (EAGER, NATIVE_FP32, NATIVE_FP16)
MODEL_SPECS = (
    ("C_t=64", "centered-trunk-h4-h2-splat", 64),
    ("C_t=16", "centered-trunk-h4-h2-compact-splat", 16),
)
IMPLEMENTATION_LABELS = {
    EAGER: "PyTorch eager FP32",
    NATIVE_FP32: "Native FP32",
    NATIVE_FP16: "Native FP16",
}
DEFAULT_CT64 = Path(
    r"G:\stereo-oidn-kitchen-720p-h4-h2-overfit"
    r"\timing\native-optimized-ct64-720p-interleaved.json"
)
DEFAULT_CT16 = Path(
    r"G:\stereo-oidn-kitchen-720p-h4-h2-overfit"
    r"\timing\native-optimized-ct16-720p-interleaved.json"
)
DEFAULT_OUTPUT = Path(
    r"G:\stereo-oidn-kitchen-720p-h4-h2-overfit"
    r"\timing\native-optimized-comparison.json"
)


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


def _load_report(path: Path) -> dict[str, Any]:
    report = json.loads(path.read_text(encoding="utf-8"))
    if report.get("schema") != "tauray.stereo-oidn.native-interleaved-benchmark.v1":
        raise RuntimeError(f"unexpected native benchmark schema: {path}")
    return report


def _validate_report(
    report: Mapping[str, Any], *, model_id: str, transfer_channels: int
) -> None:
    kernels = dict(report.get("custom_stereo_kernels", {}))
    if kernels.get("mode") != "required" or kernels.get("extension_available") is not True:
        raise RuntimeError(f"custom stereo kernels were not required and active for {model_id}")
    quality = dict(report.get("quality_gate", {}))
    if quality.get("all_pairs_passed") is not True:
        raise RuntimeError(f"native quality gate failed for {model_id}")
    settings = dict(report.get("settings", {}))
    expected_samples = int(settings.get("stereo_pairs", 0)) * int(
        settings.get("timed_rounds_per_pair", 0)
    )
    if expected_samples <= 0 or int(settings.get("samples_per_variant", 0)) != expected_samples:
        raise RuntimeError(f"invalid timing sample count for {model_id}")
    variants = dict(report.get("variants", {}))
    if set(variants) != set(VARIANTS):
        raise RuntimeError(f"unexpected native variants for {model_id}: {set(variants)}")
    for variant_id in VARIANTS:
        variant = dict(variants[variant_id])
        if variant.get("model_id") != model_id:
            raise RuntimeError(f"{variant_id} has the wrong model identity")
        config = dict(variant.get("model_config", {}))
        if int(config.get("transfer_channels", -1)) != transfer_channels:
            raise RuntimeError(f"{variant_id} has the wrong transfer width")
        timing = dict(variant.get("gpu_event", {}))
        if int(timing.get("samples", 0)) != expected_samples:
            raise RuntimeError(f"{variant_id} has an incomplete timing sample set")
        values = [float(timing[name]) for name in ("median_ms", "mean_ms", "p95_ms")]
        if not all(math.isfinite(value) and value > 0.0 for value in values):
            raise RuntimeError(f"{variant_id} has invalid timing statistics")
        if variant_id != EAGER and variant.get("custom_stereo_active") is not True:
            raise RuntimeError(f"{variant_id} did not use the custom stereo kernels")


def build_summary(
    ct64_path: Path,
    ct16_path: Path,
) -> dict[str, Any]:
    paths = (ct64_path, ct16_path)
    reports = tuple(_load_report(path) for path in paths)
    rows: list[dict[str, Any]] = []
    for path, report, (label, model_id, transfer_channels) in zip(
        paths, reports, MODEL_SPECS, strict=True
    ):
        _validate_report(
            report,
            model_id=model_id,
            transfer_channels=transfer_channels,
        )
        variants = dict(report["variants"])
        eager_median = float(variants[EAGER]["gpu_event"]["median_ms"])
        for variant_id in VARIANTS:
            timing = dict(variants[variant_id]["gpu_event"])
            median = float(timing["median_ms"])
            rows.append(
                {
                    "transfer": label,
                    "transfer_channels": transfer_channels,
                    "model_id": model_id,
                    "variant": variant_id,
                    "implementation": IMPLEMENTATION_LABELS[variant_id],
                    "median_ms": median,
                    "mean_ms": float(timing["mean_ms"]),
                    "p95_ms": float(timing["p95_ms"]),
                    "samples": int(timing["samples"]),
                    "speedup_vs_matching_eager": eager_median / median,
                    "median_reduction_vs_matching_eager_fraction": 1.0
                    - median / eager_median,
                    "source": str(path),
                }
            )
    settings64 = dict(reports[0]["settings"])
    settings16 = dict(reports[1]["settings"])
    for name in (
        "warmup_rounds_per_pair",
        "timed_rounds_per_pair",
        "stereo_pairs",
        "samples_per_variant",
        "rotation",
        "input_residency",
        "stream",
    ):
        if settings64.get(name) != settings16.get(name):
            raise RuntimeError(f"benchmark settings differ for {name}")
    return {
        "schema": "tauray.stereo-oidn.h4-h2-native-timing-comparison.v1",
        "definition": (
            "Each model is measured in its own three-way interleaved run. "
            "Speedups compare native execution with the matching eager FP32 "
            "variant from the same run."
        ),
        "inputs": [file_record(path) for path in paths],
        "settings": {
            name: settings64[name]
            for name in (
                "warmup_rounds_per_pair",
                "timed_rounds_per_pair",
                "stereo_pairs",
                "samples_per_variant",
                "rotation",
                "input_residency",
                "stream",
            )
        },
        "custom_stereo_kernels_required_and_active": True,
        "all_quality_gates_passed": True,
        "rows": rows,
    }


def write_report(summary: Mapping[str, Any], output: Path) -> Path:
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    rows = list(summary["rows"])
    csv_path = output.with_suffix(".csv")
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    settings = dict(summary["settings"])
    markdown = [
        "# Kitchen 720p H4→H2 optimized frame timing",
        "",
        (
            f"Three-way interleaved CUDA-event benchmark; "
            f"{settings['stereo_pairs']} stereo pairs × "
            f"{settings['timed_rounds_per_pair']} timed rounds = "
            f"{settings['samples_per_variant']} samples per row."
        ),
        "",
        "| Transfer | Implementation | Median | Mean | P95 | Speedup vs same-run eager | Median reduction | Samples |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        markdown.append(
            f"| {row['transfer']} | {row['implementation']} | "
            f"{float(row['median_ms']):.3f} ms | "
            f"{float(row['mean_ms']):.3f} ms | "
            f"{float(row['p95_ms']):.3f} ms | "
            f"{float(row['speedup_vs_matching_eager']):.3f}× | "
            f"{float(row['median_reduction_vs_matching_eager_fraction']) * 100.0:.1f}% | "
            f"{row['samples']} |"
        )
    markdown.extend(
        (
            "",
            "Custom splat/gather kernels were required and active, and all linear-HDR parity gates passed.",
            "Each transfer width was measured in a separate interleaved run; use the within-width speedups for optimization claims.",
            "Disk I/O, model loading, and host-to-device transfer are excluded; geometry preparation and PU decoding are included.",
            "",
        )
    )
    markdown_path = output.with_suffix(".md")
    markdown_path.write_text("\n".join(markdown), encoding="utf-8")
    print(csv_path, flush=True)
    print(markdown_path, flush=True)
    print(output, flush=True)
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ct64", type=Path, default=DEFAULT_CT64)
    parser.add_argument("--ct16", type=Path, default=DEFAULT_CT16)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    write_report(
        build_summary(args.ct64.resolve(), args.ct16.resolve()),
        args.output.resolve(),
    )


if __name__ == "__main__":
    main()
