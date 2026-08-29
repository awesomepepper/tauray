"""Interleaved CUDA benchmark for Mono and centered-trunk variants.

Every selected model executes once per timed round.  The first model rotates every
round so fixed model order, GPU boost state, and allocator warm state do not
systematically favor one architecture.  Inputs and geometry are already on the
GPU before any CUDA event is recorded.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

from stereo_oidn.dataset import DatasetFields, StereoDataset, stereo_collate_torch
from stereo_oidn.evaluate import MODEL_GEOMETRY_FIELDS, _evaluation_model_tensors
from stereo_oidn.io import load_checkpoint
from stereo_oidn.train import (
    build_model,
    forward_model,
    validate_checkpoint_model_config,
)


MONO_ID = "mono"
C1_ID = "centered-trunk-h4-splat"
FAST_ID = "centered-trunk-h4-fast-splat"
H4_H2_ID = "centered-trunk-h4-h2-splat"
COMPACT_ID = "centered-trunk-h4-h2-compact-splat"
MODEL_ORDER = (MONO_ID, C1_ID, FAST_ID)

DEFAULT_DATASET = Path(
    r"G:\stereo-oidn-kitchen-720p-overfit\dataset\dataset_manifest.json"
)
DEFAULT_MONO = Path(
    r"G:\stereo-oidn-kitchen-720p-official-finetune-overfit"
    r"\training\mono\best.safetensors"
)
DEFAULT_C1 = Path(
    r"G:\stereo-oidn-kitchen-720p-c1-h4-overfit"
    r"\training\centered-trunk-h4-splat\best.safetensors"
)
DEFAULT_FAST = Path(
    r"G:\stereo-oidn-kitchen-720p-c1-fast-b64-h4-overfit"
    r"\training\centered-trunk-h4-fast-splat\best.safetensors"
)
DEFAULT_OUTPUT = Path(
    r"G:\stereo-oidn-kitchen-720p-h4-h2-overfit"
    r"\timing\centered-variants-interleaved.json"
)
DEFAULT_H4_H2 = Path(
    r"G:\stereo-oidn-kitchen-720p-h4-h2-overfit"
    r"\training\centered-trunk-h4-h2-splat\best.safetensors"
)
DEFAULT_COMPACT = Path(
    r"G:\stereo-oidn-kitchen-720p-h4-h2-compact-overfit"
    r"\training\centered-trunk-h4-h2-compact-splat\best.safetensors"
)
MODEL_LABELS = {
    MONO_ID: "Mono fine-tuned",
    C1_ID: "C1 · Center trunk H/4",
    FAST_ID: "C1 Fast-B64 · Center trunk H/4",
    H4_H2_ID: "H4→H2 · Full center (C_t=64)",
    COMPACT_ID: "H4→H2-C · Compact center",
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


def stats(values: Iterable[float]) -> dict[str, float | int]:
    array = np.asarray(list(values), dtype=np.float64)
    if array.size == 0 or not np.isfinite(array).all():
        raise RuntimeError("timing samples must be non-empty and finite")
    return {
        "median_ms": float(np.median(array)),
        "mean_ms": float(np.mean(array)),
        "p95_ms": float(np.percentile(array, 95)),
        "min_ms": float(np.min(array)),
        "max_ms": float(np.max(array)),
        "stddev_ms": float(np.std(array)),
        "samples": int(array.size),
    }


def rotated_order(order: Sequence[str], offset: int) -> tuple[str, ...]:
    if not order:
        raise ValueError("execution order cannot be empty")
    start = int(offset) % len(order)
    return tuple(order[start:]) + tuple(order[:start])


def relative_stats(
    baseline: Mapping[str, float | int],
    candidate: Mapping[str, float | int],
) -> dict[str, dict[str, float]]:
    result: dict[str, dict[str, float]] = {}
    for label, key in (
        ("median", "median_ms"),
        ("mean", "mean_ms"),
        ("p95", "p95_ms"),
    ):
        baseline_ms = float(baseline[key])
        candidate_ms = float(candidate[key])
        result[label] = {
            "speedup": baseline_ms / candidate_ms,
            "latency_change_fraction": candidate_ms / baseline_ms - 1.0,
        }
    return result


def _loader(
    dataset_manifest: Path, model_order: Sequence[str] = MODEL_ORDER
) -> DataLoader:
    geometry_fields = frozenset().union(
        *(MODEL_GEOMETRY_FIELDS[model_id] for model_id in model_order)
    )
    fields = DatasetFields(
        static=frozenset({"target"}),
        geometry=geometry_fields,
        sample=frozenset({"color", "albedo", "normal"}),
    )
    dataset = StereoDataset(
        dataset_manifest,
        split="train",
        verify_hashes=True,
        fields=fields,
    )
    return DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        collate_fn=stereo_collate_torch,
    )


def _same_contract(
    reference: Mapping[str, Any] | None,
    candidate: Mapping[str, Any] | None,
) -> bool:
    return json.dumps(reference or {}, sort_keys=True) == json.dumps(
        candidate or {}, sort_keys=True
    )


def _load_models(
    checkpoints: Mapping[str, Path],
    device: torch.device,
    model_order: Sequence[str] = MODEL_ORDER,
) -> tuple[dict[str, Any], dict[str, Mapping[str, Any]], dict[str, Any]]:
    models: dict[str, Any] = {}
    metadata: dict[str, Mapping[str, Any]] = {}
    configurations: dict[str, Any] = {}
    reference_contract: Mapping[str, Any] | None = None
    for index, model_id in enumerate(model_order):
        checkpoint = checkpoints[model_id]
        state, model_metadata = load_checkpoint(checkpoint)
        tagged_model = model_metadata.get("model_id")
        if tagged_model is not None and tagged_model != model_id:
            raise RuntimeError(
                f"checkpoint {checkpoint} is tagged {tagged_model!r}, "
                f"expected {model_id!r}"
            )
        contract = model_metadata.get("input_contract")
        if index == 0:
            reference_contract = contract
        elif not _same_contract(reference_contract, contract):
            raise RuntimeError(
                f"{model_id} input contract differs from the mono checkpoint"
            )
        model, model_config = build_model(model_id)
        validate_checkpoint_model_config(
            model_id,
            model_metadata,
            model_config,
            operation="benchmark",
        )
        model.load_state_dict(state, strict=True)
        models[model_id] = model.to(device).eval()
        metadata[model_id] = model_metadata
        configurations[model_id] = model_config
    return models, metadata, configurations


def _run_model(
    model: Any,
    model_id: str,
    value: Any,
    geometry: Any,
    input_contract: Mapping[str, Any] | None,
) -> Any:
    return forward_model(
        model,
        model_id,
        value,
        None if model_id == MONO_ID else geometry,
        return_debug=False,
        input_contract=input_contract,
    )


def benchmark(
    *,
    dataset: Path,
    mono_checkpoint: Path,
    c1_checkpoint: Path,
    fast_checkpoint: Path | None,
    h4_h2_checkpoint: Path | None,
    compact_checkpoint: Path | None,
    output: Path,
    warmup: int,
    repeats: int,
    pairs: int,
) -> Path:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the interleaved H/4 benchmark")
    if warmup < 1:
        raise ValueError("warmup must be at least one")
    if repeats < 5:
        raise ValueError("repeats must be at least five")
    if pairs < 1:
        raise ValueError("pairs must be at least one")

    checkpoints: dict[str, Path] = {
        MONO_ID: mono_checkpoint,
        C1_ID: c1_checkpoint,
    }
    if fast_checkpoint is not None:
        checkpoints[FAST_ID] = fast_checkpoint
    if h4_h2_checkpoint is not None:
        checkpoints[H4_H2_ID] = h4_h2_checkpoint
    if compact_checkpoint is not None:
        checkpoints[COMPACT_ID] = compact_checkpoint
    model_order = tuple(checkpoints)
    if len(model_order) < 3:
        raise ValueError("benchmark requires Mono, C1, and at least one variant")
    missing = [
        str(path)
        for path in (dataset, *checkpoints.values())
        if not path.is_file()
    ]
    if missing:
        raise FileNotFoundError("missing benchmark inputs:\n" + "\n".join(missing))

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.backends.cudnn.benchmark = False
    models, metadata, configurations = _load_models(
        checkpoints, device, model_order
    )
    loader = _loader(dataset, model_order)
    if pairs > len(loader.dataset):
        raise ValueError(
            f"pairs={pairs} exceeds the train split size {len(loader.dataset)}"
        )

    samples: dict[str, list[float]] = {model_id: [] for model_id in model_order}
    per_pair: list[dict[str, Any]] = []
    timed_first_counts = {model_id: 0 for model_id in model_order}
    warmup_round = 0
    timed_round = 0
    used_pairs = 0

    with torch.inference_mode():
        for pair_index, batch in enumerate(loader):
            if pair_index >= pairs:
                break
            value, geometry, _ = _evaluation_model_tensors(
                batch,
                C1_ID,
                device,
                metadata[C1_ID].get("input_contract"),
            )

            for _ in range(warmup):
                for model_id in rotated_order(model_order, warmup_round):
                    _run_model(
                        models[model_id],
                        model_id,
                        value,
                        geometry,
                        metadata[model_id].get("input_contract"),
                    )
                warmup_round += 1
            torch.cuda.synchronize(device)

            pair_times: dict[str, list[float]] = {
                model_id: [] for model_id in model_order
            }
            last_outputs: dict[str, Any] = {}
            for _ in range(repeats):
                order = rotated_order(model_order, timed_round)
                timed_first_counts[order[0]] += 1
                events: dict[str, tuple[torch.cuda.Event, torch.cuda.Event]] = {}
                for model_id in order:
                    start = torch.cuda.Event(enable_timing=True)
                    end = torch.cuda.Event(enable_timing=True)
                    start.record()
                    last_outputs[model_id] = _run_model(
                        models[model_id],
                        model_id,
                        value,
                        geometry,
                        metadata[model_id].get("input_contract"),
                    )
                    end.record()
                    events[model_id] = (start, end)
                events[order[-1]][1].synchronize()
                for model_id in model_order:
                    start, end = events[model_id]
                    elapsed = float(start.elapsed_time(end))
                    pair_times[model_id].append(elapsed)
                    samples[model_id].append(elapsed)
                timed_round += 1

            for model_id, value_out in last_outputs.items():
                if not bool(torch.isfinite(value_out).all()):
                    raise RuntimeError(f"{model_id} produced an invalid output")

            per_pair.append(
                {
                    "sample_id": str(batch["sample_id"][0]),
                    "scene": str(batch["scene"][0]),
                    "reuse": str(batch["reuse"][0]),
                    "gpu_event": {
                        model_id: stats(pair_times[model_id])
                        for model_id in model_order
                    },
                }
            )
            used_pairs += 1
            del value, geometry, last_outputs

    if used_pairs != pairs:
        raise RuntimeError(f"requested {pairs} pairs but benchmarked {used_pairs}")

    model_results: dict[str, Any] = {}
    for model_id in model_order:
        model = models[model_id]
        model_results[model_id] = {
            "checkpoint": file_record(checkpoints[model_id]),
            "model_config": configurations[model_id],
            "gpu_event": stats(samples[model_id]),
            "parameters": {
                "total": int(sum(value.numel() for value in model.parameters())),
                "mono_backbone": int(
                    sum(
                        value.numel()
                        for name, value in model.named_parameters()
                        if model_id == MONO_ID or name.startswith("mono.")
                    )
                ),
                "stereo_only": int(
                    sum(
                        value.numel()
                        for name, value in model.named_parameters()
                        if model_id != MONO_ID and not name.startswith("mono.")
                    )
                ),
            },
        }

    mono_median = float(model_results[MONO_ID]["gpu_event"]["median_ms"])
    c1_median = float(model_results[C1_ID]["gpu_event"]["median_ms"])
    comparisons: dict[str, Any] = {}
    for model_id in model_order:
        if model_id == MONO_ID:
            continue
        candidate_median = float(
            model_results[model_id]["gpu_event"]["median_ms"]
        )
        comparison = {
            "speedup_vs_mono": mono_median / candidate_median,
            "latency_change_vs_mono_fraction": (
                candidate_median / mono_median - 1.0
            ),
            "vs_mono_by_statistic": relative_stats(
                model_results[MONO_ID]["gpu_event"],
                model_results[model_id]["gpu_event"],
            ),
        }
        if model_id != C1_ID:
            comparison.update(
                {
                    "speedup_vs_c1": c1_median / candidate_median,
                    "latency_reduction_vs_c1_fraction": (
                        1.0 - candidate_median / c1_median
                    ),
                    "vs_c1_by_statistic": relative_stats(
                        model_results[C1_ID]["gpu_event"],
                        model_results[model_id]["gpu_event"],
                    ),
                }
            )
        comparisons[model_id] = comparison

    report = {
        "schema": (
            "tauray.stereo-oidn.centered-variants-interleaved-benchmark.v1"
            if H4_H2_ID in model_order or COMPACT_ID in model_order
            else "tauray.stereo-oidn.h4-fast-interleaved-benchmark.v1"
        ),
        "definition": (
            "PyTorch inference_mode with one 720p stereo pair per call. Each "
            "timed round executes every selected model once on the same CUDA "
            "stream; the first model rotates every round. CUDA-event time "
            "covers the complete public forward, while disk I/O, host-to-device "
            "transfer, model loading, and output validation are excluded."
        ),
        "dataset": file_record(dataset),
        "device": {
            "name": torch.cuda.get_device_name(device),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
        },
        "settings": {
            "warmup_rounds_per_pair": warmup,
            "timed_rounds_per_pair": repeats,
            "stereo_pairs": pairs,
            "samples_per_model": pairs * repeats,
            "base_order": list(model_order),
            "rotation": "cyclic_across_all_pairs_and_rounds",
            "timed_first_counts": timed_first_counts,
            "cudnn_benchmark": False,
        },
        "models": model_results,
        "comparisons": comparisons,
        "per_pair": per_pair,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    csv_path = output.with_suffix(".csv")
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=(
                "model_id",
                "parameters_total",
                "parameters_stereo_only",
                "gpu_median_ms",
                "gpu_mean_ms",
                "gpu_p95_ms",
                "samples",
            ),
        )
        writer.writeheader()
        for model_id in model_order:
            timing = model_results[model_id]["gpu_event"]
            parameters = model_results[model_id]["parameters"]
            writer.writerow(
                {
                    "model_id": model_id,
                    "parameters_total": parameters["total"],
                    "parameters_stereo_only": parameters["stereo_only"],
                    "gpu_median_ms": timing["median_ms"],
                    "gpu_mean_ms": timing["mean_ms"],
                    "gpu_p95_ms": timing["p95_ms"],
                    "samples": timing["samples"],
                }
            )
    markdown_path = output.with_suffix(".md")
    markdown_lines = [
        "# Kitchen 720p centered OIDN frame timing",
        "",
        (
            f"Interleaved CUDA-event benchmark on {report['device']['name']}; "
            f"{pairs} stereo pairs, {repeats} timed rounds per pair, "
            "one 1280 × 720 stereo pair per public forward call."
        ),
        "",
        "| Model | Total parameters | Stereo-only parameters | Median frame | Mean frame | P95 frame | Δ median vs C1 | Samples |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for model_id in model_order:
        timing = model_results[model_id]["gpu_event"]
        parameters = model_results[model_id]["parameters"]
        delta = (
            "—"
            if model_id == C1_ID
            else f"{(float(timing['median_ms']) / c1_median - 1.0) * 100.0:+.1f}%"
        )
        markdown_lines.append(
            f"| {MODEL_LABELS[model_id]} | {parameters['total']:,} | "
            f"{parameters['stereo_only']:,} | {float(timing['median_ms']):.3f} ms | "
            f"{float(timing['mean_ms']):.3f} ms | {float(timing['p95_ms']):.3f} ms | "
            f"{delta} | {timing['samples']} |"
        )
    markdown_lines.extend(
        (
            "",
            "Timing excludes disk I/O, model loading, host-to-device transfer, and output validation. The execution order rotates cyclically across rounds.",
            "",
        )
    )
    markdown_path.write_text("\n".join(markdown_lines), encoding="utf-8")
    for model_id in model_order:
        summary = model_results[model_id]["gpu_event"]
        print(
            f"{model_id}: median={summary['median_ms']:.3f} ms, "
            f"mean={summary['mean_ms']:.3f} ms, p95={summary['p95_ms']:.3f} ms",
            flush=True,
        )
    for model_id in model_order:
        if model_id in {MONO_ID, C1_ID}:
            continue
        print(
            f"{model_id}: {comparisons[model_id]['speedup_vs_c1']:.3f}x vs C1, "
            f"{comparisons[model_id]['speedup_vs_mono']:.3f}x vs Mono",
            flush=True,
        )
    print(csv_path, flush=True)
    print(markdown_path, flush=True)
    print(output, flush=True)
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--mono-checkpoint", type=Path, default=DEFAULT_MONO)
    parser.add_argument("--c1-checkpoint", type=Path, default=DEFAULT_C1)
    parser.add_argument("--fast-checkpoint", type=Path, default=DEFAULT_FAST)
    parser.add_argument("--h4-h2-checkpoint", type=Path, default=DEFAULT_H4_H2)
    parser.add_argument(
        "--compact-checkpoint", type=Path, default=DEFAULT_COMPACT
    )
    parser.add_argument("--skip-fast", action="store_true")
    parser.add_argument("--skip-h4-h2", action="store_true")
    parser.add_argument("--skip-compact", action="store_true")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--pairs", type=int, default=6)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    benchmark(
        dataset=args.dataset.resolve(),
        mono_checkpoint=args.mono_checkpoint.resolve(),
        c1_checkpoint=args.c1_checkpoint.resolve(),
        fast_checkpoint=(
            None if args.skip_fast else args.fast_checkpoint.resolve()
        ),
        h4_h2_checkpoint=(
            None if args.skip_h4_h2 else args.h4_h2_checkpoint.resolve()
        ),
        compact_checkpoint=(
            None if args.skip_compact else args.compact_checkpoint.resolve()
        ),
        output=args.output.resolve(),
        warmup=args.warmup,
        repeats=args.repeats,
        pairs=args.pairs,
    )


if __name__ == "__main__":
    main()
