"""Benchmark legacy C, centered-trunk H/4, and H/2 on Kitchen 720p."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
import time
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import torch
from torch.utils.data import DataLoader

from stereo_oidn.dataset import DatasetFields, StereoDataset, stereo_collate_torch
from stereo_oidn.evaluate import MODEL_GEOMETRY_FIELDS, _evaluation_model_tensors
from stereo_oidn.io import load_checkpoint
from stereo_oidn.train import build_model, forward_model


DEFAULT_DATASET = Path(
    r"G:\stereo-oidn-kitchen-720p-overfit\dataset\dataset_manifest.json"
)
DEFAULT_C1 = Path(
    r"G:\stereo-oidn-kitchen-720p-c1-h4-overfit\training\centered-trunk-h4-splat\best.safetensors"
)
DEFAULT_C = Path(
    r"G:\stereo-oidn-kitchen-720p-seven-model-overfit\training\centered-h8-h16-splat\best.safetensors"
)
DEFAULT_H2 = Path(
    r"G:\stereo-oidn-kitchen-720p-h2-overfit\training\centered-trunk-h2-splat\best.safetensors"
)
DEFAULT_OUTPUT = Path(
    r"G:\stereo-oidn-kitchen-720p-h2-overfit\timing\centered-trunks-vs-c.json"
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


def _stats(values: Iterable[float]) -> dict[str, float]:
    array = np.asarray(list(values), dtype=np.float64)
    if array.size == 0 or not np.isfinite(array).all():
        raise RuntimeError("timing samples must be non-empty and finite")
    return {
        "median_ms": float(np.median(array)),
        "mean_ms": float(np.mean(array)),
        "p05_ms": float(np.percentile(array, 5)),
        "p95_ms": float(np.percentile(array, 95)),
        "min_ms": float(np.min(array)),
        "max_ms": float(np.max(array)),
        "stddev_ms": float(np.std(array)),
        "samples": int(array.size),
    }


def _loader(dataset_manifest: Path, model_id: str) -> DataLoader:
    fields = DatasetFields(
        static=frozenset({"target"}),
        geometry=frozenset(MODEL_GEOMETRY_FIELDS[model_id]),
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


def _benchmark_model(
    *,
    model_id: str,
    checkpoint: Path,
    dataset_manifest: Path,
    device: torch.device,
    warmup: int,
    repeats: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    state, metadata = load_checkpoint(checkpoint)
    model, model_config = build_model(model_id)
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    loader = _loader(dataset_manifest, model_id)
    rows: list[dict[str, Any]] = []
    gpu_by_reuse: dict[str, list[float]] = {"off": [], "on": []}
    wall_by_reuse: dict[str, list[float]] = {"off": [], "on": []}
    peak_values: list[float] = []

    with torch.inference_mode():
        for batch in loader:
            value, geometry, _ = _evaluation_model_tensors(
                batch,
                model_id,
                device,
                metadata.get("input_contract"),
            )
            for _ in range(warmup):
                forward_model(
                    model,
                    model_id,
                    value,
                    geometry,
                    return_debug=False,
                    input_contract=metadata.get("input_contract"),
                )
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            gpu_times: list[float] = []
            wall_times: list[float] = []
            output = None
            for _ in range(repeats):
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                wall_started = time.perf_counter()
                start.record()
                output = forward_model(
                    model,
                    model_id,
                    value,
                    geometry,
                    return_debug=False,
                    input_contract=metadata.get("input_contract"),
                )
                end.record()
                torch.cuda.synchronize(device)
                wall_times.append((time.perf_counter() - wall_started) * 1000.0)
                gpu_times.append(float(start.elapsed_time(end)))
            if output is None or not torch.isfinite(output).all():
                raise RuntimeError(f"{model_id} produced an invalid output")
            reuse = str(batch["reuse"][0])
            gpu_by_reuse[reuse].extend(gpu_times)
            wall_by_reuse[reuse].extend(wall_times)
            peak_mb = float(torch.cuda.max_memory_allocated(device)) / (1024.0**2)
            peak_values.append(peak_mb)
            rows.append(
                {
                    "model_id": model_id,
                    "sample_id": str(batch["sample_id"][0]),
                    "scene": str(batch["scene"][0]),
                    "reuse": reuse,
                    "warmup_iterations": warmup,
                    "timed_iterations": repeats,
                    "gpu_median_ms": statistics.median(gpu_times),
                    "gpu_p95_ms": float(np.percentile(gpu_times, 95)),
                    "wall_median_ms": statistics.median(wall_times),
                    "wall_p95_ms": float(np.percentile(wall_times, 95)),
                    "peak_vram_mb": peak_mb,
                }
            )
            del value, geometry, output

    gpu_all = gpu_by_reuse["off"] + gpu_by_reuse["on"]
    wall_all = wall_by_reuse["off"] + wall_by_reuse["on"]
    result = {
        "model_id": model_id,
        "checkpoint": file_record(checkpoint),
        "model_config": model_config,
        "gpu_event": {
            "off": _stats(gpu_by_reuse["off"]),
            "on": _stats(gpu_by_reuse["on"]),
            "all": _stats(gpu_all),
        },
        "synchronized_wall": {
            "off": _stats(wall_by_reuse["off"]),
            "on": _stats(wall_by_reuse["on"]),
            "all": _stats(wall_all),
        },
        "peak_vram_mb": max(peak_values),
        "output_contract": "one stereo pair [1,2,3,720,1280]",
    }
    del loader, model
    torch.cuda.empty_cache()
    return result, rows


def benchmark(
    *,
    dataset: Path,
    c1_checkpoint: Path,
    c_checkpoint: Path,
    h2_checkpoint: Path,
    output: Path,
    warmup: int,
    repeats: int,
) -> Path:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the C1 frame benchmark")
    if warmup < 1 or repeats < 5:
        raise ValueError("benchmark requires warmup >= 1 and repeats >= 5")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.backends.cudnn.benchmark = False
    specifications = (
        ("centered-h8-h16-splat", c_checkpoint),
        ("centered-trunk-h4-splat", c1_checkpoint),
        ("centered-trunk-h2-splat", h2_checkpoint),
    )
    results: dict[str, dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []
    for model_id, checkpoint in specifications:
        result, model_rows = _benchmark_model(
            model_id=model_id,
            checkpoint=checkpoint,
            dataset_manifest=dataset,
            device=device,
            warmup=warmup,
            repeats=repeats,
        )
        results[model_id] = result
        rows.extend(model_rows)
        print(
            f"{model_id}: {result['gpu_event']['all']['median_ms']:.3f} ms",
            flush=True,
        )
    c_median = float(
        results["centered-h8-h16-splat"]["gpu_event"]["all"]["median_ms"]
    )
    c1_median = float(
        results["centered-trunk-h4-splat"]["gpu_event"]["all"]["median_ms"]
    )
    h2_median = float(
        results["centered-trunk-h2-splat"]["gpu_event"]["all"]["median_ms"]
    )
    report = {
        "schema": "tauray.stereo-oidn.centered-trunks-frame-benchmark.v1",
        "definition": (
            "PyTorch CUDA inference_mode, batch one stereo pair, no debug "
            "outputs, data already resident on GPU. GPU-event time covers "
            "the complete public forward including geometry pyramid, "
            "network, PU decode, and odd-size crop; it excludes disk I/O and "
            "host-to-device transfer."
        ),
        "dataset": file_record(dataset),
        "resolution": {"width": 1280, "height": 720},
        "device": {
            "name": torch.cuda.get_device_name(device),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
        },
        "warmup_iterations_per_sample": warmup,
        "timed_iterations_per_sample": repeats,
        "stereo_pairs": 6,
        "models": results,
        "c1_vs_c": {
            "median_speedup": c_median / c1_median,
            "median_time_reduction_fraction": 1.0 - c1_median / c_median,
        },
        "h2_vs_c": {
            "median_speedup": c_median / h2_median,
            "median_time_reduction_fraction": 1.0 - h2_median / c_median,
        },
        "h2_vs_c1": {
            "median_speedup": c1_median / h2_median,
            "median_time_reduction_fraction": 1.0 - h2_median / c1_median,
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    csv_path = output.with_suffix(".csv")
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    labels = {
        "centered-h8-h16-splat": "C · Centered H/8+H/16",
        "centered-trunk-h4-splat": "C1 · Center trunk H/4",
        "centered-trunk-h2-splat": "H2 · Center trunk H/2",
    }
    summary_rows = []
    for model_id, _ in specifications:
        model_result = results[model_id]
        gpu = model_result["gpu_event"]["all"]
        wall = model_result["synchronized_wall"]["all"]
        summary_rows.append(
            {
                "model_id": model_id,
                "model": labels[model_id],
                "gpu_median_ms": gpu["median_ms"],
                "gpu_p95_ms": gpu["p95_ms"],
                "gpu_mean_ms": gpu["mean_ms"],
                "wall_median_ms": wall["median_ms"],
                "peak_vram_mb": model_result["peak_vram_mb"],
                "speedup_vs_c": c_median / float(gpu["median_ms"]),
            }
        )
    summary_csv = output.with_name(output.stem + "-summary.csv")
    with summary_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)
    markdown = [
        "# Kitchen 720p centered Stereo-OIDN frame timing",
        "",
        "One 1280×720 stereo pair; PyTorch CUDA inference mode; tensors already reside on the GPU.",
        "",
        "| Model | GPU median | GPU p95 | GPU mean | Wall median | Peak VRAM | Speedup vs C |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary_rows:
        markdown.append(
            f"| {row['model']} | {float(row['gpu_median_ms']):.3f} ms | "
            f"{float(row['gpu_p95_ms']):.3f} ms | "
            f"{float(row['gpu_mean_ms']):.3f} ms | "
            f"{float(row['wall_median_ms']):.3f} ms | "
            f"{float(row['peak_vram_mb']):.1f} MiB | "
            f"{float(row['speedup_vs_c']):.3f}× |"
        )
    summary_md = output.with_name(output.stem + "-summary.md")
    summary_md.write_text("\n".join(markdown) + "\n", encoding="utf-8")
    print(output, flush=True)
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--c1-checkpoint", type=Path, default=DEFAULT_C1)
    parser.add_argument("--c-checkpoint", type=Path, default=DEFAULT_C)
    parser.add_argument("--h2-checkpoint", type=Path, default=DEFAULT_H2)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=30)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    benchmark(
        dataset=args.dataset.resolve(),
        c1_checkpoint=args.c1_checkpoint.resolve(),
        c_checkpoint=args.c_checkpoint.resolve(),
        h2_checkpoint=args.h2_checkpoint.resolve(),
        output=args.output.resolve(),
        warmup=args.warmup,
        repeats=args.repeats,
    )


if __name__ == "__main__":
    main()
