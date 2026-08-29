"""Interleaved 720p benchmark for native H4-to-H2 inference.

Every timed round executes eager FP32, native FP32, and native FP16 on the same
resident input and one CUDA stream. The first variant rotates so no backend
systematically benefits from boost clocks or allocator warm state. CUDA events
cover the complete public forward, including geometry preparation and PU
decoding.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from stereo_oidn.dataset import DatasetFields, StereoDataset, stereo_collate_torch
from stereo_oidn.evaluate import MODEL_GEOMETRY_FIELDS, _evaluation_model_tensors
from stereo_oidn.io import load_checkpoint, sha256_json
from stereo_oidn.losses import pu_encode
from stereo_oidn.native_inference import (
    NativeH4H2OIDN,
    prepare_native_inference,
)
from stereo_oidn.train import (
    build_model,
    forward_model,
    validate_checkpoint_model_config,
)


H4_H2_ID = "centered-trunk-h4-h2-splat"
COMPACT_ID = "centered-trunk-h4-h2-compact-splat"
H4_H2_MODEL_IDS = (H4_H2_ID, COMPACT_ID)

EAGER = "h4-h2-eager-fp32"
NATIVE_FP32 = "h4-h2-native-fp32"
NATIVE_FP16 = "h4-h2-native-fp16"
VARIANT_ORDER = (
    EAGER,
    NATIVE_FP32,
    NATIVE_FP16,
)
PARITY_RELATIVE_RMSE_LIMITS = {
    NATIVE_FP32: 5.0e-3,
    NATIVE_FP16: 1.0e-2,
}

DEFAULT_DATASET = Path(
    r"G:\stereo-oidn-kitchen-720p-overfit\dataset\dataset_manifest.json"
)
DEFAULT_CHECKPOINTS = {
    H4_H2_ID: Path(
        r"G:\stereo-oidn-kitchen-720p-h4-h2-overfit"
        r"\training\centered-trunk-h4-h2-splat\best.safetensors"
    ),
    COMPACT_ID: Path(
        r"G:\stereo-oidn-kitchen-720p-h4-h2-compact-overfit"
        r"\training\centered-trunk-h4-h2-compact-splat\best.safetensors"
    ),
}
DEFAULT_OUTPUTS = {
    model_id: checkpoint.parents[2]
    / "timing"
    / "native-eager-720p-interleaved.json"
    for model_id, checkpoint in DEFAULT_CHECKPOINTS.items()
}


@dataclass(frozen=True)
class Variant:
    name: str
    model_id: str
    implementation: str
    precision: str
    model: nn.Module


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
        "p05_ms": float(np.percentile(array, 5)),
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


def tensor_difference(
    reference: torch.Tensor, candidate: torch.Tensor
) -> dict[str, Any]:
    if reference.shape != candidate.shape:
        raise RuntimeError(
            f"parity shapes differ: {tuple(reference.shape)} vs "
            f"{tuple(candidate.shape)}"
        )
    reference32 = reference.float()
    candidate32 = candidate.float()
    reference_finite = bool(torch.isfinite(reference32).all().item())
    candidate_finite = bool(torch.isfinite(candidate32).all().item())
    if not reference_finite or not candidate_finite:
        raise RuntimeError(
            "parity tensors must be finite: "
            f"reference={reference_finite}, candidate={candidate_finite}"
        )
    difference = (candidate32 - reference32).abs()
    reference_rms = torch.sqrt(torch.mean(reference32.square()))
    rmse = torch.sqrt(torch.mean(difference.square()))
    result = {
        "shape": list(candidate.shape),
        "dtype": str(candidate.dtype).removeprefix("torch."),
        "finite": candidate_finite,
        "mae": float(difference.mean().item()),
        "rmse": float(rmse.item()),
        "max_abs": float(difference.max().item()),
        "relative_rmse": float(
            (rmse / reference_rms.clamp_min(torch.finfo(torch.float32).eps)).item()
        ),
    }
    if not all(
        np.isfinite(result[name])
        for name in ("mae", "rmse", "max_abs", "relative_rmse")
    ):
        raise RuntimeError("parity metrics must be finite")
    return result


def parity_record(
    reference: torch.Tensor,
    candidate: torch.Tensor,
    *,
    peak_luminance: float,
    relative_rmse_limit: float,
) -> dict[str, Any]:
    """Measure public HDR and normalized PU parity and enforce a quality gate."""

    result = tensor_difference(reference, candidate)
    result["normalized_pu"] = tensor_difference(
        pu_encode(reference.clamp_min(0.0), peak_luminance=peak_luminance),
        pu_encode(candidate.clamp_min(0.0), peak_luminance=peak_luminance),
    )
    result["relative_rmse_limit"] = float(relative_rmse_limit)
    result["passed"] = bool(result["relative_rmse"] <= relative_rmse_limit)
    if not result["passed"]:
        raise RuntimeError(
            "native inference parity failed: relative RMSE "
            f"{result['relative_rmse']:.6g} exceeds {relative_rmse_limit:.6g}"
        )
    return result


def _loader(dataset_manifest: Path, split: str, model_id: str) -> DataLoader:
    fields = DatasetFields(
        static=frozenset({"target"}),
        geometry=MODEL_GEOMETRY_FIELDS[model_id],
        sample=frozenset({"color", "albedo", "normal"}),
    )
    dataset = StereoDataset(
        dataset_manifest,
        split=split,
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


def _load_eager_model(
    model_id: str,
    checkpoint: Path,
    device: torch.device,
) -> tuple[nn.Module, Mapping[str, Any], Mapping[str, Any]]:
    state, metadata = load_checkpoint(checkpoint)
    tagged_model = metadata.get("model_id")
    if metadata.get("schema") != "tauray.stereo-oidn.checkpoint.v1":
        raise RuntimeError(f"checkpoint {checkpoint} has an invalid schema")
    if tagged_model != model_id:
        raise RuntimeError(
            f"checkpoint {checkpoint} is tagged {tagged_model!r}, "
            f"expected {model_id!r}"
        )
    input_contract = metadata.get("input_contract")
    if not isinstance(input_contract, Mapping):
        raise RuntimeError(f"checkpoint {checkpoint} has no input contract")
    if metadata.get("input_contract_sha256") != sha256_json(input_contract):
        raise RuntimeError(
            f"checkpoint {checkpoint} input contract hash is invalid"
        )
    model, model_config = build_model(model_id)
    validate_checkpoint_model_config(
        model_id,
        metadata,
        model_config,
        operation="native benchmark",
    )
    model.load_state_dict(state, strict=True)
    return model.to(device).eval(), metadata, model_config


def _prepare_variants(
    *,
    model_id: str,
    checkpoint: Path,
    device: torch.device,
    stereo_kernels: str,
) -> tuple[
    dict[str, Variant],
    dict[str, Mapping[str, Any]],
    dict[str, Mapping[str, Any]],
]:
    eager, metadata, model_config = _load_eager_model(
        model_id, checkpoint, device
    )
    native_fp32 = prepare_native_inference(
        eager,
        model_id,
        precision="fp32",
        stereo_kernels=stereo_kernels,
    )
    native_fp16 = prepare_native_inference(
        eager,
        model_id,
        precision="fp16",
        stereo_kernels=stereo_kernels,
    )

    variants = {
        EAGER: Variant(
            EAGER,
            model_id,
            "pytorch-eager",
            "fp32",
            eager,
        ),
        NATIVE_FP32: Variant(
            NATIVE_FP32,
            model_id,
            "cudnn-native",
            "fp32",
            native_fp32,
        ),
        NATIVE_FP16: Variant(
            NATIVE_FP16,
            model_id,
            "cudnn-native",
            "fp16",
            native_fp16,
        ),
    }
    return variants, {model_id: metadata}, {model_id: model_config}


def _kernel_preflight(mode: str) -> dict[str, Any]:
    record: dict[str, Any] = {"mode": mode}
    if mode == "disabled":
        record.update({"requested": False, "extension_available": False})
        return record
    from stereo_oidn.native_kernels import (
        load_native_kernels,
        native_kernels_load_error,
    )

    extension = load_native_kernels()
    record.update(
        {
            "requested": True,
            "extension_available": extension is not None,
            "load_error": native_kernels_load_error(),
        }
    )
    if mode == "required" and extension is None:
        raise RuntimeError(
            "required custom stereo kernels could not be loaded: "
            f"{record['load_error']}"
        )
    return record


def _run_variant(
    variant: Variant,
    value: torch.Tensor,
    geometry: Any,
    input_contract: Mapping[str, Any] | None,
) -> torch.Tensor:
    return forward_model(
        variant.model,
        variant.model_id,
        value,
        geometry,
        return_debug=False,
        input_contract=input_contract,
    )


def _comparisons(model_results: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    def compare(baseline: str, candidate: str) -> dict[str, Any]:
        return {
            "baseline": baseline,
            "candidate": candidate,
            "by_statistic": relative_stats(
                model_results[baseline]["gpu_event"],
                model_results[candidate]["gpu_event"],
            ),
        }

    return {
        "native_fp32_vs_eager": compare(EAGER, NATIVE_FP32),
        "native_fp16_vs_eager": compare(EAGER, NATIVE_FP16),
    }


def benchmark(
    *,
    dataset: Path,
    model_id: str,
    checkpoint: Path,
    output: Path,
    split: str,
    warmup: int,
    repeats: int,
    pairs: int,
    stereo_kernels: str,
) -> Path:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the native inference benchmark")
    if warmup < 1:
        raise ValueError("warmup must be at least one")
    if repeats < 5:
        raise ValueError("repeats must be at least five")
    if pairs < 1:
        raise ValueError("pairs must be at least one")
    if stereo_kernels not in {"auto", "required", "disabled"}:
        raise ValueError(f"invalid stereo kernel mode {stereo_kernels!r}")
    if model_id not in H4_H2_MODEL_IDS:
        raise ValueError(f"unsupported H4-to-H2 model id {model_id!r}")

    missing = [
        str(path)
        for path in (dataset, checkpoint)
        if not path.is_file()
    ]
    if missing:
        raise FileNotFoundError("missing benchmark inputs:\n" + "\n".join(missing))

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.use_deterministic_algorithms(False)
    kernel_status = _kernel_preflight(stereo_kernels)
    variants, metadata, configurations = _prepare_variants(
        model_id=model_id,
        checkpoint=checkpoint,
        device=device,
        stereo_kernels=stereo_kernels,
    )
    loader = _loader(dataset, split, model_id)
    if pairs > len(loader.dataset):
        raise ValueError(
            f"pairs={pairs} exceeds the {split!r} split size {len(loader.dataset)}"
        )

    samples: dict[str, list[float]] = {name: [] for name in VARIANT_ORDER}
    per_pair: list[dict[str, Any]] = []
    timed_first_counts = {name: 0 for name in VARIANT_ORDER}
    global_warmup_round = 0
    global_timed_round = 0

    with torch.inference_mode():
        for pair_index, batch in enumerate(loader):
            if pair_index >= pairs:
                break
            value, geometry, _ = _evaluation_model_tensors(
                batch,
                model_id,
                device,
                metadata[model_id].get("input_contract"),
            )
            height, width = (int(value.shape[-2]), int(value.shape[-1]))
            if (height, width) != (720, 1280):
                raise RuntimeError(
                    "this benchmark is locked to 720p stereo inputs; got "
                    f"{height}x{width} for {batch['sample_id'][0]}"
                )

            for _ in range(warmup):
                for name in rotated_order(VARIANT_ORDER, global_warmup_round):
                    variant = variants[name]
                    _run_variant(
                        variant,
                        value,
                        geometry,
                        metadata[variant.model_id].get("input_contract"),
                    )
                global_warmup_round += 1
            torch.cuda.synchronize(device)

            pair_samples = {name: [] for name in VARIANT_ORDER}
            rounds: list[dict[str, Any]] = []
            last_outputs: dict[str, torch.Tensor] = {}
            for pair_round in range(repeats):
                order = rotated_order(VARIANT_ORDER, global_timed_round)
                timed_first_counts[order[0]] += 1
                events: dict[str, tuple[torch.cuda.Event, torch.cuda.Event]] = {}
                for name in order:
                    variant = variants[name]
                    start = torch.cuda.Event(enable_timing=True)
                    end = torch.cuda.Event(enable_timing=True)
                    start.record()
                    last_outputs[name] = _run_variant(
                        variant,
                        value,
                        geometry,
                        metadata[variant.model_id].get("input_contract"),
                    )
                    end.record()
                    events[name] = (start, end)
                events[order[-1]][1].synchronize()
                elapsed_by_variant: dict[str, float] = {}
                for name in VARIANT_ORDER:
                    start, end = events[name]
                    elapsed = float(start.elapsed_time(end))
                    samples[name].append(elapsed)
                    pair_samples[name].append(elapsed)
                    elapsed_by_variant[name] = elapsed
                rounds.append(
                    {
                        "pair_round": pair_round,
                        "global_round": global_timed_round,
                        "execution_order": list(order),
                        "gpu_event_ms": elapsed_by_variant,
                    }
                )
                global_timed_round += 1

            peak_luminance = float(
                metadata[model_id]["input_contract"].get(
                    "peak_luminance", 100.0
                )
            )
            parity = {
                NATIVE_FP32: parity_record(
                    last_outputs[EAGER],
                    last_outputs[NATIVE_FP32],
                    peak_luminance=peak_luminance,
                    relative_rmse_limit=PARITY_RELATIVE_RMSE_LIMITS[
                        NATIVE_FP32
                    ],
                ),
                NATIVE_FP16: parity_record(
                    last_outputs[EAGER],
                    last_outputs[NATIVE_FP16],
                    peak_luminance=peak_luminance,
                    relative_rmse_limit=PARITY_RELATIVE_RMSE_LIMITS[
                        NATIVE_FP16
                    ],
                ),
            }
            per_pair.append(
                {
                    "sample_id": str(batch["sample_id"][0]),
                    "scene": str(batch["scene"][0]),
                    "reuse": str(batch["reuse"][0]),
                    "resolution": {"width": width, "height": height},
                    "gpu_event": {
                        name: stats(pair_samples[name]) for name in VARIANT_ORDER
                    },
                    "parity_against_matching_eager": parity,
                    "rounds": rounds,
                }
            )
            del value, geometry, last_outputs

    model_results: dict[str, Any] = {}
    checkpoint_records = {model_id: file_record(checkpoint)}
    for name in VARIANT_ORDER:
        variant = variants[name]
        result: dict[str, Any] = {
            "model_id": variant.model_id,
            "implementation": variant.implementation,
            "compute_precision": variant.precision,
            "checkpoint": checkpoint_records[variant.model_id],
            "model_config": configurations[variant.model_id],
            "gpu_event": stats(samples[name]),
        }
        if isinstance(variant.model, NativeH4H2OIDN):
            result["custom_stereo_active"] = bool(
                variant.model.custom_stereo_active
                and kernel_status.get("extension_available", False)
            )
        model_results[name] = result

    report = {
        "schema": "tauray.stereo-oidn.native-interleaved-benchmark.v1",
        "definition": (
            "PyTorch inference_mode with one resident 1280x720 stereo pair per "
            "call. Every timed round executes eager FP32, native FP32, and "
            "native FP16 once on the same CUDA stream, rotating the first "
            "variant. "
            "CUDA-event time includes geometry-pyramid materialization, input "
            "dtype/layout conversion, network execution, PU decode, and crop. "
            "It excludes dataset color PU encoding and auxiliary normalization, "
            "model loading, custom-kernel compilation, disk I/O, and host-to-"
            "device transfer."
        ),
        "dataset": file_record(dataset),
        "dataset_split": split,
        "resolution": {"width": 1280, "height": 720},
        "device": {
            "name": torch.cuda.get_device_name(device),
            "capability": list(torch.cuda.get_device_capability(device)),
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
        },
        "settings": {
            "warmup_rounds_per_pair": warmup,
            "timed_rounds_per_pair": repeats,
            "stereo_pairs": pairs,
            "samples_per_variant": pairs * repeats,
            "base_order": list(VARIANT_ORDER),
            "rotation": "cyclic_across_all_pairs_and_rounds",
            "timed_first_counts": timed_first_counts,
            "cudnn_benchmark": False,
            "cudnn_deterministic": False,
            "cudnn_allow_tf32": True,
            "matmul_allow_tf32": True,
            "deterministic_algorithms": False,
            "input_residency": "GPU before every timed round",
            "stream": "single default CUDA stream",
        },
        "custom_stereo_kernels": kernel_status,
        "quality_gate": {
            "domain": "linear HDR relative RMSE against matching eager FP32",
            "relative_rmse_limits": PARITY_RELATIVE_RMSE_LIMITS,
            "all_pairs_passed": True,
        },
        "variants": model_results,
        "comparisons": _comparisons(model_results),
        "per_pair": per_pair,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    for name in VARIANT_ORDER:
        summary = model_results[name]["gpu_event"]
        print(
            f"{name}: median={summary['median_ms']:.3f} ms, "
            f"mean={summary['mean_ms']:.3f} ms, "
            f"p95={summary['p95_ms']:.3f} ms",
            flush=True,
        )
    print(output, flush=True)
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument(
        "--model-id", choices=H4_H2_MODEL_IDS, default=COMPACT_ID
    )
    parser.add_argument(
        "--checkpoint",
        "--compact-checkpoint",
        dest="checkpoint",
        type=Path,
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--split", default="train")
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--pairs", type=int, default=6)
    parser.add_argument(
        "--stereo-kernels",
        choices=("auto", "required", "disabled"),
        default="auto",
        help=(
            "auto uses the custom splat/gather extension when available; "
            "required fails closed; disabled measures the PyTorch transfer fallback"
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    checkpoint = args.checkpoint or DEFAULT_CHECKPOINTS[args.model_id]
    output = args.output or DEFAULT_OUTPUTS[args.model_id]
    benchmark(
        dataset=args.dataset.resolve(),
        model_id=args.model_id,
        checkpoint=checkpoint.resolve(),
        output=output.resolve(),
        split=args.split,
        warmup=args.warmup,
        repeats=args.repeats,
        pairs=args.pairs,
        stereo_kernels=args.stereo_kernels,
    )


if __name__ == "__main__":
    main()
