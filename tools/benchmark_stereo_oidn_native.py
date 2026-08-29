"""Interleaved 720p benchmark for eager and native Stereo-OIDN inference.

The benchmark compares both halves of the native-inference plan on identical
resident inputs: batched two-eye Mono-OIDN first, then the fast H/4 centered
model.  Every timed round executes all six variants on one CUDA stream and
rotates the first variant, preventing a fixed order from systematically
benefiting from boost clocks or allocator warm state.  CUDA events cover the
complete public forward, including geometry preparation and PU decoding.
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
    NativeCenteredH4OIDN,
    NativeExecutionConfig,
    NativeMonoOIDN,
)
from stereo_oidn.train import (
    build_model,
    forward_model,
    validate_checkpoint_model_config,
)


MONO_ID = "mono"
CENTERED_ID = "centered-trunk-h4-fast-splat"

MONO_EAGER = "mono-eager-fp32"
MONO_NATIVE_FP32 = "mono-native-fp32"
MONO_NATIVE_FP16 = "mono-native-fp16"
CENTERED_EAGER = "centered-h4-fast-eager-fp32"
CENTERED_NATIVE_FP32 = "centered-h4-fast-native-fp32"
CENTERED_NATIVE_FP16 = "centered-h4-fast-native-fp16"
VARIANT_ORDER = (
    MONO_EAGER,
    MONO_NATIVE_FP32,
    MONO_NATIVE_FP16,
    CENTERED_EAGER,
    CENTERED_NATIVE_FP32,
    CENTERED_NATIVE_FP16,
)
PARITY_RELATIVE_RMSE_LIMITS = {
    MONO_NATIVE_FP32: 5.0e-3,
    MONO_NATIVE_FP16: 1.0e-2,
    CENTERED_NATIVE_FP32: 5.0e-3,
    CENTERED_NATIVE_FP16: 1.0e-2,
}

DEFAULT_DATASET = Path(
    r"G:\stereo-oidn-kitchen-720p-overfit\dataset\dataset_manifest.json"
)
DEFAULT_MONO = Path(
    r"G:\stereo-oidn-kitchen-720p-official-finetune-overfit"
    r"\training\mono\best.safetensors"
)
DEFAULT_CENTERED = Path(
    r"G:\stereo-oidn-kitchen-720p-c1-fast-b64-h4-overfit"
    r"\training\centered-trunk-h4-fast-splat\best.safetensors"
)
DEFAULT_OUTPUT = Path(
    r"G:\stereo-oidn-native-kernels\timing"
    r"\native-eager-720p-interleaved.json"
)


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


def _same_contract(
    reference: Mapping[str, Any] | None,
    candidate: Mapping[str, Any] | None,
) -> bool:
    return json.dumps(reference or {}, sort_keys=True) == json.dumps(
        candidate or {}, sort_keys=True
    )


def _loader(dataset_manifest: Path, split: str) -> DataLoader:
    fields = DatasetFields(
        static=frozenset({"target"}),
        geometry=MODEL_GEOMETRY_FIELDS[CENTERED_ID],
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
    mono_checkpoint: Path,
    centered_checkpoint: Path,
    device: torch.device,
    stereo_kernels: str,
) -> tuple[
    dict[str, Variant],
    dict[str, Mapping[str, Any]],
    dict[str, Mapping[str, Any]],
]:
    mono, mono_metadata, mono_config = _load_eager_model(
        MONO_ID, mono_checkpoint, device
    )
    centered, centered_metadata, centered_config = _load_eager_model(
        CENTERED_ID, centered_checkpoint, device
    )
    if not _same_contract(
        mono_metadata.get("input_contract"),
        centered_metadata.get("input_contract"),
    ):
        raise RuntimeError(
            "Mono and centered checkpoints have different input contracts"
        )

    native_mono_fp32 = NativeMonoOIDN(
        mono,
        config=NativeExecutionConfig(precision="fp32"),
    )
    native_mono_fp16 = NativeMonoOIDN(
        mono,
        config=NativeExecutionConfig(precision="fp16"),
    )
    native_centered_fp32 = NativeCenteredH4OIDN(
        centered,
        config=NativeExecutionConfig(
            precision="fp32",
            stereo_kernels=stereo_kernels,
        ),
    )
    native_centered_fp16 = NativeCenteredH4OIDN(
        centered,
        config=NativeExecutionConfig(
            precision="fp16",
            stereo_kernels=stereo_kernels,
        ),
    )

    variants = {
        MONO_EAGER: Variant(MONO_EAGER, MONO_ID, "pytorch-eager", "fp32", mono),
        MONO_NATIVE_FP32: Variant(
            MONO_NATIVE_FP32, MONO_ID, "cudnn-native", "fp32", native_mono_fp32
        ),
        MONO_NATIVE_FP16: Variant(
            MONO_NATIVE_FP16, MONO_ID, "cudnn-native", "fp16", native_mono_fp16
        ),
        CENTERED_EAGER: Variant(
            CENTERED_EAGER,
            CENTERED_ID,
            "pytorch-eager",
            "fp32",
            centered,
        ),
        CENTERED_NATIVE_FP32: Variant(
            CENTERED_NATIVE_FP32,
            CENTERED_ID,
            "cudnn-native",
            "fp32",
            native_centered_fp32,
        ),
        CENTERED_NATIVE_FP16: Variant(
            CENTERED_NATIVE_FP16,
            CENTERED_ID,
            "cudnn-native",
            "fp16",
            native_centered_fp16,
        ),
    }
    metadata = {MONO_ID: mono_metadata, CENTERED_ID: centered_metadata}
    configurations = {MONO_ID: mono_config, CENTERED_ID: centered_config}
    return variants, metadata, configurations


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
        None if variant.model_id == MONO_ID else geometry,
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
        "mono_native_fp32_vs_eager": compare(MONO_EAGER, MONO_NATIVE_FP32),
        "mono_native_fp16_vs_eager": compare(MONO_EAGER, MONO_NATIVE_FP16),
        "centered_native_fp32_vs_eager": compare(
            CENTERED_EAGER, CENTERED_NATIVE_FP32
        ),
        "centered_native_fp16_vs_eager": compare(
            CENTERED_EAGER, CENTERED_NATIVE_FP16
        ),
        "centered_vs_mono_native_fp32": compare(
            MONO_NATIVE_FP32, CENTERED_NATIVE_FP32
        ),
        "centered_vs_mono_native_fp16": compare(
            MONO_NATIVE_FP16, CENTERED_NATIVE_FP16
        ),
    }


def benchmark(
    *,
    dataset: Path,
    mono_checkpoint: Path,
    centered_checkpoint: Path,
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

    missing = [
        str(path)
        for path in (dataset, mono_checkpoint, centered_checkpoint)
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
        mono_checkpoint=mono_checkpoint,
        centered_checkpoint=centered_checkpoint,
        device=device,
        stereo_kernels=stereo_kernels,
    )
    loader = _loader(dataset, split)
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
                CENTERED_ID,
                device,
                metadata[CENTERED_ID].get("input_contract"),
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
                metadata[CENTERED_ID]["input_contract"].get(
                    "peak_luminance", 100.0
                )
            )
            parity = {
                MONO_NATIVE_FP32: parity_record(
                    last_outputs[MONO_EAGER],
                    last_outputs[MONO_NATIVE_FP32],
                    peak_luminance=peak_luminance,
                    relative_rmse_limit=PARITY_RELATIVE_RMSE_LIMITS[
                        MONO_NATIVE_FP32
                    ],
                ),
                MONO_NATIVE_FP16: parity_record(
                    last_outputs[MONO_EAGER],
                    last_outputs[MONO_NATIVE_FP16],
                    peak_luminance=peak_luminance,
                    relative_rmse_limit=PARITY_RELATIVE_RMSE_LIMITS[
                        MONO_NATIVE_FP16
                    ],
                ),
                CENTERED_NATIVE_FP32: parity_record(
                    last_outputs[CENTERED_EAGER],
                    last_outputs[CENTERED_NATIVE_FP32],
                    peak_luminance=peak_luminance,
                    relative_rmse_limit=PARITY_RELATIVE_RMSE_LIMITS[
                        CENTERED_NATIVE_FP32
                    ],
                ),
                CENTERED_NATIVE_FP16: parity_record(
                    last_outputs[CENTERED_EAGER],
                    last_outputs[CENTERED_NATIVE_FP16],
                    peak_luminance=peak_luminance,
                    relative_rmse_limit=PARITY_RELATIVE_RMSE_LIMITS[
                        CENTERED_NATIVE_FP16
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
    checkpoint_records = {
        MONO_ID: file_record(mono_checkpoint),
        CENTERED_ID: file_record(centered_checkpoint),
    }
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
        if isinstance(variant.model, NativeCenteredH4OIDN):
            result["custom_stereo_active"] = bool(
                variant.model.custom_stereo_active
                and kernel_status.get("extension_available", False)
            )
        model_results[name] = result

    report = {
        "schema": "tauray.stereo-oidn.native-interleaved-benchmark.v1",
        "definition": (
            "PyTorch inference_mode with one resident 1280x720 stereo pair per "
            "call. Every timed round executes all eager/native and FP32/FP16 "
            "variants once on the same CUDA stream, rotating the first variant. "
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
    parser.add_argument("--mono-checkpoint", type=Path, default=DEFAULT_MONO)
    parser.add_argument(
        "--centered-checkpoint", type=Path, default=DEFAULT_CENTERED
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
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
    benchmark(
        dataset=args.dataset.resolve(),
        mono_checkpoint=args.mono_checkpoint.resolve(),
        centered_checkpoint=args.centered_checkpoint.resolve(),
        output=args.output.resolve(),
        split=args.split,
        warmup=args.warmup,
        repeats=args.repeats,
        pairs=args.pairs,
        stereo_kernels=args.stereo_kernels,
    )


if __name__ == "__main__":
    main()
