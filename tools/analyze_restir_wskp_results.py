#!/usr/bin/env python3
"""Analyze the four-way native/WSKP ReSTIR experiment.

PSNR is measured in the RGB8, filmic-tonemapped PNG domain because that is the
output produced by render_native_results.ps1 and render_wskp_results.ps1.
Performance is taken from Tauray's per-frame DEVICE total after warmup.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
from collections import OrderedDict, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


class AnalysisError(RuntimeError):
    pass


METHODS = OrderedDict(
    [
        (
            "independent_native",
            {
                "label": "independent ReSTIR native",
                "tree": "native",
                "directory": "restir",
            },
        ),
        (
            "stereo_v21_native",
            {
                "label": "stereo ReSTIR PT v2.1 native",
                "tree": "native",
                "directory": "stereo-restir-v2.1-reuse-on",
            },
        ),
        (
            "independent_wskp",
            {
                "label": "independent ReSTIR WSKP denoised",
                "tree": "wskp",
                "directory": "restir",
            },
        ),
        (
            "stereo_v21_wskp",
            {
                "label": "stereo ReSTIR PT v2.1 WSKP denoised",
                "tree": "wskp",
                "directory": "stereo-restir-v2.1-reuse-on",
            },
        ),
    ]
)

IMAGE_RE = re.compile(r"^eye_(\d+)_(\d+)\.png$")
FRAME_RE = re.compile(r"^FRAME\s+(\d+):\s*$")
DEVICE_RE = re.compile(r"^DEVICE\s+(\d+):\s+([0-9eE+.-]+)\s+ms\s*$")
HOST_RE = re.compile(r"^HOST:\s+([0-9eE+.-]+)\s+ms\s*$")
STAGE_RE = re.compile(r"^\[(.+)\]\s+([0-9eE+.-]+)\s+ms\s*$")
PSNR_RE = re.compile(
    r"n:\s*(\d+)\s+.*?mse_avg:([0-9eE+.-]+)\s+.*?"
    r"psnr_avg:([0-9eE+.-]+|inf)",
    re.IGNORECASE,
)


def percentile(values: Sequence[float], fraction: float) -> float:
    if not values:
        raise AnalysisError("cannot calculate a percentile of an empty sample")
    ordered = sorted(values)
    position = fraction * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def distribution(values: Sequence[float]) -> dict[str, float | int]:
    if not values:
        raise AnalysisError("cannot summarize an empty sample")
    return {
        "count": len(values),
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
        "p95": percentile(values, 0.95),
        "minimum": min(values),
        "maximum": max(values),
    }


def load_metadata(directory: Path) -> dict[str, Any]:
    path = directory / "metadata.json"
    if not path.is_file():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as error:
        raise AnalysisError(f"cannot read metadata {path}: {error}") from error
    if not isinstance(value, dict):
        raise AnalysisError(f"metadata must be a JSON object: {path}")
    return value


def discover_sequence(directory: Path) -> tuple[list[int], int]:
    if not directory.is_dir():
        raise AnalysisError(f"result directory does not exist: {directory}")
    keys: set[tuple[int, int]] = set()
    for path in directory.iterdir():
        match = IMAGE_RE.match(path.name)
        if match:
            keys.add((int(match.group(1)), int(match.group(2))))
    if not keys:
        raise AnalysisError(f"no eye_<frame>_<view>.png images in {directory}")
    views = sorted({view for _, view in keys})
    if views != [0, 1]:
        raise AnalysisError(f"expected views 0 and 1 in {directory}; found {views}")
    frames = sorted({frame for frame, _ in keys})
    expected_frames = list(range(len(frames)))
    if frames != expected_frames:
        raise AnalysisError(
            f"frames in {directory} must be contiguous from zero; found {frames}"
        )
    expected_keys = {(frame, view) for frame in frames for view in views}
    if keys != expected_keys:
        missing = sorted(expected_keys - keys)
        raise AnalysisError(f"incomplete stereo sequence in {directory}: {missing}")
    return frames, len(views)


def parse_timing(
    path: Path, warmup_frames: int, measurement_frames: int
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if not path.is_file() or path.stat().st_size == 0:
        raise AnalysisError(f"timing log is missing or empty: {path}")

    frame_order: list[int] = []
    devices: dict[int, dict[int, float]] = defaultdict(dict)
    hosts: dict[int, float] = {}
    stages: dict[int, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    current_frame: int | None = None
    section: str | None = None

    for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        match = FRAME_RE.match(line)
        if match:
            current_frame = int(match.group(1))
            if current_frame in frame_order:
                raise AnalysisError(f"duplicate frame {current_frame} in {path}")
            frame_order.append(current_frame)
            section = None
            continue
        match = DEVICE_RE.match(line)
        if match and current_frame is not None:
            device = int(match.group(1))
            devices[current_frame][device] = float(match.group(2))
            section = "device"
            continue
        match = HOST_RE.match(line)
        if match and current_frame is not None:
            hosts[current_frame] = float(match.group(1))
            section = "host"
            continue
        match = STAGE_RE.match(line)
        if match and current_frame is not None and section == "device":
            stages[current_frame][match.group(1)] += float(match.group(2))

    selected = [frame for frame in frame_order if frame >= warmup_frames]
    if len(selected) < measurement_frames:
        raise AnalysisError(
            f"{path} has {len(selected)} timing frames after warmup "
            f"{warmup_frames}; expected {measurement_frames}"
        )
    selected = selected[:measurement_frames]

    rows: list[dict[str, Any]] = []
    for output_frame, timing_frame in enumerate(selected):
        if not devices[timing_frame]:
            raise AnalysisError(f"missing DEVICE total for frame {timing_frame}: {path}")
        if timing_frame not in hosts:
            raise AnalysisError(f"missing HOST total for frame {timing_frame}: {path}")
        # Multiple GPUs execute concurrently; the slowest device determines
        # the frame's GPU critical path.
        gpu_ms = max(devices[timing_frame].values())
        wskp_ms = sum(
            value
            for name, value in stages[timing_frame].items()
            if name.lower().startswith("wskp (")
        )
        rows.append(
            {
                "frame": output_frame,
                "timing_frame": timing_frame,
                "gpu_ms": gpu_ms,
                "host_ms": hosts[timing_frame],
                "wskp_ms": wskp_ms,
                "device_count": len(devices[timing_frame]),
            }
        )

    gpu = distribution([row["gpu_ms"] for row in rows])
    host = distribution([row["host_ms"] for row in rows])
    wskp = distribution([row["wskp_ms"] for row in rows])
    return {"gpu_ms": gpu, "host_ms": host, "wskp_ms": wskp}, rows


def run_ffmpeg_psnr(
    ffmpeg: str,
    estimate_directory: Path,
    reference: Path,
    eye: int,
    frame_count: int,
) -> list[dict[str, float | int]]:
    if not reference.is_file():
        raise AnalysisError(f"reference image does not exist: {reference}")
    pattern = estimate_directory / f"eye_%d_{eye}.png"
    null_output = "NUL" if os.name == "nt" else "/dev/null"
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-loop",
        "1",
        "-framerate",
        "25",
        "-i",
        str(reference),
        "-framerate",
        "25",
        "-start_number",
        "0",
        "-i",
        str(pattern),
        "-filter_complex",
        (
            f"[1:v]trim=end_frame={frame_count},format=rgb24[estimate];"
            f"[0:v]trim=end_frame={frame_count},format=rgb24[reference];"
            "[estimate][reference]psnr=stats_file=-"
        ),
        "-frames:v",
        str(frame_count),
        "-f",
        "null",
        null_output,
    ]
    completed = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout).strip()
        raise AnalysisError(
            f"ffmpeg PSNR failed for {estimate_directory}, eye {eye}: {detail}"
        )
    matches = PSNR_RE.findall(completed.stdout + "\n" + completed.stderr)
    if len(matches) != frame_count:
        raise AnalysisError(
            f"ffmpeg returned {len(matches)} PSNR frames for "
            f"{estimate_directory}, eye {eye}; expected {frame_count}"
        )
    rows = []
    for index_text, mse_text, psnr_text in matches:
        rows.append(
            {
                "frame": int(index_text) - 1,
                "eye": eye,
                "mse": float(mse_text),
                "psnr_db": float(psnr_text),
            }
        )
    return rows


def psnr_from_mse(mse: float) -> float:
    if mse <= 0.0:
        return math.inf
    return 10.0 * math.log10((255.0 * 255.0) / mse)


def quality_summary(
    rows: Sequence[Mapping[str, float | int]], frame_count: int
) -> dict[str, Any]:
    all_mse = [float(row["mse"]) for row in rows]
    steady_start = frame_count // 2
    steady_mse = [
        float(row["mse"])
        for row in rows
        if int(row["frame"]) >= steady_start
    ]
    final_mse = [
        float(row["mse"])
        for row in rows
        if int(row["frame"]) == frame_count - 1
    ]
    eyes = {}
    for eye in (0, 1):
        values = [float(row["mse"]) for row in rows if int(row["eye"]) == eye]
        eyes[str(eye)] = {
            "pooled_mse": statistics.fmean(values),
            "pooled_psnr_db": psnr_from_mse(statistics.fmean(values)),
        }
    return {
        "sample_count": len(rows),
        "pooled_mse": statistics.fmean(all_mse),
        "pooled_psnr_db": psnr_from_mse(statistics.fmean(all_mse)),
        "mean_frame_psnr_db": statistics.fmean(
            float(row["psnr_db"]) for row in rows
        ),
        "median_frame_psnr_db": statistics.median(
            float(row["psnr_db"]) for row in rows
        ),
        "steady_state_start_frame": steady_start,
        "steady_state_psnr_db": psnr_from_mse(statistics.fmean(steady_mse)),
        "final_frame_psnr_db": psnr_from_mse(statistics.fmean(final_mse)),
        "per_eye": eyes,
    }


def write_csv(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    rows = list(rows)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def comparison(
    result: Mapping[str, Mapping[str, Any]], candidate: str, baseline: str
) -> dict[str, float]:
    candidate_gpu = float(result[candidate]["performance"]["gpu_ms"]["mean"])
    baseline_gpu = float(result[baseline]["performance"]["gpu_ms"]["mean"])
    candidate_psnr = float(result[candidate]["quality"]["pooled_psnr_db"])
    baseline_psnr = float(result[baseline]["quality"]["pooled_psnr_db"])
    return {
        "gpu_time_change_percent": (candidate_gpu / baseline_gpu - 1.0) * 100.0,
        "speed_ratio": baseline_gpu / candidate_gpu,
        "psnr_change_db": candidate_psnr - baseline_psnr,
    }


def format_float(value: float, digits: int = 3) -> str:
    if math.isinf(value):
        return "inf"
    return f"{value:.{digits}f}"


def build_report(
    scene: str,
    model: str,
    width: int,
    height: int,
    frame_count: int,
    warmup_frames: int,
    render_seed: Any,
    reference_spp: Any,
    reference_seed: Any,
    methods: Mapping[str, Mapping[str, Any]],
    comparisons: Mapping[str, Mapping[str, float]],
    warnings: Sequence[str],
) -> str:
    lines = [
        f"# ReSTIR native / WSKP experiment: {scene}",
        "",
        (
            f"Resolution: {width}x{height} per eye; warmup: {warmup_frames} "
            f"frames; measurement: {frame_count} frames; WSKP model: `{model}`."
        ),
        "",
        (
            f"Render RNG seed: {render_seed}; stereo reference: "
            f"{reference_spp} spp per eye, RNG seed {reference_seed}."
        ),
        "",
        (
            "PSNR is pooled RGB PSNR against a separately rendered high-SPP "
            "stereo reference in the 8-bit filmic-tonemapped PNG domain."
        ),
        "",
        "| Method | GPU mean ms | GPU p95 ms | stereo pairs/s | WSKP ms | pooled PSNR dB | steady PSNR dB | final PSNR dB |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method_id, method in methods.items():
        performance = method["performance"]
        quality = method["quality"]
        lines.append(
            "| {label} | {gpu_mean} | {gpu_p95} | {fps} | {wskp} | "
            "{psnr} | {steady} | {final} |".format(
                label=method["label"],
                gpu_mean=format_float(float(performance["gpu_ms"]["mean"])),
                gpu_p95=format_float(float(performance["gpu_ms"]["p95"])),
                fps=format_float(float(performance["stereo_pairs_per_second"]), 2),
                wskp=format_float(float(performance["wskp_ms"]["mean"])),
                psnr=format_float(float(quality["pooled_psnr_db"])),
                steady=format_float(float(quality["steady_state_psnr_db"])),
                final=format_float(float(quality["final_frame_psnr_db"])),
            )
        )

    lines.extend(
        [
            "",
            "## Paired contrasts",
            "",
            "Positive GPU change means slower; a speed ratio above 1 means faster.",
            "",
            "| Contrast (candidate vs baseline) | GPU change | speed ratio | PSNR change |",
            "|---|---:|---:|---:|",
        ]
    )
    contrast_labels = {
        "stereo_vs_independent_native": "stereo v2.1 native vs independent native",
        "stereo_vs_independent_wskp": "stereo v2.1 WSKP vs independent WSKP",
        "wskp_vs_native_independent": "independent WSKP vs independent native",
        "wskp_vs_native_stereo": "stereo v2.1 WSKP vs stereo v2.1 native",
    }
    for key, value in comparisons.items():
        lines.append(
            f"| {contrast_labels[key]} | "
            f"{value['gpu_time_change_percent']:+.2f}% | "
            f"{value['speed_ratio']:.3f}x | "
            f"{value['psnr_change_db']:+.3f} dB |"
        )
    if warnings:
        lines.extend(["", "## Warnings", ""])
        lines.extend(f"- {warning}" for warning in warnings)
    lines.extend(
        [
            "",
            "## Interpretation notes",
            "",
            "- `GPU mean ms` is the slowest DEVICE total per measured frame after warmup; it represents one completed stereo pair.",
            "- `WSKP ms` sums WSKP stages in the timing trace. Independent ReSTIR runs one stage per eye; v2.1 runs one two-layer stage after fusion.",
            "- `steady PSNR` pools the last half of measured frames; `final PSNR` pools the two final-eye images.",
            "- PNG PSNR measures display-space fidelity and includes 8-bit quantization. It is not linear-HDR PSNR.",
            "",
        ]
    )
    return "\n".join(lines)


def resolve_model(scene: str, requested: str) -> str:
    if requested != "auto":
        return requested
    return {
        "main-sponza": "sponza",
        "sponza": "sponza",
        "Sponza": "sponza",
        "living-room": "livingroom",
    }.get(scene, "classroom")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    repo = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", default="test")
    parser.add_argument("--wskp-model", default="auto")
    parser.add_argument(
        "--native-root", type=Path, default=repo / "result" / "native-undenoised"
    )
    parser.add_argument(
        "--wskp-root", type=Path, default=repo / "result" / "wskp-denoised"
    )
    parser.add_argument(
        "--reference-root", type=Path, default=repo / "reference" / "stereo"
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--warmup-frames", type=int)
    parser.add_argument("--ffmpeg", default=shutil.which("ffmpeg"))
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.ffmpeg:
        raise AnalysisError("ffmpeg is required for PNG PSNR but was not found")
    if args.warmup_frames is not None and args.warmup_frames < 0:
        raise AnalysisError("--warmup-frames cannot be negative")

    model = resolve_model(args.scene, args.wskp_model)
    method_directories: OrderedDict[str, Path] = OrderedDict()
    for method_id, spec in METHODS.items():
        if spec["tree"] == "native":
            directory = args.native_root / args.scene / spec["directory"]
        else:
            directory = args.wskp_root / args.scene / model / spec["directory"]
        method_directories[method_id] = directory.resolve()

    warnings: list[str] = []
    metadata = {key: load_metadata(path) for key, path in method_directories.items()}
    sequence_frames: dict[str, list[int]] = {}
    for key, directory in method_directories.items():
        frames, views = discover_sequence(directory)
        if views != 2:
            raise AnalysisError(f"{directory} does not contain two views")
        sequence_frames[key] = frames
    frame_counts = {len(frames) for frames in sequence_frames.values()}
    if len(frame_counts) != 1:
        raise AnalysisError(f"the four methods have different frame counts: {frame_counts}")
    frame_count = frame_counts.pop()

    for key, value in metadata.items():
        if not value:
            warnings.append(
                f"{METHODS[key]['label']} has no metadata.json; inferred its image count."
            )
    widths = {int(value["width"]) for value in metadata.values() if "width" in value}
    heights = {int(value["height"]) for value in metadata.values() if "height" in value}
    if len(widths) > 1 or len(heights) > 1:
        raise AnalysisError("the four methods have inconsistent metadata resolutions")
    width = next(iter(widths), 0)
    height = next(iter(heights), 0)

    warmups = {
        int(value["warmup_frames"])
        for value in metadata.values()
        if "warmup_frames" in value
    }
    if args.warmup_frames is not None:
        warmup_frames = args.warmup_frames
    elif len(warmups) == 1:
        warmup_frames = warmups.pop()
    elif not warmups:
        warmup_frames = 0
        warnings.append("No warmup metadata was found; timing analysis assumes zero warmup.")
    else:
        raise AnalysisError(f"the four methods use inconsistent warmup counts: {warmups}")

    comparable_fields = (
        "scene",
        "scene_arguments",
        "width",
        "height",
        "views",
        "frames",
        "warmup_frames",
        "rng_seed",
        "ipd",
        "recentering_distance",
        "tonemap",
        "filetype",
    )
    for field in comparable_fields:
        values = {
            json.dumps(value[field], sort_keys=True)
            for value in metadata.values()
            if field in value
        }
        if len(values) > 1:
            raise AnalysisError(f"metadata field {field!r} differs across methods: {values}")

    reference_directory = (args.reference_root / args.scene).resolve()
    reference_metadata = load_metadata(reference_directory)
    if reference_metadata:
        for field in (
            "scene",
            "scene_arguments",
            "width",
            "height",
            "views",
            "ipd",
            "tonemap",
            "filetype",
        ):
            render_values = {
                json.dumps(value[field], sort_keys=True)
                for value in metadata.values()
                if field in value
            }
            if field in reference_metadata and render_values and (
                json.dumps(reference_metadata[field], sort_keys=True)
                not in render_values
            ):
                raise AnalysisError(
                    f"reference metadata field {field!r} does not match results"
                )
        width = int(reference_metadata.get("width", width))
        height = int(reference_metadata.get("height", height))
    else:
        warnings.append(f"Stereo reference has no metadata.json: {reference_directory}")

    reference_images = [
        reference_directory / "eye_0.png",
        reference_directory / "eye_1.png",
    ]
    for reference in reference_images:
        if not reference.is_file():
            raise AnalysisError(f"stereo reference image is missing: {reference}")

    methods: OrderedDict[str, dict[str, Any]] = OrderedDict()
    timing_csv_rows: list[dict[str, Any]] = []
    quality_csv_rows: list[dict[str, Any]] = []
    for method_id, directory in method_directories.items():
        performance, timing_rows = parse_timing(
            directory / "timing.log", warmup_frames, frame_count
        )
        performance["stereo_pairs_per_second"] = (
            1000.0 / float(performance["gpu_ms"]["mean"])
        )
        if width and height:
            performance["megapixels_per_second"] = (
                width
                * height
                * 2
                * float(performance["stereo_pairs_per_second"])
                / 1_000_000.0
            )

        quality_rows = []
        for eye in (0, 1):
            quality_rows.extend(
                run_ffmpeg_psnr(
                    args.ffmpeg,
                    directory,
                    reference_images[eye],
                    eye,
                    frame_count,
                )
            )
        quality_rows.sort(key=lambda row: (int(row["frame"]), int(row["eye"])))
        quality = quality_summary(quality_rows, frame_count)
        methods[method_id] = {
            "label": METHODS[method_id]["label"],
            "directory": str(directory),
            "metadata": metadata[method_id],
            "performance": performance,
            "quality": quality,
        }
        for row in timing_rows:
            timing_csv_rows.append(
                {"method": method_id, "label": METHODS[method_id]["label"], **row}
            )
        for row in quality_rows:
            quality_csv_rows.append(
                {"method": method_id, "label": METHODS[method_id]["label"], **row}
            )

    if all(
        math.isinf(float(method["quality"]["pooled_psnr_db"]))
        for method in methods.values()
    ):
        raise AnalysisError(
            "all four outputs are pixel-identical to the stereo reference; "
            "check for a black or otherwise degenerate scene/reference"
        )

    comparisons = OrderedDict(
        [
            (
                "stereo_vs_independent_native",
                comparison(methods, "stereo_v21_native", "independent_native"),
            ),
            (
                "stereo_vs_independent_wskp",
                comparison(methods, "stereo_v21_wskp", "independent_wskp"),
            ),
            (
                "wskp_vs_native_independent",
                comparison(methods, "independent_wskp", "independent_native"),
            ),
            (
                "wskp_vs_native_stereo",
                comparison(methods, "stereo_v21_wskp", "stereo_v21_native"),
            ),
        ]
    )

    output_directory = args.output_dir or (
        Path(__file__).resolve().parents[1]
        / "result"
        / "restir-wskp-metrics"
        / args.scene
        / model
    )
    output_directory = output_directory.resolve()
    output_directory.mkdir(parents=True, exist_ok=True)
    result = {
        "schema_version": 1,
        "scene": args.scene,
        "wskp_model": model,
        "reference_directory": str(reference_directory),
        "reference_metadata": reference_metadata,
        "metric_domain": "RGB8 filmic-tonemapped PNG",
        "width": width,
        "height": height,
        "view_count": 2,
        "warmup_frames": warmup_frames,
        "measurement_frames": frame_count,
        "methods": methods,
        "comparisons": comparisons,
        "warnings": warnings,
    }
    (output_directory / "metrics.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    summary_rows = []
    for method_id, method in methods.items():
        performance = method["performance"]
        quality = method["quality"]
        summary_rows.append(
            {
                "method": method_id,
                "label": method["label"],
                "gpu_mean_ms": performance["gpu_ms"]["mean"],
                "gpu_median_ms": performance["gpu_ms"]["median"],
                "gpu_p95_ms": performance["gpu_ms"]["p95"],
                "stereo_pairs_per_second": performance["stereo_pairs_per_second"],
                "wskp_mean_ms": performance["wskp_ms"]["mean"],
                "pooled_psnr_db": quality["pooled_psnr_db"],
                "steady_state_psnr_db": quality["steady_state_psnr_db"],
                "final_frame_psnr_db": quality["final_frame_psnr_db"],
                "left_psnr_db": quality["per_eye"]["0"]["pooled_psnr_db"],
                "right_psnr_db": quality["per_eye"]["1"]["pooled_psnr_db"],
            }
        )
    write_csv(output_directory / "metrics.csv", summary_rows)
    write_csv(output_directory / "timing_frames.csv", timing_csv_rows)
    write_csv(output_directory / "psnr_frames.csv", quality_csv_rows)

    report = build_report(
        args.scene,
        model,
        width,
        height,
        frame_count,
        warmup_frames,
        next(
            (
                value["rng_seed"]
                for value in metadata.values()
                if "rng_seed" in value
            ),
            "unknown",
        ),
        reference_metadata.get("samples_per_pixel", "unknown"),
        reference_metadata.get("rng_seed", "unknown"),
        methods,
        comparisons,
        warnings,
    )
    (output_directory / "report.md").write_text(report, encoding="utf-8")
    print(report)
    print(f"Outputs: {output_directory}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except AnalysisError as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(2)
