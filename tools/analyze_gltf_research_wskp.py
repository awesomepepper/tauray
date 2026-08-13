#!/usr/bin/env python3
"""Create comparisons and metrics for the glTF ReSTIR + WSKP experiment."""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from skimage.metrics import structural_similarity


FRAME_RE = re.compile(r"^FRAME\s+(\d+):\s*$")
DEVICE_RE = re.compile(r"^DEVICE\s+\d+:\s+([0-9eE+.-]+)\s+ms\s*$")
STAGE_RE = re.compile(r"^\[(.+)\]\s+([0-9eE+.-]+)\s+ms\s*$")


def load_rgb(path: Path) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(path)
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0


def quality(estimate: np.ndarray, reference: np.ndarray) -> dict[str, object]:
    if estimate.shape != reference.shape:
        raise ValueError(
            f"image shape mismatch: {estimate.shape} versus {reference.shape}"
        )
    error = estimate - reference
    mse = float(np.mean(np.square(error), dtype=np.float64))
    mae = float(np.mean(np.abs(error), dtype=np.float64))
    psnr = math.inf if mse == 0.0 else 10.0 * math.log10(1.0 / mse)
    reference_mean = np.mean(reference, axis=(0, 1), dtype=np.float64)
    estimate_mean = np.mean(estimate, axis=(0, 1), dtype=np.float64)
    relative_bias = np.divide(
        estimate_mean - reference_mean,
        np.maximum(reference_mean, 1.0 / 255.0),
    )
    return {
        "mse": mse,
        "mae": mae,
        "psnr_db": psnr,
        "ssim": float(
            structural_similarity(
                reference,
                estimate,
                data_range=1.0,
                channel_axis=2,
            )
        ),
        "mean_rgb": estimate_mean.tolist(),
        "reference_mean_rgb": reference_mean.tolist(),
        "relative_mean_bias_rgb": relative_bias.tolist(),
    }


def parse_timing(path: Path, warmup_frames: int) -> dict[str, object]:
    if not path.is_file():
        return {}
    frames: dict[int, dict[str, object]] = {}
    current: int | None = None
    section: str | None = None
    for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        match = FRAME_RE.match(line)
        if match:
            current = int(match.group(1))
            frames.setdefault(current, {"devices": [], "stages": {}})
            section = None
            continue
        match = DEVICE_RE.match(line)
        if match and current is not None:
            frames[current]["devices"].append(float(match.group(1)))
            section = "device"
            continue
        match = STAGE_RE.match(line)
        if match and current is not None and section == "device":
            stages = frames[current]["stages"]
            stages[match.group(1)] = stages.get(match.group(1), 0.0) + float(
                match.group(2)
            )

    selected = [
        data
        for frame, data in sorted(frames.items())
        if frame >= warmup_frames and data["devices"]
    ]
    if not selected:
        return {}
    gpu = [max(data["devices"]) for data in selected]
    wskp = [
        sum(
            value
            for name, value in data["stages"].items()
            if name.lower().startswith("wskp (")
        )
        for data in selected
    ]
    return {
        "frames": len(selected),
        "gpu_ms_mean": statistics.fmean(gpu),
        "gpu_ms_median": statistics.median(gpu),
        "gpu_ms_min": min(gpu),
        "gpu_ms_max": max(gpu),
        "wskp_ms_mean": statistics.fmean(wskp),
    }


def font(size: int) -> ImageFont.ImageFont:
    candidates = (
        Path("C:/Windows/Fonts/segoeui.ttf"),
        Path("C:/Windows/Fonts/arial.ttf"),
    )
    for path in candidates:
        if path.is_file():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def make_comparison(
    images: list[tuple[str, Path]], output: Path, expected_size: tuple[int, int]
) -> None:
    loaded: list[tuple[str, Image.Image]] = []
    for label, path in images:
        image = Image.open(path).convert("RGB")
        if image.size != expected_size:
            raise ValueError(
                f"{path} is {image.size[0]}x{image.size[1]}, expected "
                f"{expected_size[0]}x{expected_size[1]}"
            )
        loaded.append((label, image))

    header = 54
    canvas = Image.new("RGB", (expected_size[0] * len(loaded), expected_size[1] + header))
    draw = ImageDraw.Draw(canvas)
    label_font = font(26)
    for index, (label, image) in enumerate(loaded):
        x = index * expected_size[0]
        canvas.paste(image, (x, header))
        draw.rectangle((x, 0, x + expected_size[0], header), fill=(22, 22, 22))
        draw.text((x + 18, 11), label, fill=(245, 245, 245), font=label_font)
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output, compress_level=4)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    args = parser.parse_args()

    run_directory = args.run_directory.resolve()
    metadata_path = run_directory / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8-sig"))
    width = int(metadata["width"])
    height = int(metadata["height"])
    frame_count = int(metadata["frames"])
    warmup_frames = int(metadata["warmup_frames"])
    final_frame = frame_count - 1

    result: dict[str, object] = {
        "run_directory": str(run_directory),
        "resolution": [width, height],
        "evaluated_frame": final_frame,
        "scenes": {},
    }
    for scene in metadata["scenes"]:
        scene_name = scene["name"]
        directory = run_directory / scene_name
        native_path = directory / "native" / f"frame_{final_frame}.png"
        denoised_path = directory / "denoised" / f"frame_{final_frame}.png"
        reference_path = directory / "reference" / "frame_0.png"
        native = load_rgb(native_path)
        denoised = load_rgb(denoised_path)
        reference = load_rgb(reference_path)
        comparison_path = directory / f"comparison_frame_{final_frame}.png"
        make_comparison(
            [
                ("ReSTIR PT 1 spp (native)", native_path),
                ("WSKP Vulkan (temporal off)", denoised_path),
                (f"Path Tracer {metadata['reference_spp']} spp", reference_path),
            ],
            comparison_path,
            (width, height),
        )
        result["scenes"][scene_name] = {
            "native": quality(native, reference),
            "denoised": quality(denoised, reference),
            "native_timing": parse_timing(
                directory / "native" / "timing.log", warmup_frames
            ),
            "denoised_timing": parse_timing(
                directory / "denoised" / "timing.log", warmup_frames
            ),
            "native_image": str(native_path),
            "denoised_image": str(denoised_path),
            "reference_image": str(reference_path),
            "comparison_image": str(comparison_path),
        }

    output_path = run_directory / "summary.json"
    output_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
