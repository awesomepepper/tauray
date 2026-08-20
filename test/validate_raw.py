"""Validate and compare RGBA32F image sequences written by Tauray."""

import argparse
import array
import math
from pathlib import Path
from typing import List, Optional


def validate(
    prefix: Path,
    width: int,
    height: int,
    frame_count: int,
    require_visible: bool,
    require_nonconstant: bool,
    tonemapped: bool,
) -> List[array.array]:
    expected = [Path(f"{prefix}{frame}.raw") for frame in range(frame_count)]
    discovered = sorted(prefix.parent.glob(f"{prefix.name}*.raw"))
    if discovered != expected:
        raise RuntimeError(
            f"RAW sequence mismatch; expected={expected}, actual={discovered}"
        )

    expected_float_count = width * height * 4
    expected_size = expected_float_count * 4
    images = []
    for path in expected:
        if path.stat().st_size != expected_size:
            raise RuntimeError(
                f"{path} has {path.stat().st_size} bytes; expected {expected_size}"
            )

        pixels = array.array("f")
        pixels.frombytes(path.read_bytes())
        images.append(pixels)
        rgb_min = [math.inf, math.inf, math.inf]
        rgb_max = [-math.inf, -math.inf, -math.inf]
        for index, value in enumerate(pixels):
            if not math.isfinite(value):
                pixel = index // 4
                raise RuntimeError(
                    f"{path} contains a non-finite value at "
                    f"({pixel % width}, {pixel // width}), channel {index % 4}"
                )
            channel = index % 4
            if channel != 3:
                rgb_min[channel] = min(rgb_min[channel], value)
                rgb_max[channel] = max(rgb_max[channel], value)

        value_min = min(rgb_min)
        value_max = max(rgb_max)
        if require_visible and value_max <= 1.0e-5:
            raise RuntimeError(f"{path} has no visible RGB value")
        if tonemapped and (value_min < -1.0e-4 or value_max > 1.0001):
            raise RuntimeError(
                f"{path} has out-of-range tonemapped RGB "
                f"[{value_min}, {value_max}]"
            )
        spatial_range = max(
            rgb_max[channel] - rgb_min[channel] for channel in range(3)
        )
        if require_nonconstant and spatial_range < 1.0e-4:
            raise RuntimeError(f"{path} is effectively constant")

    return images


def compare_active_pixels(
    images: List[array.array],
    references: List[array.array],
    active_threshold: float,
    min_active_fraction: float,
    match_tolerance: float,
    min_match_fraction: Optional[float],
    max_match_fraction: Optional[float],
) -> None:
    """Compare RGB only where the image under test has a visible contribution.

    This deliberately measures a relation between two renders produced on the
    same device instead of comparing either render with a device-specific hash.
    """
    for frame, (pixels, reference) in enumerate(zip(images, references)):
        active_pixels = 0
        matching_pixels = 0
        for pixel in range(len(pixels) // 4):
            offset = pixel * 4
            rgb = pixels[offset : offset + 3]
            if max(abs(value) for value in rgb) <= active_threshold:
                continue
            active_pixels += 1
            if all(
                abs(rgb[channel] - reference[offset + channel])
                <= match_tolerance
                for channel in range(3)
            ):
                matching_pixels += 1

        active_fraction = active_pixels / (len(pixels) // 4)
        if active_pixels == 0:
            raise RuntimeError(f"frame {frame} has no active RGB pixels to compare")
        if active_fraction < min_active_fraction:
            raise RuntimeError(
                f"frame {frame} active-pixel fraction {active_fraction:.6f} "
                f"is below {min_active_fraction:.6f}"
            )
        match_fraction = matching_pixels / active_pixels
        print(
            f"frame {frame}: {matching_pixels}/{active_pixels} active pixels "
            f"match the reference ({match_fraction:.6f})"
        )
        if min_match_fraction is not None and match_fraction < min_match_fraction:
            raise RuntimeError(
                f"frame {frame} active-pixel match fraction {match_fraction:.6f} "
                f"is below {min_match_fraction:.6f}"
            )
        if max_match_fraction is not None and match_fraction > max_match_fraction:
            raise RuntimeError(
                f"frame {frame} active-pixel match fraction {match_fraction:.6f} "
                f"is above {max_match_fraction:.6f}"
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefix", required=True, type=Path)
    parser.add_argument("--width", required=True, type=int)
    parser.add_argument("--height", required=True, type=int)
    parser.add_argument("--frames", required=True, type=int)
    parser.add_argument("--require-visible", action="store_true")
    parser.add_argument("--require-nonconstant", action="store_true")
    parser.add_argument("--tonemapped", action="store_true")
    parser.add_argument("--reference-prefix", type=Path)
    parser.add_argument("--active-threshold", type=float, default=1.0e-5)
    parser.add_argument("--min-active-fraction", type=float, default=0.0)
    parser.add_argument("--match-tolerance", type=float, default=1.0e-5)
    parser.add_argument("--min-active-match-fraction", type=float)
    parser.add_argument("--max-active-match-fraction", type=float)
    args = parser.parse_args()
    if args.width <= 0 or args.height <= 0 or args.frames <= 0:
        parser.error("width, height, and frames must be positive")
    if args.active_threshold < 0 or args.match_tolerance < 0:
        parser.error("comparison thresholds must be non-negative")
    for value in (
        args.min_active_fraction,
        args.min_active_match_fraction,
        args.max_active_match_fraction,
    ):
        if value is not None and not 0.0 <= value <= 1.0:
            parser.error("fractions must be in [0, 1]")
    comparison_requested = (
        args.min_active_match_fraction is not None
        or args.max_active_match_fraction is not None
    )
    if args.min_active_fraction > 0.0 and args.reference_prefix is None:
        parser.error("--min-active-fraction requires --reference-prefix")
    if comparison_requested != (args.reference_prefix is not None):
        parser.error(
            "--reference-prefix and at least one active match fraction "
            "must be specified together"
        )

    images = validate(
        args.prefix,
        args.width,
        args.height,
        args.frames,
        args.require_visible,
        args.require_nonconstant,
        args.tonemapped,
    )
    if args.reference_prefix is not None:
        references = validate(
            args.reference_prefix,
            args.width,
            args.height,
            args.frames,
            args.require_visible,
            args.require_nonconstant,
            args.tonemapped,
        )
        compare_active_pixels(
            images,
            references,
            args.active_threshold,
            args.min_active_fraction,
            args.match_tolerance,
            args.min_active_match_fraction,
            args.max_active_match_fraction,
        )


if __name__ == "__main__":
    main()
