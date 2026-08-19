"""Validate a sequence of RGBA32F images written by Tauray."""

import argparse
import array
import math
from pathlib import Path


def validate(
    prefix: Path,
    width: int,
    height: int,
    frame_count: int,
    require_visible: bool,
    require_nonconstant: bool,
    tonemapped: bool,
) -> None:
    expected = [Path(f"{prefix}{frame}.raw") for frame in range(frame_count)]
    discovered = sorted(prefix.parent.glob(f"{prefix.name}*.raw"))
    if discovered != expected:
        raise RuntimeError(
            f"RAW sequence mismatch; expected={expected}, actual={discovered}"
        )

    expected_float_count = width * height * 4
    expected_size = expected_float_count * 4
    for path in expected:
        if path.stat().st_size != expected_size:
            raise RuntimeError(
                f"{path} has {path.stat().st_size} bytes; expected {expected_size}"
            )

        pixels = array.array("f")
        pixels.frombytes(path.read_bytes())
        rgb_min = math.inf
        rgb_max = -math.inf
        for index, value in enumerate(pixels):
            if not math.isfinite(value):
                pixel = index // 4
                raise RuntimeError(
                    f"{path} contains a non-finite value at "
                    f"({pixel % width}, {pixel // width}), channel {index % 4}"
                )
            if index % 4 != 3:
                rgb_min = min(rgb_min, value)
                rgb_max = max(rgb_max, value)

        if require_visible and rgb_max <= 1.0e-5:
            raise RuntimeError(f"{path} has no visible RGB value")
        if tonemapped and (rgb_min < -1.0e-4 or rgb_max > 1.0001):
            raise RuntimeError(
                f"{path} has out-of-range tonemapped RGB [{rgb_min}, {rgb_max}]"
            )
        if require_nonconstant and rgb_max - rgb_min < 1.0e-4:
            raise RuntimeError(f"{path} is effectively constant")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefix", required=True, type=Path)
    parser.add_argument("--width", required=True, type=int)
    parser.add_argument("--height", required=True, type=int)
    parser.add_argument("--frames", required=True, type=int)
    parser.add_argument("--require-visible", action="store_true")
    parser.add_argument("--require-nonconstant", action="store_true")
    parser.add_argument("--tonemapped", action="store_true")
    args = parser.parse_args()
    if args.width <= 0 or args.height <= 0 or args.frames <= 0:
        parser.error("width, height, and frames must be positive")
    validate(
        args.prefix,
        args.width,
        args.height,
        args.frames,
        args.require_visible,
        args.require_nonconstant,
        args.tonemapped,
    )


if __name__ == "__main__":
    main()
