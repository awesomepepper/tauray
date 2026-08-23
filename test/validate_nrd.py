"""Validate the finite, visible RGBA32F output of the NRD GPU smoke test."""

import argparse
import array
import math
from pathlib import Path


def validate(prefix: Path, width: int, height: int, frame_count: int) -> None:
    expected = [Path(f"{prefix}{frame}.raw") for frame in range(frame_count)]
    discovered = sorted(prefix.parent.glob(f"{prefix.name}*.raw"))
    if discovered != expected:
        raise RuntimeError(
            f"NRD RAW sequence mismatch; expected={expected}, actual={discovered}"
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
        for index, value in enumerate(pixels):
            if not math.isfinite(value):
                pixel = index // 4
                raise RuntimeError(
                    f"{path} contains a non-finite value at "
                    f"({pixel % width}, {pixel // width}), channel {index % 4}"
                )

        rgb = [value for index, value in enumerate(pixels) if index % 4 != 3]
        if min(rgb) < -1.0e-4 or max(rgb) > 1.0001:
            raise RuntimeError(
                f"{path} has out-of-range tonemapped RGB [{min(rgb)}, {max(rgb)}]"
            )
        if max(rgb) - min(rgb) < 1.0e-4:
            raise RuntimeError(f"{path} is effectively constant")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefix", required=True, type=Path)
    parser.add_argument("--width", required=True, type=int)
    parser.add_argument("--height", required=True, type=int)
    parser.add_argument("--frames", required=True, type=int)
    args = parser.parse_args()
    validate(args.prefix, args.width, args.height, args.frames)


if __name__ == "__main__":
    main()
