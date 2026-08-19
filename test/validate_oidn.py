#!/usr/bin/env python3
"""Validate deterministic OIDN CPU/CUDA ReSTIR RAW outputs."""

import argparse
import math
from pathlib import Path
import struct


def read_raw(prefix: str, frame: int, width: int, height: int):
    path = Path(f"{prefix}{frame}.raw")
    expected_bytes = width * height * 4 * 4
    data = path.read_bytes()
    if len(data) != expected_bytes:
        raise RuntimeError(
            f"{path}: expected {expected_bytes} bytes, got {len(data)}"
        )
    values = struct.unpack(f"<{width * height * 4}f", data)
    if not all(math.isfinite(value) for value in values):
        raise RuntimeError(f"{path}: contains NaN or Inf")
    return path, values


def rgb_differs(a, b, pixel: int, epsilon: float) -> bool:
    base = pixel * 4
    return any(abs(a[base + channel] - b[base + channel]) > epsilon
               for channel in range(3))


def validate(args):
    pixels = args.width * args.height
    total_changed = 0
    total_unchanged = 0
    largest_backend_delta = 0.0

    for frame in range(args.frames):
        reference_path, reference = read_raw(
            args.reference_prefix, frame, args.width, args.height
        )
        cpu_path, cpu = read_raw(
            args.cpu_prefix, frame, args.width, args.height
        )
        auto_path, auto = read_raw(
            args.auto_prefix, frame, args.width, args.height
        )

        alpha_changes = sum(
            reference[pixel * 4 + 3] != cpu[pixel * 4 + 3]
            for pixel in range(pixels)
        )
        auto_alpha_changes = sum(
            cpu[pixel * 4 + 3] != auto[pixel * 4 + 3]
            for pixel in range(pixels)
        )
        if alpha_changes or auto_alpha_changes:
            raise RuntimeError(
                f"frame {frame}: OIDN changed alpha "
                f"(cpu={alpha_changes}, auto={auto_alpha_changes})"
            )

        changed = sum(
            rgb_differs(reference, cpu, pixel, args.change_epsilon)
            for pixel in range(pixels)
        )
        unchanged = sum(
            all(reference[pixel * 4 + channel] ==
                cpu[pixel * 4 + channel] for channel in range(3))
            for pixel in range(pixels)
        )
        total_changed += changed
        total_unchanged += unchanged

        backend_deltas = [abs(a - b) for a, b in zip(cpu, auto)]
        max_backend_delta = max(backend_deltas)
        mean_backend_delta = sum(backend_deltas) / len(backend_deltas)
        largest_backend_delta = max(largest_backend_delta, max_backend_delta)
        if max_backend_delta > args.max_backend_delta:
            raise RuntimeError(
                f"frame {frame}: CPU/auto max delta {max_backend_delta:.8g} "
                f"exceeds {args.max_backend_delta:.8g}"
            )
        if mean_backend_delta > args.max_mean_backend_delta:
            raise RuntimeError(
                f"frame {frame}: CPU/auto mean delta "
                f"{mean_backend_delta:.8g} exceeds "
                f"{args.max_mean_backend_delta:.8g}"
            )

        print(
            f"frame={frame} reference={reference_path.name} "
            f"cpu={cpu_path.name} auto={auto_path.name} "
            f"changed_rgb={changed}/{pixels} unchanged_rgb={unchanged}/{pixels} "
            f"mean_cpu_auto_delta={mean_backend_delta:.8g} "
            f"max_cpu_auto_delta={max_backend_delta:.8g}"
        )

    if total_changed == 0:
        raise RuntimeError("OIDN output is identical to the undenoised reference")
    if total_unchanged == 0:
        raise RuntimeError(
            "OIDN changed every pixel; expected untouched background pixels"
        )

    print(
        f"validated {args.frames} frame(s); changed_rgb={total_changed}, "
        f"unchanged_background_candidates={total_unchanged}, "
        f"max_cpu_auto_delta={largest_backend_delta:.8g}"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference-prefix", required=True)
    parser.add_argument("--cpu-prefix", required=True)
    parser.add_argument("--auto-prefix", required=True)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--frames", type=int, required=True)
    parser.add_argument("--change-epsilon", type=float, default=1e-6)
    parser.add_argument("--max-backend-delta", type=float, default=0.03)
    parser.add_argument("--max-mean-backend-delta", type=float, default=0.001)
    args = parser.parse_args()
    validate(args)


if __name__ == "__main__":
    main()
