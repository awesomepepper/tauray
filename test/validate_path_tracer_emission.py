#!/usr/bin/env python3
"""Verify that a camera-visible area light enters Path Tracer beauty once."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import numpy as np
import pyexr


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tauray-root", type=Path,
        default=Path(__file__).resolve().parents[1]
    )
    parser.add_argument("--executable", type=Path, default=None)
    parser.add_argument(
        "--output", type=Path,
        default=Path("tmp/path-tracer-emission-regression")
    )
    args = parser.parse_args()

    root = args.tauray_root.resolve()
    executable = (
        args.executable or root / "build/Release/tauray.exe"
    ).resolve()
    output = args.output
    if not output.is_absolute():
        output = (root / output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    prefix = output / "beauty"
    command = [
        str(executable),
        "--renderer=path-tracer",
        "--samples-per-pixel=1",
        "--samples-per-pass=1",
        "--accumulation=off",
        "--sampler=uniform-random",
        "--multiple-importance-sampling=power",
        "--max-ray-depth=8",
        "--indirect-clamping=0",
        "--tonemap=linear",
        "--filetype=exr",
        "--format=rgb32",
        "--frames=1",
        "--width=64",
        "--height=64",
        "--rng-seed=1901",
        "--force-double-sided=on",
        f"--headless={prefix}",
        str(root / "test/pbrt/strict_irradiance_emissive.pbrt"),
    ]
    subprocess.run(command, cwd=root, check=True)

    image = np.asarray(
        pyexr.read(str(Path(f"{prefix}0.exr"))), dtype=np.float32
    )[:, :, :3]
    mask = np.max(image, axis=2) > 0.0
    expected = np.asarray([8.0, 4.0, 2.0], dtype=np.float32)
    if not np.any(mask):
        raise SystemExit("The regression scene did not produce visible emission.")
    values = image[mask]
    mean = np.mean(values, axis=0)
    maximum_error = float(np.max(np.abs(values - expected)))
    print(
        f"coverage={float(np.mean(mask)):.8f} "
        f"mean={mean.tolist()} max_error={maximum_error:.9g}"
    )
    if maximum_error > 1e-5:
        raise SystemExit(
            "Camera-visible emission must equal L=[8,4,2] exactly once."
        )


if __name__ == "__main__":
    main()
