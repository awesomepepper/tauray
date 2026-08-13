#!/usr/bin/env python3
"""Convert a Radiance/PBRT PFM image to a linear floating-point EXR.

Tauray can load EXR environment maps but does not load PFM files.  The glTF
research scenes keep PBRT infinite lights as metadata, so this conversion is
performed once before rendering the Living Room scene.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pyexr


class PFMError(RuntimeError):
    pass


def _read_header_line(stream) -> bytes:
    while True:
        line = stream.readline()
        if not line:
            raise PFMError("unexpected end of file while reading PFM header")
        stripped = line.strip()
        if stripped and not stripped.startswith(b"#"):
            return stripped


def read_pfm(path: Path) -> tuple[np.ndarray, float, str]:
    with path.open("rb") as stream:
        magic = _read_header_line(stream)
        if magic not in (b"PF", b"Pf"):
            raise PFMError(f"unsupported PFM magic {magic!r} in {path}")
        channels = 3 if magic == b"PF" else 1

        dimensions = _read_header_line(stream).split()
        if len(dimensions) != 2:
            raise PFMError(f"invalid PFM dimensions in {path}")
        try:
            width, height = (int(value) for value in dimensions)
        except ValueError as error:
            raise PFMError(f"invalid PFM dimensions in {path}") from error
        if width <= 0 or height <= 0:
            raise PFMError(f"non-positive PFM dimensions in {path}")

        try:
            scale = float(_read_header_line(stream))
        except ValueError as error:
            raise PFMError(f"invalid PFM scale in {path}") from error
        if scale == 0.0 or not np.isfinite(scale):
            raise PFMError(f"invalid PFM scale {scale} in {path}")

        endian = "<" if scale < 0.0 else ">"
        expected = width * height * channels
        pixels = np.fromfile(stream, dtype=f"{endian}f4", count=expected)
        if pixels.size != expected:
            raise PFMError(
                f"truncated PFM payload in {path}: got {pixels.size}, "
                f"expected {expected} floats"
            )
        if stream.read(1):
            raise PFMError(f"unexpected trailing bytes in {path}")

    image = pixels.reshape(height, width, channels)
    # PFM scanlines are stored bottom-to-top; EXR scanlines are top-to-bottom.
    image = np.flipud(image).astype(np.float32, copy=False)
    image *= abs(scale)
    if channels == 1:
        image = np.repeat(image, 3, axis=2)
    if not np.isfinite(image).all():
        raise PFMError(f"{path} contains NaN or infinite pixels")
    return np.ascontiguousarray(image), scale, endian


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="source .pfm path")
    parser.add_argument("output", type=Path, help="destination .exr path")
    parser.add_argument(
        "--metadata",
        type=Path,
        help="optional JSON file recording dimensions and value range",
    )
    args = parser.parse_args()

    if not args.input.is_file():
        parser.error(f"input does not exist: {args.input}")
    image, scale, endian = read_pfm(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pyexr.write(str(args.output), image)

    metadata = {
        "input": str(args.input.resolve()),
        "output": str(args.output.resolve()),
        "width": int(image.shape[1]),
        "height": int(image.shape[0]),
        "channels": int(image.shape[2]),
        "pfm_scale": scale,
        "pfm_endian": "little" if endian == "<" else "big",
        "minimum": float(image.min()),
        "maximum": float(image.max()),
        "mean": float(image.mean()),
    }
    if args.metadata:
        args.metadata.parent.mkdir(parents=True, exist_ok=True)
        args.metadata.write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
    print(json.dumps(metadata))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
