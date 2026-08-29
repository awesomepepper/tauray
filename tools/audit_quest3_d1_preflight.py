#!/usr/bin/env python3
"""Audit Quest3-resolution D1-small preflight references and contact sheets."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
import zlib
from pathlib import Path
from typing import Any

import numpy as np


FONT = {
    "p": ("110", "101", "110", "100", "100"),
    "0": ("111", "101", "101", "101", "111"),
    "1": ("010", "110", "010", "010", "111"),
    "2": ("110", "001", "010", "100", "111"),
    "3": ("110", "001", "010", "001", "110"),
    "4": ("101", "101", "111", "001", "001"),
    "5": ("111", "100", "110", "001", "110"),
    "6": ("011", "100", "111", "101", "111"),
    "7": ("111", "001", "010", "010", "010"),
    "8": ("111", "101", "111", "101", "111"),
    "9": ("111", "101", "111", "001", "110"),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def read_raw(path: Path, width: int, height: int) -> np.ndarray:
    values = np.fromfile(path, dtype="<f4")
    if values.size != width * height * 4:
        raise RuntimeError(f"RAW size mismatch: {path}")
    return values.reshape(height, width, 4)[..., :3].copy()


def luminance(rgb: np.ndarray) -> np.ndarray:
    return (
        0.2126 * rgb[..., 0]
        + 0.7152 * rgb[..., 1]
        + 0.0722 * rgb[..., 2]
    )


def image_statistics(rgb: np.ndarray) -> dict[str, Any]:
    values = luminance(rgb)
    finite = bool(np.all(np.isfinite(rgb)))
    finite_values = values[np.isfinite(values)]
    positive = finite_values[finite_values > 1.0e-6]
    positive_fraction = float(positive.size / values.size)
    percentiles = (
        [float(value) for value in np.quantile(positive, (0.001, 0.5, 0.999))]
        if positive.size else [0.0, 0.0, 0.0]
    )
    return {
        "finite": finite,
        "positive_pixel_fraction": positive_fraction,
        "luminance_p001_p50_p999": percentiles,
        "passed": (
            finite
            and positive_fraction >= 0.05
            and percentiles[2] > 1.0e-5
            and all(math.isfinite(value) for value in percentiles)
        ),
    }


def tonemap(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    pair = np.concatenate((left, right), axis=1)
    values = luminance(pair)
    positive = values[np.isfinite(values) & (values > 0)]
    middle = float(np.median(positive)) if positive.size else 1.0
    exposure = 0.18 / max(middle, 1.0e-6)
    mapped = np.maximum(pair * exposure, 0.0)
    mapped = mapped / (1.0 + mapped)
    mapped = np.power(np.clip(mapped, 0.0, 1.0), 1.0 / 2.2)
    return np.round(mapped * 255.0).astype(np.uint8)


def draw_label(image: np.ndarray, text: str, x: int, y: int) -> None:
    image[y : y + 9, x : x + len(text) * 5 + 2] = 0
    cursor = x + 1
    for character in text:
        for row, bits in enumerate(FONT[character]):
            for column, bit in enumerate(bits):
                if bit == "1":
                    image[
                        y + 1 + row,
                        cursor + column,
                    ] = 255
        cursor += 5


def png_chunk(kind: bytes, data: bytes) -> bytes:
    return (
        struct.pack(">I", len(data))
        + kind
        + data
        + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
    )


def save_png(path: Path, image: np.ndarray) -> None:
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("PNG output must be HxWx3 uint8")
    height, width, _channels = image.shape
    scanlines = b"".join(
        b"\0" + np.ascontiguousarray(row).tobytes() for row in image
    )
    payload = (
        b"\x89PNG\r\n\x1a\n"
        + png_chunk(
            b"IHDR",
            struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0),
        )
        + png_chunk(b"IDAT", zlib.compress(scanlines, 6))
        + png_chunk(b"IEND", b"")
    )
    path.write_bytes(payload)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--experiment-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    profile_path = args.profile.resolve()
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    width, height = int(profile["width"]), int(profile["height"])
    frame = int(profile["warmup_frames"])
    experiment = args.experiment_root.resolve()
    destination = args.output_root.resolve()
    records: list[dict[str, Any]] = []
    tiles_by_scene: dict[str, list[tuple[str, np.ndarray]]] = {}
    for scene in profile["scenes"]:
        name = str(scene["name"])
        family = str(scene.get("scene_family", name))
        prepared = experiment / "prepared" / name
        pairs = []
        for split in range(2):
            directory = prepared / f"reference-{split}" / f"frame_{frame:06d}"
            pairs.append(
                [read_raw(directory / f"eye_{eye}_0.raw", width, height)
                 for eye in range(2)]
            )
        eyes = [0.5 * (pairs[0][eye] + pairs[1][eye]) for eye in range(2)]
        joined = np.concatenate(eyes, axis=1)
        joined_statistics = image_statistics(joined)
        eye_statistics = [image_statistics(eye) for eye in eyes]
        eye_positive = [
            float(statistics["positive_pixel_fraction"])
            for statistics in eye_statistics
        ]
        eye_positive_ratio = max(eye_positive) / max(min(eye_positive), 1.0e-12)
        passed = (
            bool(joined_statistics["passed"])
            and all(bool(statistics["passed"]) for statistics in eye_statistics)
            and eye_positive_ratio <= 3.0
        )
        records.append(
            {
                "capture_scene": name,
                "scene_family": family,
                "split": scene.get("split"),
                "pose_id": scene.get("pose_id"),
                "pose_index": scene.get("pose_index"),
                "finite": joined_statistics["finite"],
                "positive_pixel_fraction": joined_statistics[
                    "positive_pixel_fraction"
                ],
                "luminance_p001_p50_p999": joined_statistics[
                    "luminance_p001_p50_p999"
                ],
                "eyes": eye_statistics,
                "eye_positive_fraction_ratio": eye_positive_ratio,
                "passed": passed,
            }
        )
        tiles_by_scene.setdefault(family, []).append(
            (str(scene.get("pose_id", name)), tonemap(*eyes))
        )

    contact_root = destination / "reference_contacts"
    contact_root.mkdir(parents=True, exist_ok=True)
    contacts: list[dict[str, Any]] = []
    for family, tiles in sorted(tiles_by_scene.items()):
        if len(tiles) != 16:
            raise RuntimeError(f"{family} has {len(tiles)} poses, expected 16")
        cell_width, cell_height = width * 2, height
        sheet = np.zeros((cell_height * 4, cell_width * 4, 3), np.uint8)
        for index, (pose_id, tile) in enumerate(tiles):
            x, y = (index % 4) * cell_width, (index // 4) * cell_height
            sheet[y : y + cell_height, x : x + cell_width] = tile
            draw_label(sheet, pose_id, x, y)
        output = contact_root / f"{family}.png"
        save_png(output, sheet)
        contacts.append(
            {
                "scene_family": family,
                "path": str(output),
                "bytes": output.stat().st_size,
                "sha256": sha256(output),
            }
        )
    result = {
        "schema": "tauray.stereo-oidn.quest3-d1-preflight-audit.v1",
        "profile": {
            "path": str(profile_path),
            "sha256": sha256(profile_path),
        },
        "dimensions": [width, height],
        "state_count": len(records),
        "passed_count": sum(bool(record["passed"]) for record in records),
        "failed_count": sum(not bool(record["passed"]) for record in records),
        "status": "pass" if all(record["passed"] for record in records) else "fail",
        "states": records,
        "contact_sheets": contacts,
    }
    output_path = destination / "preflight_reference_audit.json"
    write_json(output_path, result)
    print(output_path)


if __name__ == "__main__":
    main()
