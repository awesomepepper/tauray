#!/usr/bin/env python3
"""Merge Tauray per-eye camera logs into a tracked stereo replay.

Run Tauray with an OpenXR display and ``--camera-log=<prefix>`` first. A
stereo session writes ``<prefix>0.json`` and ``<prefix>1.json`` in OpenXR's
left/right view order. New logs carry the exact projection in every frame;
older logs with only a root projection remain accepted when the FOV is fixed.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence


SCHEMA = "tauray.stereo-camera-replay.v1"
MATRIX_LAYOUT = "glm_column_major_flattened"
CLIP_SPACE = "vulkan_ndc_xy_minus1_1_z_0_1"


class ConversionError(RuntimeError):
    pass


def _matrix(value: object, field: str) -> list[float]:
    if not isinstance(value, list) or len(value) != 16:
        raise ConversionError(f"{field} must contain 16 numbers")
    result: list[float] = []
    for index, element in enumerate(value):
        if not isinstance(element, (int, float)) or isinstance(element, bool):
            raise ConversionError(f"{field}[{index}] is not a number")
        number = float(element)
        if not math.isfinite(number):
            raise ConversionError(f"{field}[{index}] is not finite")
        result.append(number)
    return result


def _load_log(path: str | Path) -> tuple[Path, Mapping[str, Any]]:
    source = Path(path).resolve()
    try:
        value = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ConversionError(f"cannot read camera log {source}: {error}") from error
    if not isinstance(value, Mapping):
        raise ConversionError(f"camera log root must be an object: {source}")
    frames = value.get("frames")
    if not isinstance(frames, list) or not frames:
        raise ConversionError(f"camera log has no frames: {source}")
    return source, value


def _projection(log: Mapping[str, Any], frame: Mapping[str, Any], field: str) -> list[float]:
    value = frame.get("projection", log.get("projection"))
    return _matrix(value, f"{field}.projection")


def convert_logs(
    left_path: str | Path,
    right_path: str | Path,
    *,
    rig_id: str,
    trajectory_id: str,
    center_path: str | Path | None = None,
    include_scene_time: bool = True,
) -> dict[str, Any]:
    if not rig_id.strip() or not trajectory_id.strip():
        raise ConversionError("rig_id and trajectory_id must be non-empty")
    left_source, left = _load_log(left_path)
    right_source, right = _load_log(right_path)
    center_record = _load_log(center_path) if center_path is not None else None
    logs: list[tuple[Path, Mapping[str, Any]]] = [
        (left_source, left),
        (right_source, right),
    ]
    if center_record is not None:
        logs.append(center_record)

    counts = [len(log["frames"]) for _, log in logs]
    if len(set(counts)) != 1:
        raise ConversionError(f"camera log frame counts differ: {counts}")

    output: dict[str, Any] = {
        "schema": SCHEMA,
        "matrix_layout": MATRIX_LAYOUT,
        "clip_space": CLIP_SPACE,
        "rig_id": rig_id,
        "trajectory_id": trajectory_id,
        "source_logs": [str(path) for path, _ in logs],
        "frames": [],
    }
    elapsed = 0.0
    for index in range(counts[0]):
        source_frames: list[Mapping[str, Any]] = []
        deltas: list[float] = []
        for path, log in logs:
            frame = log["frames"][index]
            if not isinstance(frame, Mapping):
                raise ConversionError(f"{path}.frames[{index}] must be an object")
            delta = frame.get("delta")
            if not isinstance(delta, (int, float)) or isinstance(delta, bool):
                raise ConversionError(f"{path}.frames[{index}].delta must be a number")
            delta = float(delta)
            if not math.isfinite(delta) or delta < 0.0:
                raise ConversionError(
                    f"{path}.frames[{index}].delta must be finite and non-negative"
                )
            source_frames.append(frame)
            deltas.append(delta)
        if max(deltas) - min(deltas) > 1e-6:
            raise ConversionError(
                f"camera log deltas differ at frame {index}: {deltas}"
            )
        elapsed += sum(deltas[:2]) * 0.5

        def view(which: int) -> dict[str, list[float]]:
            path, log = logs[which]
            frame = source_frames[which]
            return {
                "projection": _projection(
                    log, frame, f"{path}.frames[{index}]"
                ),
                "view": _matrix(
                    frame.get("view"), f"{path}.frames[{index}].view"
                ),
            }

        result_frame: dict[str, Any] = {
            "id": f"{trajectory_id}:{index:06d}",
            "left": view(0),
            "right": view(1),
        }
        if include_scene_time:
            result_frame["scene_time_seconds"] = elapsed
        if center_record is not None:
            result_frame["center"] = view(2)
        output["frames"].append(result_frame)
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--left", required=True, help="OpenXR left-eye camera log")
    parser.add_argument("--right", required=True, help="OpenXR right-eye camera log")
    parser.add_argument("--center", help="optional explicit virtual-center camera log")
    parser.add_argument("--output", required=True, help="output stereo replay JSON")
    parser.add_argument("--rig-id", required=True, help="headset/calibration identifier")
    parser.add_argument("--trajectory-id", required=True, help="recording identifier")
    parser.add_argument(
        "--omit-scene-time",
        action="store_true",
        help="omit accumulated time for a static-scene/D1 trace",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        replay = convert_logs(
            args.left,
            args.right,
            rig_id=args.rig_id,
            trajectory_id=args.trajectory_id,
            center_path=args.center,
            include_scene_time=not args.omit_scene_time,
        )
        output = Path(args.output).resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(replay, indent=2) + "\n", encoding="utf-8")
    except ConversionError as error:
        raise SystemExit(str(error)) from error
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
