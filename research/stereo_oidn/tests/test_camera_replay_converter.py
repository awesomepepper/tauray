from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest


REPO = Path(__file__).resolve().parents[3]
CONVERTER_PATH = REPO / "tools" / "openxr_camera_logs_to_stereo_replay.py"
SPEC = importlib.util.spec_from_file_location(
    "openxr_camera_logs_to_stereo_replay", CONVERTER_PATH
)
assert SPEC is not None and SPEC.loader is not None
converter = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(converter)


def _matrix(diagonal: float) -> list[float]:
    return [
        diagonal, 0.0, 0.0, 0.0,
        0.0, diagonal + 0.1, 0.0, 0.0,
        0.02, -0.01, -1.001, -1.0,
        0.0, 0.0, -0.1001, 0.0,
    ]


def _view(x: float) -> list[float]:
    return [
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        x, 0.0, 0.0, 1.0,
    ]


def _write_log(path: Path, eye: float, *, per_frame_projection: bool) -> None:
    root_projection = _matrix(1.6 + eye)
    frames = []
    for index, delta in enumerate((0.0, 1.0 / 90.0)):
        frame = {"delta": delta, "view": _view(eye + index * 0.01)}
        if per_frame_projection:
            frame["projection"] = _matrix(1.6 + eye + index * 0.05)
        frames.append(frame)
    path.write_text(
        json.dumps({"projection": root_projection, "frames": frames}),
        encoding="utf-8",
    )


def test_converter_preserves_per_eye_per_frame_projection_and_time(
    tmp_path: Path,
) -> None:
    left = tmp_path / "trace0.json"
    right = tmp_path / "trace1.json"
    _write_log(left, -0.03, per_frame_projection=True)
    _write_log(right, 0.04, per_frame_projection=True)

    replay = converter.convert_logs(
        left,
        right,
        rig_id="headset-calibration-7",
        trajectory_id="walk-001",
    )

    assert replay["schema"] == converter.SCHEMA
    assert len(replay["frames"]) == 2
    assert replay["frames"][0]["scene_time_seconds"] == pytest.approx(0.0)
    assert replay["frames"][1]["scene_time_seconds"] == pytest.approx(1.0 / 90.0)
    assert replay["frames"][1]["left"]["projection"] == pytest.approx(
        _matrix(1.62)
    )
    assert replay["frames"][1]["right"]["projection"] == pytest.approx(
        _matrix(1.69)
    )
    assert replay["frames"][1]["id"] == "walk-001:000001"


def test_converter_accepts_fixed_projection_legacy_logs_and_checks_pairing(
    tmp_path: Path,
) -> None:
    left = tmp_path / "trace0.json"
    right = tmp_path / "trace1.json"
    _write_log(left, -0.03, per_frame_projection=False)
    _write_log(right, 0.04, per_frame_projection=False)
    replay = converter.convert_logs(
        left,
        right,
        rig_id="rig",
        trajectory_id="static",
        include_scene_time=False,
    )
    assert "scene_time_seconds" not in replay["frames"][0]
    assert replay["frames"][1]["left"]["projection"] == _matrix(1.57)

    right_value = json.loads(right.read_text(encoding="utf-8"))
    right_value["frames"][1]["delta"] = 0.1
    right.write_text(json.dumps(right_value), encoding="utf-8")
    with pytest.raises(converter.ConversionError, match="deltas differ"):
        converter.convert_logs(
            left,
            right,
            rig_id="rig",
            trajectory_id="broken",
        )
