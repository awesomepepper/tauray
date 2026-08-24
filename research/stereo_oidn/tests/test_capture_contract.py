from __future__ import annotations

from pathlib import Path

import pytest

from stereo_oidn.capture import (
    STAGE_SCHEMA,
    SYNCHRONOUS_AOVS,
    _validate_synchronous_stage,
)
from stereo_oidn.io import PipelineError


def stage_manifest() -> dict:
    files = {name: f"left/{name}/{name}_000004.exr" for name in SYNCHRONOUS_AOVS}
    files["surface_key"] = "left/surface_key/surface_key_000004.u32"
    return {
        "schema": STAGE_SCHEMA,
        "renderer": {
            "width": 19,
            "height": 17,
            "global_seed": 23,
            "stereo_reuse": False,
        },
        "capture": {"aovs": [{"name": name} for name in SYNCHRONOUS_AOVS]},
        "center_job": {"requested": True},
        "frames": [
            {
                "frame": 4,
                "cameras": {"left": {}, "right": {}},
                "files": {"left": dict(files), "right": dict(files)},
            }
        ],
    }


def test_synchronous_contract_accepts_shading_normal() -> None:
    _validate_synchronous_stage(
        stage_manifest(),
        path=Path("manifest.json"),
        algorithm="B",
        seed=23,
        width=19,
        height=17,
        frames=range(4, 5),
        center_requested=True,
    )


def test_synchronous_contract_rejects_ambiguous_normal_name() -> None:
    stage = stage_manifest()
    stage["capture"]["aovs"] = [
        {"name": "normal" if item["name"] == "shading_normal" else item["name"]}
        for item in stage["capture"]["aovs"]
    ]
    for eye in ("left", "right"):
        stage["frames"][0]["files"][eye]["normal"] = (
            stage["frames"][0]["files"][eye].pop("shading_normal")
        )
    with pytest.raises(PipelineError, match="AOV contract mismatch"):
        _validate_synchronous_stage(
            stage,
            path=Path("manifest.json"),
            algorithm="B",
            seed=23,
            width=19,
            height=17,
            frames=range(4, 5),
            center_requested=True,
        )


def test_synchronous_contract_rejects_wrong_reuse_cell() -> None:
    stage = stage_manifest()
    stage["renderer"]["stereo_reuse"] = True
    with pytest.raises(PipelineError, match="metadata does not match"):
        _validate_synchronous_stage(
            stage,
            path=Path("manifest.json"),
            algorithm="B",
            seed=23,
            width=19,
            height=17,
            frames=range(4, 5),
            center_requested=True,
        )
