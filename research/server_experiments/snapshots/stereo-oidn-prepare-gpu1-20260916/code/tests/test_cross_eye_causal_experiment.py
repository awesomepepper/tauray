from __future__ import annotations

import importlib.util
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from stereo_oidn.geometry import GeometryBundle


REPO = Path(__file__).resolve().parents[3]
TOOLS = REPO / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))


def _load(name: str, path: Path):
    specification = importlib.util.spec_from_file_location(name, path)
    assert specification and specification.loader
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


runner = _load(
    "cross_eye_causal_runner",
    TOOLS / "run_stereo_oidn_cross_eye_causal.py",
)
reporter = _load(
    "cross_eye_causal_reporter",
    TOOLS / "report_stereo_oidn_cross_eye_causal.py",
)


def test_causal_training_profiles_are_model_specific_and_paired() -> None:
    full = runner.causal_modes(
        "decision-adapter-h4-centered-h8-h16-splat", "full-stereo"
    )
    control = runner.causal_modes(
        "decision-adapter-h4-centered-h8-h16-splat", "target-only-control"
    )
    assert full == {
        "decision": "stereo",
        "adapter": "stereo",
        "centered": "stereo",
    }
    assert control == {
        "decision": "target-only",
        "adapter": "target-only",
        "centered": "target-only",
    }
    assert runner.causal_modes("decision", "target-only-control") == {
        "decision": "target-only"
    }


def test_causal_dataset_always_loads_metric_geometry() -> None:
    for model_id in reporter.SEVEN_MODELS:
        fields = reporter.causal_geometry_fields(model_id)
        assert reporter.METRIC_GEOMETRY_FIELDS <= fields
        assert reporter.MODEL_GEOMETRY_FIELDS[model_id] <= fields


def test_hierarchical_bootstrap_and_holm_are_deterministic() -> None:
    values = np.ones((3, 3, 4), dtype=np.float64) * 0.25
    first = reporter.bootstrap_hierarchical(values, replicates=200, seed=17)
    second = reporter.bootstrap_hierarchical(values, replicates=200, seed=17)
    assert first == second
    assert first["estimate"] == pytest.approx(0.25)
    assert first["ci95_low"] == pytest.approx(0.25)
    adjusted = reporter.holm_adjust({"A": 0.01, "B": 0.03, "C": 0.20})
    assert adjusted == {"A": pytest.approx(0.03), "B": pytest.approx(0.06), "C": pytest.approx(0.20)}


def test_wrong_geometry_replaces_only_cross_eye_routing_fields() -> None:
    current = GeometryBundle.identity(1, 16, 16)
    donor = GeometryBundle.identity(1, 16, 16)
    donor.target_to_source_grid = donor.target_to_source_grid + 0.25
    donor.eye_to_center_splat = donor.eye_to_center_splat - 0.25
    donor.center_to_eye_grid = donor.center_to_eye_grid + 0.10
    current.depth.fill_(7.0)
    current.stereo_safe_mask = torch.ones(1, 2, 1, 16, 16)
    current.risk_mask = torch.zeros_like(current.stereo_safe_mask)
    changed = reporter.altered_geometry(
        current,
        donor,
        "decision-adapter-h4-centered-h8-h16-splat",
    )
    assert torch.equal(changed.target_to_source_grid, donor.target_to_source_grid)
    assert torch.equal(changed.eye_to_center_splat, donor.eye_to_center_splat)
    assert torch.equal(changed.center_to_eye_grid, donor.center_to_eye_grid)
    assert torch.equal(changed.depth, current.depth)
    assert torch.equal(changed.stereo_safe_mask, current.stereo_safe_mask)
    assert torch.equal(changed.risk_mask, current.risk_mask)


def test_output_delta_reports_relative_dependence() -> None:
    baseline = np.ones((3, 4, 4), np.float32) * 2.0
    changed = baseline + 0.5
    metrics = reporter.output_delta_metrics(changed, baseline)
    assert metrics["output_mean_abs"] == pytest.approx(0.5)
    assert metrics["output_rmse"] == pytest.approx(0.5)
    assert metrics["output_relative_rmse"] == pytest.approx(0.25)


def test_factorial_effects_use_canonical_abc_branch_labels() -> None:
    rows = []
    for model_id, components in (
        ("decision-adapter-h4", "decision+adapter"),
        (
            "decision-centered-h8-h16-splat",
            "decision+centered",
        ),
        (
            "adapter-h4-centered-h8-h16-splat",
            "adapter+centered",
        ),
        (
            "decision-adapter-h4-centered-h8-h16-splat",
            "decision+adapter+centered",
        ),
    ):
        component_count = len(components.split("+"))
        for factorial_type in ("cross-eye", "branch-enable"):
            for reuse in ("off", "on"):
                for state in (
                    "".join(map(str, bits))
                    for bits in itertools.product((0, 1), repeat=component_count)
                ):
                    rows.append(
                        {
                            "model_id": model_id,
                            "components": components,
                            "factorial_type": factorial_type,
                            "reuse": reuse,
                            "state": state,
                            "mse": 1.0,
                        }
                    )
    effects = reporter.factorial_effects(rows)
    ab_labels = {
        row["effect"]
        for row in effects
        if row["model_id"] == "decision-adapter-h4"
    }
    abc_labels = {
        row["effect"]
        for row in effects
        if row["model_id"]
        == "decision-adapter-h4-centered-h8-h16-splat"
    }
    assert ab_labels == {"A", "B", "AB"}
    assert abc_labels == {"A", "B", "C", "AB", "AC", "BC", "ABC"}


def test_separable_patch_dilation_is_identical_to_square_pool() -> None:
    generator = torch.Generator().manual_seed(19)
    value = (torch.rand(1, 1, 31, 37, generator=generator) > 0.8).float()
    expected = torch.nn.functional.max_pool2d(
        value,
        kernel_size=9,
        stride=1,
        padding=4,
    )
    actual = reporter._dilate_support(value, radius=4)
    assert torch.equal(actual, expected)


def test_intervention_part_round_trip_validates_provenance(tmp_path: Path) -> None:
    json_path = tmp_path / "part.json"
    npz_path = tmp_path / "part.npz"
    rows = [{"condition": "correct", "mse": 1.0}]
    visuals = {"sample|correct": np.ones((2, 3, 4, 5), np.float16)}
    reporter.write_intervention_part(
        json_path,
        npz_path,
        model_id="decision",
        sample_id="sample",
        checkpoint_sha256="checkpoint",
        dataset_sha256="dataset",
        analysis_sha256="analysis",
        rows=rows,
        visuals=visuals,
    )
    loaded = reporter.load_intervention_part(
        json_path,
        npz_path,
        model_id="decision",
        sample_id="sample",
        checkpoint_sha256="checkpoint",
        dataset_sha256="dataset",
        analysis_sha256="analysis",
        expected_rows=1,
        expected_visual_keys=frozenset(visuals),
    )
    assert loaded is not None
    loaded_rows, loaded_visuals, loaded_analysis = loaded
    assert loaded_rows == rows
    assert loaded_analysis == "analysis"
    assert np.array_equal(
        loaded_visuals["sample|correct"], visuals["sample|correct"]
    )
    assert (
        reporter.load_intervention_part(
            json_path,
            npz_path,
            model_id="decision",
            sample_id="sample",
            checkpoint_sha256="wrong-checkpoint",
            dataset_sha256="dataset",
            analysis_sha256="analysis",
            expected_rows=1,
            expected_visual_keys=frozenset(visuals),
        )
        is None
    )
    assert (
        reporter.load_intervention_part(
            json_path,
            npz_path,
            model_id="decision",
            sample_id="sample",
            checkpoint_sha256="checkpoint",
            dataset_sha256="dataset",
            analysis_sha256="analysis",
            expected_rows=1,
            expected_visual_keys=frozenset(),
        )
        is None
    )


def test_debug_compaction_keeps_only_cpu_metric_tensors() -> None:
    gate = torch.rand(1, 2, 1, 7, 9)
    valid = torch.ones_like(gate)
    debug = {
        "gate": gate,
        "valid_mask": valid,
        "large_unused_feature": torch.rand(1, 2, 64, 7, 9),
    }
    compact = reporter.compact_debug(debug)
    assert compact is not None
    assert set(compact) == {"gate", "valid_mask"}
    assert compact["gate"].device.type == "cpu"
    assert compact["valid_mask"].device.type == "cpu"
    assert reporter.debug_metrics(compact, 0) == reporter.debug_metrics(debug, 0)
    gate_visual = reporter.debug_visual_array(compact, "gate")
    assert gate_visual.shape == (2, 1, 7, 9)
    assert gate_visual.dtype == np.float16


def test_center_visual_contract_includes_error_support_maps() -> None:
    record = {"scene": "kitchen-center", "reuse": "off"}
    keys = reporter.intervention_visual_keys("decision", record)
    assert keys == {
        "decision|off|correct",
        "decision|off|target-only",
        "decision|off|content-shuffle",
        "decision|off|geometry-shuffle",
        "decision|off|gate",
        "decision|off|valid-mask",
        "decision|off|reference",
    }
    assert not reporter.intervention_visual_keys(
        "decision", {"scene": "kitchen-left", "reuse": "off"}
    )


def test_causal_visual_color_maps_are_uint8_rgb() -> None:
    value = np.linspace(0.0, 1.0, 20, dtype=np.float32).reshape(4, 5)
    for image in (
        reporter.display_error(value, 1.0),
        reporter.display_gate(value),
        reporter.display_mask(value),
    ):
        assert image.shape == (4, 5, 3)
        assert image.dtype == np.uint8


def test_final_artifact_manifest_hashes_every_non_self_file(
    tmp_path: Path,
) -> None:
    root = tmp_path / "experiment"
    root.mkdir()
    dataset = tmp_path / "dataset.json"
    dataset.write_text('{"dataset_hash":"dataset-content"}', encoding="utf-8")
    (root / "experiment_manifest.json").write_text(
        '{"repository":{"revision":"training-revision"}}', encoding="utf-8"
    )
    nested = root / "evaluation" / "result.csv"
    nested.parent.mkdir()
    nested.write_text("metric,value\npsnr,1\n", encoding="utf-8")
    manifest = reporter.write_final_artifact_manifest(
        root,
        dataset,
        repository=REPO,
    )
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    assert payload["dataset_declared_hash"] == "dataset-content"
    assert payload["repository"]["training_revision"] == "training-revision"
    assert payload["artifact_count"] == 2
    assert {item["relative_path"] for item in payload["artifacts"]} == {
        "evaluation/result.csv",
        "experiment_manifest.json",
    }
    sidecar = root / "artifact-manifest.sha256"
    assert sidecar.read_text(encoding="ascii").split()[0] == reporter.sha256(
        manifest
    )
