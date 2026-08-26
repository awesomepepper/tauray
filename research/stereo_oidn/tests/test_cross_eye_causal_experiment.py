from __future__ import annotations

import importlib.util
import itertools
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
