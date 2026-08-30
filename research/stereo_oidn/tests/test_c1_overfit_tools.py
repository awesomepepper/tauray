from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

from stereo_oidn.train import build_model


REPO = Path(__file__).resolve().parents[3]
TOOLS = REPO / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))


def _load(name: str, filename: str):
    specification = importlib.util.spec_from_file_location(name, TOOLS / filename)
    assert specification and specification.loader
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


warmstart = _load(
    "c1_canonical_warmstart", "train_stereo_oidn_canonical_warmstart.py"
)
runner = _load("c1_overfit_runner", "run_stereo_oidn_c1_overfit.py")
reporter = _load(
    "c1_overfit_reporter", "report_stereo_oidn_seven_overfit.py"
)
benchmark = _load("c1_benchmark", "benchmark_stereo_oidn_c1.py")
fast_benchmark = _load(
    "c1_fast_benchmark", "benchmark_stereo_oidn_h4_fast.py"
)
native_timing_report = _load(
    "native_timing_report", "report_stereo_oidn_native_timing.py"
)


def test_c1_has_a_distinct_deterministic_canonical_warmstart() -> None:
    model, _ = build_model("centered-trunk-h4-splat")
    records = warmstart.canonicalize_model_components(
        model,
        "centered-trunk-h4-splat",
        base_seed=20260825,
        stereo_strength=0.05,
        build_model=build_model,
    )
    assert set(records) == {"c1"}
    record = records["c1"]
    assert record["standalone_model_id"] == "centered-trunk-h4-splat"
    assert record["seed"] == 20261229
    assert record["prefixes"] == ["center_fusion.", "return_blend."]
    assert record["tensor_count"] == 17
    assert record["stereo_strength"] is None
    assert record["strength_parameters"] == []


def test_c1_fast_has_a_distinct_deterministic_canonical_warmstart() -> None:
    model, _ = build_model("centered-trunk-h4-fast-splat")
    records = warmstart.canonicalize_model_components(
        model,
        "centered-trunk-h4-fast-splat",
        base_seed=20260825,
        stereo_strength=0.05,
        build_model=build_model,
    )
    assert set(records) == {"c1-fast"}
    record = records["c1-fast"]
    assert record["standalone_model_id"] == "centered-trunk-h4-fast-splat"
    assert record["seed"] == 20261330
    assert record["prefixes"] == ["center_fusion.", "return_blend."]
    assert record["tensor_count"] == 17
    assert record["element_count"] == 157_227
    assert record["stereo_strength"] is None
    assert record["strength_parameters"] == []


def test_h4_h2_compact_has_a_distinct_deterministic_canonical_warmstart() -> None:
    model_id = "centered-trunk-h4-h2-compact-splat"
    model, _ = build_model(model_id)
    records = warmstart.canonicalize_model_components(
        model,
        model_id,
        base_seed=20260825,
        stereo_strength=0.05,
        build_model=build_model,
    )
    assert set(records) == {"h4-h2-compact"}
    record = records["h4-h2-compact"]
    assert record["standalone_model_id"] == model_id
    assert record["seed"] == 20261431
    assert record["prefixes"] == [
        "center_fusion.",
        "transfer_compress.",
        "transfer_gate.",
        "eye_fusion.",
    ]
    assert record["tensor_count"] == 17
    assert record["element_count"] == 84_635
    assert record["stereo_strength"] is None
    assert record["strength_parameters"] == []


def test_h4_h2_has_an_uncompressed_deterministic_canonical_warmstart() -> None:
    model_id = "centered-trunk-h4-h2-splat"
    model, _ = build_model(model_id)
    records = warmstart.canonicalize_model_components(
        model,
        model_id,
        base_seed=20260825,
        stereo_strength=0.05,
        build_model=build_model,
    )
    assert set(records) == {"h4-h2"}
    record = records["h4-h2"]
    assert record["standalone_model_id"] == model_id
    assert record["seed"] == 20261633
    assert record["prefixes"] == [
        "center_fusion.",
        "transfer_gate.",
        "eye_fusion.",
    ]
    assert record["tensor_count"] == 15
    assert record["element_count"] == 86_667
    assert record["stereo_strength"] is None
    assert record["strength_parameters"] == []


def test_h2_has_a_distinct_deterministic_canonical_warmstart() -> None:
    model_id = "centered-trunk-h2-splat"
    model, _ = build_model(model_id)
    records = warmstart.canonicalize_model_components(
        model,
        model_id,
        base_seed=20260825,
        stereo_strength=0.05,
        build_model=build_model,
    )
    assert set(records) == {"h2"}
    record = records["h2"]
    assert record["standalone_model_id"] == model_id
    assert record["seed"] == 20261532
    assert record["prefixes"] == ["center_fusion.", "return_blend."]
    assert record["tensor_count"] == 17
    assert record["element_count"] == 129_947
    assert record["stereo_strength"] is None
    assert record["strength_parameters"] == []


def test_c1_overfit_profile_matches_the_sealed_300_update_schedule(
    tmp_path: Path,
) -> None:
    profile = runner._profile(
        root=tmp_path / "run",
        source=tmp_path / "source",
        dataset=tmp_path / "dataset.json",
        smoke=False,
    )
    training = profile["training"]
    assert training["model_id"] == "centered-trunk-h4-splat"
    assert training["epochs"] == 50
    assert training["max_steps"] == 0
    assert training["learning_rate"] == pytest.approx(0.001)
    assert training["freeze_mono"] is True
    assert training["swap_training"] is False
    assert training["loss_weights"] == {
        "residual_consistency": 0.0,
        "swap": 0.0,
        "fallback": 0.0,
        "gate": 0.0,
    }


def test_h4_h2_compact_profile_matches_the_sealed_300_update_schedule(
    tmp_path: Path,
) -> None:
    model_id = "centered-trunk-h4-h2-compact-splat"
    profile = runner._profile(
        root=tmp_path / "run",
        source=tmp_path / "source",
        dataset=tmp_path / "dataset.json",
        smoke=False,
        model_id=model_id,
    )
    training = profile["training"]
    assert training["model_id"] == model_id
    assert training["epochs"] == 50
    assert training["batch_size"] == 1
    assert training["learning_rate"] == pytest.approx(0.001)
    assert training["freeze_mono"] is True
    assert profile["evaluation"]["checkpoints"][0]["model_id"] == model_id


def test_h4_h2_profile_matches_the_sealed_300_update_schedule(
    tmp_path: Path,
) -> None:
    model_id = "centered-trunk-h4-h2-splat"
    profile = runner._profile(
        root=tmp_path / "run",
        source=tmp_path / "source",
        dataset=tmp_path / "dataset.json",
        smoke=False,
        model_id=model_id,
    )
    training = profile["training"]
    assert training["model_id"] == model_id
    assert training["epochs"] == 50
    assert training["batch_size"] == 1
    assert training["learning_rate"] == pytest.approx(0.001)
    assert training["freeze_mono"] is True
    assert profile["evaluation"]["checkpoints"][0]["model_id"] == model_id


def test_h2_profile_matches_the_sealed_300_update_schedule(
    tmp_path: Path,
) -> None:
    model_id = "centered-trunk-h2-splat"
    profile = runner._profile(
        root=tmp_path / "run",
        source=tmp_path / "source",
        dataset=tmp_path / "dataset.json",
        smoke=False,
        model_id=model_id,
    )
    training = profile["training"]
    assert training["model_id"] == model_id
    assert training["epochs"] == 50
    assert training["batch_size"] == 1
    assert training["freeze_mono"] is True
    assert profile["evaluation"]["checkpoints"][0]["model_id"] == model_id


def test_c1_report_extension_preserves_factorial_model_set() -> None:
    reporter.configure_methods(include_c1=True)
    try:
        assert reporter.MODEL_METHODS == (
            "mono",
            *reporter.SEVEN_MODELS,
            "centered-trunk-h4-splat",
        )
        assert reporter.METHODS[-2:] == ("centered-trunk-h4-splat", "reference")
        assert "centered-trunk-h4-splat" not in reporter.SEVEN_MODELS
    finally:
        reporter.configure_methods(include_c1=False)


def test_h4_h2_report_extension_keeps_c1_and_factorial_models() -> None:
    reporter.configure_methods(
        include_c1=True, include_h4_h2_compact=True
    )
    try:
        assert reporter.MODEL_METHODS == (
            "mono",
            *reporter.SEVEN_MODELS,
            "centered-trunk-h4-splat",
            "centered-trunk-h4-h2-compact-splat",
        )
        assert reporter.METHODS[-3:] == (
            "centered-trunk-h4-splat",
            "centered-trunk-h4-h2-compact-splat",
            "reference",
        )
        assert reporter._schema_suffix() == (
            "seven-plus-c1-plus-h4-h2-compact"
        )
    finally:
        reporter.configure_methods(include_c1=False)


def test_uncompressed_h4_h2_report_extension_is_distinct() -> None:
    reporter.configure_methods(include_c1=True, include_h4_h2=True)
    try:
        assert reporter.MODEL_METHODS == (
            "mono",
            *reporter.SEVEN_MODELS,
            "centered-trunk-h4-splat",
            "centered-trunk-h4-h2-splat",
        )
        assert reporter.METHODS[-3:] == (
            "centered-trunk-h4-splat",
            "centered-trunk-h4-h2-splat",
            "reference",
        )
        assert reporter._schema_suffix() == "seven-plus-c1-plus-h4-h2"
    finally:
        reporter.configure_methods(include_c1=False)


def test_h4_h2_report_combines_independent_full_and_compact_roots(
    tmp_path: Path,
) -> None:
    full_root = tmp_path / "full"
    compact_root = tmp_path / "compact"
    source = tmp_path / "source"
    report_root = tmp_path / "report"
    assert reporter.checkpoint_path(
        report_root,
        source,
        reporter.H4_H2_MODEL,
        h4_h2_root=full_root,
        h4_h2_compact_root=compact_root,
    ) == (
        full_root
        / "training"
        / reporter.H4_H2_MODEL
        / "best.safetensors"
    )
    assert reporter.checkpoint_path(
        report_root,
        source,
        reporter.H4_H2_COMPACT_MODEL,
        h4_h2_root=full_root,
        h4_h2_compact_root=compact_root,
    ) == (
        compact_root
        / "training"
        / reporter.H4_H2_COMPACT_MODEL
        / "best.safetensors"
    )
    reporter.configure_methods(
        include_c1=True,
        include_h4_h2=True,
        include_h4_h2_compact=True,
    )
    try:
        assert reporter.MODEL_METHODS[-3:] == (
            reporter.C1_MODEL,
            reporter.H4_H2_MODEL,
            reporter.H4_H2_COMPACT_MODEL,
        )
        assert reporter._schema_suffix() == (
            "seven-plus-c1-plus-h4-h2-plus-h4-h2-compact"
        )
    finally:
        reporter.configure_methods(include_c1=False)


def test_h2_report_extension_keeps_c1_and_factorial_models() -> None:
    reporter.configure_methods(include_c1=True, include_h2=True)
    try:
        assert reporter.MODEL_METHODS == (
            "mono",
            *reporter.SEVEN_MODELS,
            "centered-trunk-h4-splat",
            "centered-trunk-h2-splat",
        )
        assert reporter.METHODS[-3:] == (
            "centered-trunk-h4-splat",
            "centered-trunk-h2-splat",
            "reference",
        )
        assert reporter._schema_suffix() == "seven-plus-c1-plus-h2"
    finally:
        reporter.configure_methods(include_c1=False)


def test_timing_statistics_are_finite_and_ordered() -> None:
    result = benchmark._stats([4.0, 1.0, 3.0, 2.0, 5.0])
    assert result["median_ms"] == pytest.approx(3.0)
    assert result["min_ms"] <= result["p05_ms"]
    assert result["p05_ms"] <= result["median_ms"]
    assert result["median_ms"] <= result["p95_ms"]
    assert result["p95_ms"] <= result["max_ms"]


def test_fast_benchmark_rotates_order_and_reports_stable_statistics() -> None:
    order = fast_benchmark.MODEL_ORDER
    assert fast_benchmark.rotated_order(order, 0) == order
    assert fast_benchmark.rotated_order(order, 1) == (*order[1:], order[0])
    assert fast_benchmark.rotated_order(order, len(order)) == order
    result = fast_benchmark.stats([4.0, 1.0, 3.0, 2.0, 5.0])
    assert result["samples"] == 5
    assert result["median_ms"] == pytest.approx(3.0)
    assert result["min_ms"] <= result["median_ms"] <= result["max_ms"]
    assert fast_benchmark.H4_H2_ID in fast_benchmark.MODEL_LABELS
    assert "C_t=64" in fast_benchmark.MODEL_LABELS[fast_benchmark.H4_H2_ID]


def _native_timing_fixture(model_id: str, transfer_channels: int) -> dict:
    variants = {}
    for index, variant_id in enumerate(native_timing_report.VARIANTS):
        variants[variant_id] = {
            "model_id": model_id,
            "model_config": {"transfer_channels": transfer_channels},
            "custom_stereo_active": variant_id != native_timing_report.EAGER,
            "gpu_event": {
                "median_ms": 30.0 - index * 10.0,
                "mean_ms": 31.0 - index * 10.0,
                "p95_ms": 32.0 - index * 10.0,
                "samples": 12,
            },
        }
    return {
        "schema": "tauray.stereo-oidn.native-interleaved-benchmark.v1",
        "custom_stereo_kernels": {
            "mode": "required",
            "extension_available": True,
        },
        "quality_gate": {"all_pairs_passed": True},
        "settings": {
            "warmup_rounds_per_pair": 2,
            "timed_rounds_per_pair": 6,
            "stereo_pairs": 2,
            "samples_per_variant": 12,
        },
        "variants": variants,
    }


def test_native_timing_report_requires_active_kernels_and_complete_samples() -> None:
    report = _native_timing_fixture(
        "centered-trunk-h4-h2-splat", 64
    )
    native_timing_report._validate_report(
        report,
        model_id="centered-trunk-h4-h2-splat",
        transfer_channels=64,
    )
    report["custom_stereo_kernels"]["extension_available"] = False
    with pytest.raises(RuntimeError, match="not required and active"):
        native_timing_report._validate_report(
            report,
            model_id="centered-trunk-h4-h2-splat",
            transfer_channels=64,
        )
