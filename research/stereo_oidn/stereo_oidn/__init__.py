"""Tauray stereo OIDN research pipeline."""

from __future__ import annotations

FORMAL_MODEL_IDS = (
    "mono",
    "decision",
    "adapter-h4",
    "centered-trunk-h4-splat",
)

# Models whose native/public network contract is one conventional rendered
# view rather than a stereo pair. They remain outside the formal stereo study
# so adding one cannot silently change its four-model promotion gate.
SINGLE_VIEW_MODEL_IDS = (
    "residual-experts-oidn",
)

CENTERED_TRUNK_MODEL_IDS = (
    "centered-trunk-h4-splat",
    "centered-trunk-h2-splat",
    "centered-trunk-h4-h2-splat",
    "centered-trunk-h4-h2-compact-splat",
    "centered-trunk-h4-fast-splat",
)

SINGLE_MODEL_IDS = (
    *FORMAL_MODEL_IDS,
    "centered-trunk-h2-splat",
    "centered-trunk-h4-h2-splat",
    "centered-trunk-h4-h2-compact-splat",
    "centered-trunk-h4-fast-splat",
    "centered-h8-h16-splat",
    "centered-h8-h16-exact",
)

# The four additional architecture families requested by combining A/B/C.
# Centered paths use splat for the deployable/main checkpoint identity, just
# like the original formal study.
COMBINATION_MODEL_IDS = (
    "decision-adapter-h4",
    "decision-centered-h8-h16-splat",
    "adapter-h4-centered-h8-h16-splat",
    "decision-adapter-h4-centered-h8-h16-splat",
)

# Exact-center checkpoints remain explicit offline upper bounds.  They share
# an architecture family with their splat counterpart but cannot share a
# checkpoint identity because the geometry contract differs.
EXACT_COMBINATION_MODEL_IDS = (
    "decision-centered-h8-h16-exact",
    "adapter-h4-centered-h8-h16-exact",
    "decision-adapter-h4-centered-h8-h16-exact",
)

MODEL_IDS = (
    *SINGLE_MODEL_IDS,
    *COMBINATION_MODEL_IDS,
    *EXACT_COMBINATION_MODEL_IDS,
    *SINGLE_VIEW_MODEL_IDS,
)


def is_single_view_model(model_id: str) -> bool:
    """Return whether ``model_id`` natively consumes ``[B,C,H,W]``."""

    if model_id not in MODEL_IDS:
        raise ValueError(f"unknown OIDN model id: {model_id!r}")
    return model_id in SINGLE_VIEW_MODEL_IDS


def model_components(model_id: str) -> frozenset[str]:
    """Return the registered A/B/C components for one model identity."""

    if model_id not in MODEL_IDS:
        raise ValueError(f"unknown stereo OIDN model id: {model_id!r}")
    result = set()
    if "decision" in model_id:
        result.add("decision")
    if "adapter-h4" in model_id:
        result.add("adapter")
    if "centered" in model_id:
        result.add("centered")
    return frozenset(result)


def centered_route_mode(model_id: str) -> str | None:
    """Resolve the checkpoint-bound centered route, if this model has one."""

    components = model_components(model_id)
    if "centered" not in components:
        return None
    if model_id.endswith("-splat"):
        return "splat"
    if model_id.endswith("-exact"):
        return "exact"
    raise ValueError(f"centered model has no explicit route mode: {model_id!r}")


def centered_trunk_split_scale(model_id: str) -> int | None:
    """Return the eye-space branching divisor for a centered-trunk model."""

    if model_id not in MODEL_IDS:
        raise ValueError(f"unknown stereo OIDN model id: {model_id!r}")
    if model_id in {
        "centered-trunk-h2-splat",
        "centered-trunk-h4-h2-splat",
        "centered-trunk-h4-h2-compact-splat",
    }:
        return 2
    if model_id in {
        "centered-trunk-h4-splat",
        "centered-trunk-h4-fast-splat",
    }:
        return 4
    return None


def centered_trunk_geometry_scales(model_id: str) -> tuple[int, ...]:
    """Return geometry pyramid levels consumed by a centered-trunk model."""

    if model_id not in MODEL_IDS:
        raise ValueError(f"unknown stereo OIDN model id: {model_id!r}")
    if model_id in {
        "centered-trunk-h4-h2-splat",
        "centered-trunk-h4-h2-compact-splat",
    }:
        return (2, 4)
    split_scale = centered_trunk_split_scale(model_id)
    return () if split_scale is None else (split_scale,)


__all__ = [
    "COMBINATION_MODEL_IDS",
    "CENTERED_TRUNK_MODEL_IDS",
    "EXACT_COMBINATION_MODEL_IDS",
    "FORMAL_MODEL_IDS",
    "MODEL_IDS",
    "SINGLE_MODEL_IDS",
    "SINGLE_VIEW_MODEL_IDS",
    "__version__",
    "centered_route_mode",
    "centered_trunk_geometry_scales",
    "centered_trunk_split_scale",
    "is_single_view_model",
    "model_components",
]
__version__ = "0.1.0"
