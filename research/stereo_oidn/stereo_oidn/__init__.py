"""Tauray stereo OIDN research pipeline."""

from __future__ import annotations

FORMAL_MODEL_IDS = (
    "mono",
    "decision",
    "adapter-h4",
    "centered-h8-h16-splat",
)

SINGLE_MODEL_IDS = (
    *FORMAL_MODEL_IDS,
    "centered-h8-h16-exact",
    "c1",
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
)


def model_components(model_id: str) -> frozenset[str]:
    """Return the registered A/B/C components for one model identity."""

    if model_id not in MODEL_IDS:
        raise ValueError(f"unknown stereo OIDN model id: {model_id!r}")
    result = set()
    if "decision" in model_id:
        result.add("decision")
    if "adapter-h4" in model_id:
        result.add("adapter")
    if "centered-h8-h16" in model_id:
        result.add("centered")
    if model_id == "c1":
        result.add("centered")
    return frozenset(result)


def centered_route_mode(model_id: str) -> str | None:
    """Resolve the checkpoint-bound centered route, if this model has one."""

    components = model_components(model_id)
    if "centered" not in components:
        return None
    if model_id == "c1":
        return "splat"
    if model_id.endswith("-splat"):
        return "splat"
    if model_id.endswith("-exact"):
        return "exact"
    raise ValueError(f"centered model has no explicit route mode: {model_id!r}")


__all__ = [
    "COMBINATION_MODEL_IDS",
    "EXACT_COMBINATION_MODEL_IDS",
    "FORMAL_MODEL_IDS",
    "MODEL_IDS",
    "SINGLE_MODEL_IDS",
    "__version__",
    "centered_route_mode",
    "model_components",
]
__version__ = "0.1.0"
