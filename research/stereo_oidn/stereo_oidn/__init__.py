"""Tauray stereo OIDN research pipeline."""

from __future__ import annotations

FORMAL_MODEL_IDS = (
    "mono",
    "decision",
    "adapter-h4",
    "centered-h8-h16-splat",
)

MODEL_IDS = (
    *FORMAL_MODEL_IDS,
    "centered-h8-h16-exact",
)

__all__ = ["FORMAL_MODEL_IDS", "MODEL_IDS", "__version__"]
__version__ = "0.1.0"
