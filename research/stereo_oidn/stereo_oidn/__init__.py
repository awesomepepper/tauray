"""Tauray stereo OIDN research pipeline."""

from __future__ import annotations

MODEL_IDS = (
    "mono",
    "decision",
    "adapter-h4",
    "centered-h8-h16-splat",
    "centered-h8-h16-exact",
)

__all__ = ["MODEL_IDS", "__version__"]
__version__ = "0.1.0"
