"""Check the numerical invariant used by the Vulkan WSKP guide kernel."""

from __future__ import annotations

import numpy as np


def normalized_filter(logits: np.ndarray, values: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    weights = np.exp(shifted)
    return np.sum(weights[:, None] * values, axis=0) / np.sum(weights)


def main() -> None:
    rng = np.random.default_rng(1337)
    logits = rng.normal(size=169).astype(np.float64)
    values = rng.normal(size=(169, 3)).astype(np.float64)

    baseline = normalized_filter(logits, values)
    extreme_offset = normalized_filter(logits - 1000.0, values)
    if not np.all(np.isfinite(extreme_offset)):
        raise AssertionError("Stable guide normalization produced non-finite output")
    if not np.allclose(baseline, extreme_offset, rtol=0.0, atol=2e-14):
        raise AssertionError(
            "A common guide-logit offset changed the normalized filter result"
        )

    # Demonstrate that the previous direct-exp implementation loses the whole
    # neighborhood under the same otherwise harmless common offset.
    naive_sum = float(np.sum(np.exp(logits - 1000.0)))
    if naive_sum != 0.0:
        raise AssertionError("The underflow stress case was not sufficiently extreme")

    print(
        "stable common-offset invariant passed; "
        f"max_abs_error={np.max(np.abs(baseline - extreme_offset)):.3e}; "
        f"naive_exp_sum={naive_sum:.1f}"
    )


if __name__ == "__main__":
    main()
