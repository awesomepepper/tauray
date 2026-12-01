"""Losses for the stereo OIDN research models.

The reconstruction term follows the requested PU-domain blend
``0.16 * L1 + 0.84 * (1 - MS-SSIM)``.  Stereo regularizers operate on residuals
rather than forcing view-dependent radiance to be identical.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Optional

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .geometry import get_geometry_field, validate_stereo_tensor
from .transfers import warp_other_to_target


_HDR_Y_MAX = 65_504.0
_PU_A = 1.41283765e3
_PU_B = 1.64593172
_PU_C = 0.431384981
_PU_D = -0.00294139609
_PU_E = 0.192653254
_PU_F = 0.00626026094
_PU_G = 0.998620152
_PU_Y0 = 1.57945760e-6
_PU_Y1 = 0.0322087631
_PU_X0 = 0.00223151711
_PU_X1 = 0.370974749
_PU_NORM_SCALE = 1.0 / (_PU_E * math.log(_HDR_Y_MAX + _PU_F) + _PU_G)


def _pu2_forward(value: Tensor) -> Tensor:
    """OIDN v2.5.1 ``training/color.py::pu_forward`` parity helper."""

    # Clamp before evaluating all torch.where branches: PyTorch eagerly
    # evaluates fractional powers even for values selected by another branch.
    value = value.clamp_min(0.0)
    return torch.where(
        value <= _PU_Y0,
        _PU_A * value,
        torch.where(
            value <= _PU_Y1,
            _PU_B * value.clamp_min(_PU_Y0).pow(_PU_C) + _PU_D,
            _PU_E * torch.log(value + _PU_F) + _PU_G,
        ),
    )


def pu_encode(
    value: Tensor,
    *,
    peak_luminance: float = 100.0,
    normalize: bool = True,
) -> Tensor:
    """Encode HDR values with OIDN v2.5.1's normalized PU2 transfer.

    OIDN treats one radiance unit as 100 cd/m2.  ``peak_luminance`` preserves
    that convention by scaling relative inputs by ``peak_luminance / 100``;
    the default therefore passes values to the official curve unchanged.
    Normalization is exactly ``1 / pu_forward(65504)`` and is not clamped.
    """

    if peak_luminance <= 0:
        raise ValueError("peak_luminance must be positive")
    encoded = _pu2_forward(value * (peak_luminance / 100.0))
    return encoded * _PU_NORM_SCALE if normalize else encoded


def pu_decode(
    value: Tensor,
    *,
    peak_luminance: float = 100.0,
    normalized: bool = True,
    clamp: bool = True,
) -> Tensor:
    """Invert OIDN's PU2 transfer back to non-negative relative radiance.

    Network outputs should normally be clamped to the normalized PU domain
    before decoding.  Set ``clamp=False`` only for exact transfer-function
    diagnostics.
    """

    if peak_luminance <= 0:
        raise ValueError("peak_luminance must be positive")
    encoded = value.clamp(0.0, 1.0) if clamp else value
    encoded = encoded / _PU_NORM_SCALE if normalized else encoded
    middle_base = ((encoded - _PU_D) / _PU_B).clamp_min(0.0)
    decoded = torch.where(
        encoded <= _PU_X0,
        encoded / _PU_A,
        torch.where(
            encoded <= _PU_X1,
            middle_base.pow(1.0 / _PU_C),
            torch.exp((encoded - _PU_G) / _PU_E) - _PU_F,
        ),
    )
    return decoded.clamp_min(0.0) * (100.0 / peak_luminance)


def _gaussian_kernel(
    channels: int,
    window_size: int,
    dtype: torch.dtype,
    device: torch.device,
) -> Tensor:
    sigma = max(window_size / 6.0, 0.5)
    coordinate = torch.arange(window_size, dtype=dtype, device=device)
    coordinate = coordinate - (window_size - 1) * 0.5
    kernel_1d = torch.exp(-(coordinate.square()) / (2.0 * sigma * sigma))
    kernel_1d = kernel_1d / kernel_1d.sum()
    kernel_2d = kernel_1d[:, None] * kernel_1d[None, :]
    return kernel_2d.expand(channels, 1, window_size, window_size).contiguous()


def _ssim_components(x: Tensor, y: Tensor) -> tuple[Tensor, Tensor]:
    if x.shape != y.shape or x.ndim != 4:
        raise ValueError("SSIM inputs must have identical [B,C,H,W] shapes")
    channels = x.shape[1]
    minimum_size = min(x.shape[-2:])
    window_size = min(7, minimum_size)
    if window_size % 2 == 0:
        window_size -= 1
    window_size = max(window_size, 1)
    kernel = _gaussian_kernel(
        channels, window_size, x.dtype, x.device
    )
    padding = window_size // 2
    if padding:
        padding_mode = "reflect" if minimum_size > padding else "replicate"
        x = F.pad(x, (padding, padding, padding, padding), mode=padding_mode)
        y = F.pad(y, (padding, padding, padding, padding), mode=padding_mode)
    mu_x = F.conv2d(x, kernel, groups=channels)
    mu_y = F.conv2d(y, kernel, groups=channels)
    mu_x2 = mu_x.square()
    mu_y2 = mu_y.square()
    mu_xy = mu_x * mu_y
    sigma_x2 = (F.conv2d(x * x, kernel, groups=channels) - mu_x2).clamp_min(0)
    sigma_y2 = (F.conv2d(y * y, kernel, groups=channels) - mu_y2).clamp_min(0)
    sigma_xy = F.conv2d(x * y, kernel, groups=channels) - mu_xy
    c1 = 0.01**2
    c2 = 0.03**2
    luminance_structure = (
        (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
    ) / ((mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2))
    contrast_structure = (2.0 * sigma_xy + c2) / (
        sigma_x2 + sigma_y2 + c2
    )
    return (
        luminance_structure.mean(dim=(-2, -1)),
        contrast_structure.mean(dim=(-2, -1)),
    )


def ms_ssim(
    x: Tensor,
    y: Tensor,
    *,
    levels: int = 5,
) -> Tensor:
    """Return mean multi-scale SSIM, adapting the scale count for small crops."""

    if x.shape != y.shape or x.ndim != 4:
        raise ValueError("MS-SSIM inputs must have identical [B,C,H,W] shapes")
    if levels <= 0:
        raise ValueError("levels must be positive")
    canonical = x.new_tensor([0.0448, 0.2856, 0.3001, 0.2363, 0.1333])
    maximum_levels = min(levels, len(canonical))
    actual_levels = 1
    minimum_size = min(x.shape[-2:])
    while actual_levels < maximum_levels and minimum_size >= 4:
        actual_levels += 1
        minimum_size = (minimum_size + 1) // 2
    weights = canonical[:actual_levels]
    weights = weights / weights.sum()

    current_x, current_y = x, y
    contrast_terms: list[Tensor] = []
    final_ssim: Optional[Tensor] = None
    for level in range(actual_levels):
        ssim_value, contrast = _ssim_components(current_x, current_y)
        if level == actual_levels - 1:
            final_ssim = ssim_value.clamp_min(1.0e-6)
        else:
            contrast_terms.append(contrast.clamp_min(1.0e-6))
            current_x = F.avg_pool2d(
                current_x, kernel_size=2, stride=2, ceil_mode=True
            )
            current_y = F.avg_pool2d(
                current_y, kernel_size=2, stride=2, ceil_mode=True
            )
    assert final_ssim is not None
    result = final_ssim.pow(weights[-1])
    for level, contrast in enumerate(contrast_terms):
        result = result * contrast.pow(weights[level])
    return result.mean()


def pu_reconstruction_loss(
    prediction: Tensor,
    reference: Tensor,
    *,
    l1_weight: float = 0.16,
    ms_ssim_weight: float = 0.84,
    peak_luminance: float = 100.0,
) -> Tensor:
    """PU-domain ``0.16 L1 + 0.84 MS-SSIM`` reconstruction loss."""

    if prediction.shape != reference.shape:
        raise ValueError("prediction and reference shapes differ")
    if prediction.ndim == 5:
        validate_stereo_tensor(prediction)
        prediction = prediction.flatten(0, 1)
        reference = reference.flatten(0, 1)
    elif prediction.ndim != 4:
        raise ValueError("reconstruction inputs must be [N,C,H,W] or [B,2,C,H,W]")
    prediction_pu = pu_encode(prediction, peak_luminance=peak_luminance)
    reference_pu = pu_encode(reference, peak_luminance=peak_luminance)
    l1 = F.l1_loss(prediction_pu, reference_pu)
    structural = 1.0 - ms_ssim(prediction_pu, reference_pu)
    return l1_weight * l1 + ms_ssim_weight * structural


def _masked_mean(value: Tensor, mask: Tensor) -> Tensor:
    mask = mask.to(dtype=value.dtype)
    if mask.shape[2] == 1 and value.shape[2] != 1:
        mask = mask.expand(-1, -1, value.shape[2], -1, -1)
    numerator = (value * mask).sum()
    denominator = mask.sum().clamp_min(1.0)
    return numerator / denominator


def residual_binocular_consistency_loss(
    prediction: Tensor,
    reference: Tensor,
    geometry: Any,
    safe_mask: Optional[Tensor] = None,
) -> Tensor:
    """Match reprojected *errors*, preserving true stereo radiance differences."""

    validate_stereo_tensor(prediction, channels=3)
    validate_stereo_tensor(reference, channels=3)
    if prediction.shape != reference.shape:
        raise ValueError("prediction and reference shapes differ")
    grid = get_geometry_field(geometry, "target_to_source_grid")
    mask = get_geometry_field(geometry, "target_to_source_mask")
    if grid is None:
        return prediction.new_zeros(())
    residual = prediction - reference
    warped, valid = warp_other_to_target(residual, grid, mask)
    if safe_mask is not None:
        if safe_mask.shape != valid.shape:
            raise ValueError("safe_mask must be [B,2,1,H,W]")
        valid = valid * safe_mask.to(valid.dtype)
    return _masked_mean((residual - warped).abs(), valid)


def swap_equivariance_loss(output: Tensor, swapped_output: Tensor) -> Tensor:
    """Penalize deviation from left/right exchange equivariance."""

    validate_stereo_tensor(output)
    validate_stereo_tensor(swapped_output)
    if output.shape != swapped_output.shape:
        raise ValueError("swap loss inputs have different shapes")
    return F.l1_loss(swapped_output, output.flip(1))


def fallback_loss(
    stereo_output: Tensor,
    mono_output: Tensor,
    valid_mask: Optional[Tensor] = None,
    gate: Optional[Tensor] = None,
    *,
    gate_epsilon: float = 1.0e-7,
) -> Tensor:
    """Match the supplied local/mono fallback wherever transfer is disabled."""

    validate_stereo_tensor(stereo_output)
    validate_stereo_tensor(mono_output)
    if stereo_output.shape != mono_output.shape:
        raise ValueError("stereo and mono output shapes differ")
    weight = stereo_output.new_ones(
        stereo_output.shape[0], 2, 1, *stereo_output.shape[-2:]
    )
    if valid_mask is not None:
        weight = weight * (1.0 - valid_mask.to(weight.dtype).clamp(0.0, 1.0))
    if gate is not None:
        gate_off = (gate.abs() <= gate_epsilon).to(weight.dtype)
        weight = torch.maximum(weight, gate_off)
    return _masked_mean((stereo_output - mono_output).abs(), weight)


def conservative_gate_loss(
    gate: Tensor,
    risk: Optional[Tensor] = None,
    valid_mask: Optional[Tensor] = None,
) -> Tensor:
    """Prefer a closed stereo gate, especially in high-risk regions."""

    if gate.ndim != 5 or gate.shape[1:3] != (2, 1):
        raise ValueError("gate must be [B,2,1,H,W]")
    weight = torch.ones_like(gate)
    if risk is not None:
        weight = weight * risk.to(gate.dtype).clamp_min(0.0)
    if valid_mask is not None:
        weight = weight * valid_mask.to(gate.dtype).clamp(0.0, 1.0)
    return _masked_mean(gate.abs(), weight)


@dataclass(frozen=True)
class StereoLossWeights:
    residual_consistency: float = 0.05
    swap: float = 0.01
    fallback: float = 0.10
    gate: float = 0.001


class StereoObjective(nn.Module):
    """Convenience objective returning every component for experiment logs."""

    def __init__(self, weights: StereoLossWeights = StereoLossWeights()):
        super().__init__()
        self.weights = weights

    def forward(
        self,
        prediction: Tensor,
        reference: Tensor,
        *,
        geometry: Any = None,
        mono_output: Optional[Tensor] = None,
        gate: Optional[Tensor] = None,
        valid_mask: Optional[Tensor] = None,
        safe_mask: Optional[Tensor] = None,
        swapped_output: Optional[Tensor] = None,
        risk: Optional[Tensor] = None,
    ) -> Mapping[str, Tensor]:
        reconstruction = pu_reconstruction_loss(prediction, reference)
        residual = residual_binocular_consistency_loss(
            prediction, reference, geometry, safe_mask
        )
        swap = prediction.new_zeros(()) if swapped_output is None else (
            swap_equivariance_loss(prediction, swapped_output)
        )
        fallback = prediction.new_zeros(()) if mono_output is None else (
            fallback_loss(prediction, mono_output, valid_mask, gate)
        )
        gate_term = prediction.new_zeros(()) if gate is None else (
            conservative_gate_loss(gate, risk, valid_mask)
        )
        total = (
            reconstruction
            + self.weights.residual_consistency * residual
            + self.weights.swap * swap
            + self.weights.fallback * fallback
            + self.weights.gate * gate_term
        )
        return {
            "total": total,
            "reconstruction": reconstruction,
            "residual_consistency": residual,
            "swap": swap,
            "fallback": fallback,
            "gate": gate_term,
        }


__all__ = [
    "StereoLossWeights",
    "StereoObjective",
    "conservative_gate_loss",
    "fallback_loss",
    "ms_ssim",
    "pu_decode",
    "pu_encode",
    "pu_reconstruction_loss",
    "residual_binocular_consistency_loss",
    "swap_equivariance_loss",
]
