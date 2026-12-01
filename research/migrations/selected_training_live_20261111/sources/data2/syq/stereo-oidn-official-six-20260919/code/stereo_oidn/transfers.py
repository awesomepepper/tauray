"""Differentiable stereo transfer operations.

The gather path is differentiable with respect to values and grids.  The
depth-aware forward splat is differentiable with respect to values; visibility
selection intentionally uses a hard, non-differentiable z winner.
"""

from __future__ import annotations

from typing import Optional, Tuple
from functools import wraps

import torch
from torch import Tensor
import torch.nn.functional as F

from .geometry import grid_inside_mask, resize_grid, resize_mask


def fp32_geometry_transfer(function):
    """Experiment adapter: preserve coordinates/z tests/weighted sums under AMP."""
    @wraps(function)
    def wrapped(values, *args, **kwargs):
        def convert(value):
            return value.float() if isinstance(value, Tensor) and value.is_floating_point() else value
        with torch.autocast(device_type=values.device.type, enabled=False):
            return function(convert(values), *(convert(v) for v in args),
                            **{k: convert(v) for k, v in kwargs.items()})
    return wrapped


@fp32_geometry_transfer
def masked_grid_sample(
    source: Tensor,
    grid: Tensor,
    mask: Optional[Tensor] = None,
    *,
    mode: str = "bilinear",
    padding_mode: str = "zeros",
) -> Tuple[Tensor, Tensor]:
    """Gather ``source`` with an exact-zero invalid result.

    Returns ``(warped, effective_mask)``.  The mask may be soft, but samples
    outside the normalized grid or containing non-finite coordinates are always
    rejected.
    """

    if source.ndim != 4:
        raise ValueError(f"source must be [B,C,H,W], got {tuple(source.shape)}")
    if grid.ndim != 4 or grid.shape[-1] != 2:
        raise ValueError(f"grid must be [B,H,W,2], got {tuple(grid.shape)}")
    if source.shape[0] != grid.shape[0]:
        raise ValueError("source and grid batch sizes differ")

    safe_grid = torch.nan_to_num(grid, nan=2.0, posinf=2.0, neginf=-2.0)
    inside = grid_inside_mask(grid, dtype=source.dtype)
    if mask is None:
        effective = inside
    else:
        if mask.ndim == 3:
            mask = mask.unsqueeze(1)
        if mask.ndim != 4 or mask.shape[0] != source.shape[0]:
            raise ValueError(f"mask must be [B,1,H,W], got {tuple(mask.shape)}")
        if mask.shape[-2:] != grid.shape[1:3]:
            mask = resize_mask(mask, grid.shape[1:3])
        effective = mask.to(dtype=source.dtype).clamp(0.0, 1.0) * inside

    sampled = F.grid_sample(
        source,
        safe_grid,
        mode=mode,
        padding_mode=padding_mode,
        align_corners=False,
    )
    sampled = sampled * effective
    # torch.where guarantees a true zero even if an upstream backend produces
    # a non-finite value for an invalid coordinate.
    sampled = torch.where(effective > 0, sampled, torch.zeros_like(sampled))
    return sampled, effective


def warp_other_to_target(
    values: Tensor,
    target_to_source_grid: Optional[Tensor],
    target_to_source_mask: Optional[Tensor] = None,
    *,
    target_size: Optional[Tuple[int, int]] = None,
    mode: str = "bilinear",
) -> Tuple[Tensor, Tensor]:
    """Warp the other eye into each target eye.

    ``values`` is ``[B,2,C,H,W]``.  Grid/mask entries are indexed by target eye:
    index zero gathers from source eye one and vice versa.
    """

    if values.ndim != 5 or values.shape[1] != 2:
        raise ValueError(f"values must be [B,2,C,H,W], got {tuple(values.shape)}")
    batch, _, channels, height, width = values.shape
    out_size = target_size or (height, width)
    if target_to_source_grid is None:
        return (
            values.new_zeros(batch, 2, channels, *out_size),
            values.new_zeros(batch, 2, 1, *out_size),
        )
    if (
        target_to_source_grid.ndim != 5
        or target_to_source_grid.shape[:2] != (batch, 2)
        or target_to_source_grid.shape[-1] != 2
    ):
        raise ValueError(
            "target_to_source_grid must be [B,2,H,W,2], got "
            f"{tuple(target_to_source_grid.shape)}"
        )
    grid = resize_grid(target_to_source_grid, out_size)
    mask = target_to_source_mask
    if mask is not None:
        if mask.ndim != 5 or mask.shape[:2] != (batch, 2):
            raise ValueError(
                "target_to_source_mask must be [B,2,1,H,W], got "
                f"{tuple(mask.shape)}"
            )
        mask = resize_mask(mask, out_size)

    warped = []
    validity = []
    for target_eye in range(2):
        source_eye = 1 - target_eye
        eye_mask = None if mask is None else mask[:, target_eye]
        eye_warp, eye_valid = masked_grid_sample(
            values[:, source_eye], grid[:, target_eye], eye_mask, mode=mode
        )
        warped.append(eye_warp)
        validity.append(eye_valid)
    return torch.stack(warped, dim=1), torch.stack(validity, dim=1)


def gather_eyes_to_center(
    eye_values: Tensor,
    eye_to_center_grid: Tensor,
    eye_to_center_mask: Optional[Tensor] = None,
    *,
    center_size: Optional[Tuple[int, int]] = None,
) -> Tuple[Tensor, Tensor]:
    """Gather both eye fields into an exact centered coordinate system."""

    if eye_values.ndim != 5 or eye_values.shape[1] != 2:
        raise ValueError("eye_values must be [B,2,C,H,W]")
    batch, _, channels, height, width = eye_values.shape
    size = center_size or eye_to_center_grid.shape[2:4]
    grid = resize_grid(eye_to_center_grid, size)
    mask = None
    if eye_to_center_mask is not None:
        mask = resize_mask(eye_to_center_mask, size)
    outputs = []
    validities = []
    for eye in range(2):
        eye_mask = None if mask is None else mask[:, eye]
        output, valid = masked_grid_sample(
            eye_values[:, eye], grid[:, eye], eye_mask
        )
        outputs.append(output)
        validities.append(valid)
    return torch.stack(outputs, 1), torch.stack(validities, 1)


def gather_center_to_eyes(
    center: Tensor,
    center_to_eye_grid: Tensor,
    center_to_eye_mask: Optional[Tensor] = None,
    *,
    eye_size: Optional[Tuple[int, int]] = None,
) -> Tuple[Tensor, Tensor]:
    """Gather one centered field back into the two eye coordinate systems."""

    if center.ndim != 4:
        raise ValueError("center must be [B,C,H,W]")
    batch, channels, height, width = center.shape
    size = eye_size or center_to_eye_grid.shape[2:4]
    grid = resize_grid(center_to_eye_grid, size)
    mask = None
    if center_to_eye_mask is not None:
        mask = resize_mask(center_to_eye_mask, size)
    # Match OIDN's batched device execution: the two eye gathers share one
    # grid-sample launch instead of dispatching two tiny, serial kernels.  The
    # expanded center preserves exactly the same per-eye interpolation
    # semantics; a backend may materialize the following reshape.
    expanded = center[:, None].expand(-1, 2, -1, -1, -1)
    flat_center = expanded.reshape(batch * 2, channels, height, width)
    flat_grid = grid.reshape(batch * 2, *grid.shape[2:])
    flat_mask = None
    if mask is not None:
        flat_mask = mask.reshape(batch * 2, *mask.shape[2:])
    output, valid = masked_grid_sample(flat_center, flat_grid, flat_mask)
    return (
        output.reshape(batch, 2, channels, *size),
        valid.reshape(batch, 2, 1, *size),
    )


@fp32_geometry_transfer
def depth_aware_splat(
    values: Tensor,
    forward_grid: Tensor,
    depth: Tensor,
    mask: Optional[Tensor] = None,
    *,
    output_size: Optional[Tuple[int, int]] = None,
    depth_epsilon: float = 1.0e-6,
    return_support: bool = False,
) -> Tuple[Tensor, Tensor] | Tuple[Tensor, Tensor, Tensor]:
    """Bilinearly splat one or more sources with a hard z winner.

    Args:
        values: ``[B,S,C,H,W]`` or ``[B,C,H,W]`` source values.
        forward_grid: ``[B,S,H,W,2]`` or ``[B,H,W,2]`` destination coordinates.
        depth: ``[B,S,1,H,W]`` or ``[B,1,H,W]``; smaller positive values win.
        mask: optional source validity with the same leading layout as depth.

    Equal-depth contributors are averaged using their bilinear weights.  This
    makes two exact observations of the same surface deterministic while a
    genuinely nearer surface fully occludes a farther one.  ``return_support``
    additionally returns the post-z-test accumulated bilinear/mask weight as
    ``[B,1,H,W]`` without changing the historical two-value default API.
    """

    squeeze_source = values.ndim == 4
    if squeeze_source:
        values = values.unsqueeze(1)
        forward_grid = forward_grid.unsqueeze(1)
        depth = depth.unsqueeze(1)
        if mask is not None:
            mask = mask.unsqueeze(1)
    if values.ndim != 5:
        raise ValueError("values must be [B,S,C,H,W] or [B,C,H,W]")
    batch, sources, channels, in_h, in_w = values.shape
    if forward_grid.shape != (batch, sources, in_h, in_w, 2):
        raise ValueError(
            "forward_grid shape must match values spatial/source dimensions"
        )
    if depth.shape != (batch, sources, 1, in_h, in_w):
        raise ValueError("depth must be [B,S,1,H,W]")
    if mask is not None and mask.shape != depth.shape:
        raise ValueError("mask must have the same shape as depth")

    out_h, out_w = output_size or (in_h, in_w)
    pixel_count = out_h * out_w
    dtype = values.dtype
    device = values.device

    grid = forward_grid.to(dtype=dtype)
    gx = ((grid[..., 0] + 1.0) * out_w - 1.0) * 0.5
    gy = ((grid[..., 1] + 1.0) * out_h - 1.0) * 0.5
    x0 = torch.floor(gx)
    y0 = torch.floor(gy)
    fx = gx - x0
    fy = gy - y0

    value_flat = values.permute(0, 1, 3, 4, 2).reshape(-1, channels)
    depth_flat = depth.reshape(-1).to(dtype=dtype)
    if mask is None:
        mask_flat = torch.ones_like(depth_flat)
    else:
        mask_flat = mask.reshape(-1).to(dtype=dtype).clamp(0.0, 1.0)
    finite_source = (
        torch.isfinite(gx)
        & torch.isfinite(gy)
        & torch.isfinite(depth[:, :, 0])
        & (depth[:, :, 0] >= 0)
    ).reshape(-1)

    samples_per_batch = sources * in_h * in_w
    batch_index = (
        torch.arange(batch, device=device)
        .view(batch, 1)
        .expand(batch, samples_per_batch)
        .reshape(-1)
    )

    destination_indices = []
    candidate_depths = []
    candidate_weights = []
    candidate_values = []
    for ox, oy, weight in (
        (0, 0, (1.0 - fx) * (1.0 - fy)),
        (1, 0, fx * (1.0 - fy)),
        (0, 1, (1.0 - fx) * fy),
        (1, 1, fx * fy),
    ):
        px = x0.to(torch.long) + ox
        py = y0.to(torch.long) + oy
        spatial_valid = (
            (px >= 0) & (px < out_w) & (py >= 0) & (py < out_h)
        ).reshape(-1)
        corner_weight = weight.reshape(-1).to(dtype=dtype)
        valid = finite_source & spatial_valid & (mask_flat > 0) & (
            corner_weight > 0
        )
        local_index = (py.clamp(0, out_h - 1) * out_w + px.clamp(0, out_w - 1))
        global_index = batch_index * pixel_count + local_index.reshape(-1)
        destination_indices.append(global_index)
        candidate_depths.append(
            torch.where(valid, depth_flat, torch.full_like(depth_flat, float("inf")))
        )
        candidate_weights.append(
            torch.where(valid, corner_weight * mask_flat, torch.zeros_like(corner_weight))
        )
        candidate_values.append(value_flat)

    index = torch.cat(destination_indices, dim=0)
    candidate_depth = torch.cat(candidate_depths, dim=0)
    weight = torch.cat(candidate_weights, dim=0)
    source_value = torch.cat(candidate_values, dim=0)

    min_depth = torch.full(
        (batch * pixel_count,), float("inf"), device=device, dtype=dtype
    )
    if not hasattr(min_depth, "scatter_reduce_"):
        raise RuntimeError("depth_aware_splat requires torch.scatter_reduce_")
    min_depth.scatter_reduce_(
        0, index, candidate_depth, reduce="amin", include_self=True
    )
    winner = torch.isfinite(candidate_depth) & (
        candidate_depth <= min_depth[index] + depth_epsilon
    )
    winner_weight = weight * winner.to(dtype=dtype)

    numerator = values.new_zeros(batch * pixel_count, channels)
    numerator.scatter_add_(
        0,
        index[:, None].expand(-1, channels),
        source_value * winner_weight[:, None],
    )
    denominator = values.new_zeros(batch * pixel_count)
    denominator.scatter_add_(0, index, winner_weight)
    valid = denominator > 0
    output = numerator / denominator.clamp_min(torch.finfo(dtype).eps)[:, None]
    output = torch.where(valid[:, None], output, torch.zeros_like(output))
    output = output.reshape(batch, out_h, out_w, channels).permute(0, 3, 1, 2)
    valid_mask = valid.reshape(batch, 1, out_h, out_w).to(dtype=dtype)
    if return_support:
        support = denominator.reshape(batch, 1, out_h, out_w)
        return output, valid_mask, support
    return output, valid_mask


__all__ = [
    "depth_aware_splat",
    "gather_center_to_eyes",
    "gather_eyes_to_center",
    "masked_grid_sample",
    "warp_other_to_target",
]
