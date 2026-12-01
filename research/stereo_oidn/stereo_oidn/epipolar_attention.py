"""Geometry-guided attention from a target pixel to direct other-eye samples."""

import math

import torch
from torch import nn
import torch.nn.functional as F

from .epinaf_blocks import LayerNorm2d, validate_cross_eye_mode
from .epipolar_geometry import EpipolarLevel, _grid_in_bounds, _sample


class GeometryGuidedEpipolarAttention(nn.Module):
    def __init__(self, channels, *, num_heads=4, window_radius=2, step=1.0, geo_hidden=16, fp32_sampling=False):
        super().__init__()
        if num_heads < 1 or channels < 1 or channels % num_heads:
            raise ValueError("channels must be a positive multiple of num_heads")
        if type(window_radius) is not int or window_radius < 0 or not math.isfinite(step) or step <= 0:
            raise ValueError("expected a nonnegative integer window_radius and positive finite step")
        if geo_hidden < 1:
            raise ValueError("geo_hidden must be positive")
        self.channels = channels
        self.num_heads = num_heads
        self.window_radius = window_radius
        self.step = step
        self.fp32_sampling = fp32_sampling
        self.norm = LayerNorm2d(channels)
        self.qkv_proj = nn.Conv2d(channels, 3 * channels, 1)
        self.geo_bias = nn.Sequential(nn.Linear(4, geo_hidden), nn.ReLU(), nn.Linear(geo_hidden, num_heads))
        self.self_bias = nn.Parameter(torch.ones(num_heads))
        self.out_proj = nn.Conv2d(channels, channels, 1)
        self.beta = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def _cross_tokens(self, key, val, source_ok, level, normals, pair_shape):
        n, _, h, w = key.shape
        offsets = torch.arange(-self.window_radius, self.window_radius + 1, device=key.device, dtype=torch.float32)
        epipolar_dir = level.epipolar_dir.float().flatten(0, 1)
        dir_ok = epipolar_dir.square().sum(dim=-1) > 0  # [N, H, W]; false on degenerate/zero-baseline
        grid = level.grid.float().flatten(0, 1)[:, None] + (
            offsets.view(1, -1, 1, 1, 1) * self.step
        ) * epipolar_dir[:, None]
        target_valid = level.valid.flatten(0, 1) > .5
        # On degenerate epipolar lines, keep only the central offset (0) so the
        # central token is not duplicated in the softmax denominator.
        noncentral = (offsets != 0).view(1, -1, 1, 1)
        candidate = target_valid.expand(-1, len(offsets), -1, -1) & (~noncentral | dir_ok[:, None])
        has_reflection = level.reflection_grid is not None
        if has_reflection:
            grid = torch.cat((grid, level.reflection_grid.float().flatten(0, 1)[:, None]), dim=1)
            # Reflection validity is independent of primary-surface on-screen projection.
            candidate = torch.cat((candidate, level.reflection_valid.flatten(0, 1) > .5), dim=1)
            offsets = F.pad(offsets, (0, 1))
        candidates = grid.shape[1]
        candidate = candidate & _grid_in_bounds(grid)
        grid = torch.where(candidate[..., None], grid, 2.0).reshape(n, candidates * h, w, 2)

        def other(value):
            return value.unflatten(0, pair_shape).flip(1).flatten(0, 1)

        # Pack K, V, and source_ok into a single bilinear grid_sample call without
        # injecting NaNs; bilinear support == 1 requires all 4 corners to be valid.
        kv_dtype = key.dtype
        other_pack = other(torch.cat((key, val, source_ok.to(kv_dtype)), dim=1))
        if self.fp32_sampling:
            other_pack = other_pack.float()
        sampled_pack = _sample(other_pack, grid.to(other_pack.dtype), "bilinear").float().unflatten(2, (candidates, h))
        sampled_kv = sampled_pack[:, :-1]
        valid_support = sampled_pack[:, -1] >= 1.0 - 1e-4

        geom = torch.cat((level.other_depth.float(), level.other_surface_valid.float()), dim=2).flatten(0, 1)
        depth, surface = _sample(geom, grid, "nearest").reshape(n, 2, candidates, h, w).unbind(1)
        candidate &= (surface > .5) & (depth > 0) & torch.isfinite(depth) & valid_support

        predicted = level.predicted_other_depth.float().flatten(0, 1)
        # Only primary epipolar candidates compare against predicted_other_depth.
        if has_reflection:
            primary_mask = torch.ones((1, candidates, 1, 1), device=key.device, dtype=torch.bool)
            primary_mask[:, -1] = False
            pred_ok = (~primary_mask) | ((predicted >= 0) & torch.isfinite(predicted))
        else:
            primary_mask = None
            pred_ok = (predicted >= 0) & torch.isfinite(predicted)
        candidate &= pred_ok

        depth = torch.where(candidate, depth, 0.0)
        predicted_safe = torch.where(candidate, predicted, 0.0)
        signed = ((depth + 1e-4) / (predicted_safe + 1e-4)).log().clamp(-4.0, 4.0)
        if primary_mask is not None:
            # Virtual reflection point need not share primary G-buffer depth.
            signed = torch.where(primary_mask, signed, 0.0)

        mismatch = torch.zeros_like(signed)
        if normals is not None:
            target = normals.float().flatten(0, 1)
            target_finite = torch.isfinite(target).all(1, keepdim=True)
            target = torch.where(target_finite, target, 0.0)
            target_norm = target.square().sum(1, keepdim=True).sqrt()
            target_has_normal = target_norm >= 1e-3
            target_unit = target / target_norm.clamp_min(1e-6)
            source_n = _sample(other(target_unit), grid, "bilinear").unflatten(2, (candidates, h))
            source_norm = source_n.square().sum(1, keepdim=True).sqrt()
            source_has_normal = (source_norm >= 1e-3).squeeze(1)
            source_unit = source_n / source_norm.clamp_min(1e-6)
            dot = (target_unit.unsqueeze(2) * source_unit).sum(1)
            mismatch = torch.where(target_has_normal & source_has_normal, 1.0 - dot.clamp(-1.0, 1.0), 0.0)

        norm_offset = offsets.view(1, candidates, 1, 1).expand_as(signed) / max(self.window_radius, 1)
        compatibility = torch.stack((signed, signed.abs(), mismatch, norm_offset), dim=-1)
        first, activation, last = self.geo_bias
        hidden = activation(F.linear(compatibility, first.weight.float(), first.bias.float()))
        bias = F.linear(hidden, last.weight.float(), last.bias.float())
        sampled_kv = torch.where(candidate[:, None], sampled_kv, 0.0)
        return (*sampled_kv.chunk(2, dim=1), bias.movedim(-1, 1), candidate)

    def forward(
        self, feat, level: EpipolarLevel | None, *, normals=None,
        source_valid=None, cross_eye_mode="stereo", return_debug=False,
    ):
        validate_cross_eye_mode(cross_eye_mode)
        if feat.ndim != 5 or feat.shape[1:3] != (2, self.channels):
            raise ValueError(f"feat must be [B,2,{self.channels},H,W]")
        if cross_eye_mode == "stereo" and level is None:
            raise ValueError("stereo attention requires an EpipolarLevel")
        _, _, c, h, w = feat.shape
        flat = feat.flatten(0, 1)
        finite = torch.isfinite(flat).all(1, keepdim=True)
        clean = torch.where(finite, flat, 0.0)
        source_ok = finite if source_valid is None else (finite & (source_valid.flatten(0, 1) > .5))
        normalized = self.norm(clean)
        q, k, val = self.qkv_proj(normalized).chunk(3, dim=1)
        if cross_eye_mode == "target-only":
            # The softmax of one self token is exactly one.
            aggregate = val
            if return_debug:
                weights = val.new_ones((len(flat), self.num_heads, 1, h, w), dtype=torch.float32)
                candidate = torch.empty((len(flat), 0, h, w), device=val.device, dtype=torch.bool)
        else:
            with torch.autocast(device_type=feat.device.type, enabled=False):
                other_k, other_v, geo_bias, candidate = self._cross_tokens(
                    k, val, source_ok, level, normals, feat.shape[:2],
                )
                per_head = (self.num_heads, c // self.num_heads)
                query = q.float().unflatten(1, per_head)
                scale = per_head[1] ** -.5
                self_logit = (query * k.float().unflatten(1, per_head)).sum(dim=2) * scale
                self_logit = self_logit + self.self_bias.float().view(1, -1, 1, 1)
                other_logits = (query.unsqueeze(3) * other_k.unflatten(1, per_head)).sum(dim=2) * scale + geo_bias
                other_logits = other_logits.masked_fill(~candidate[:, None], -torch.inf)
                weights = torch.cat((self_logit.unsqueeze(2), other_logits), dim=2).softmax(dim=2)
                attended = (other_v.unflatten(1, per_head) * weights[:, :, None, 1:]).sum(dim=3)
                aggregate = (val.float().unflatten(1, per_head) * weights[:, :, None, 0] + attended).flatten(1, 2)
                aggregate = aggregate.to(val.dtype)
        out = clean + self.beta.to(feat.dtype) * self.out_proj(aggregate).to(feat.dtype)
        out = out.unflatten(0, feat.shape[:2])
        if return_debug:
            return out, {
                "weights": weights.unflatten(0, feat.shape[:2]),
                "cross_valid": candidate.unflatten(0, feat.shape[:2]),
            }
        return out
