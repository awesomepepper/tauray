"""Full-resolution stereo affinity filtering with an H2 kernel predictor."""

import math

import torch
from torch import nn
import torch.nn.functional as F

from .epinaf_blocks import SimpleGate, validate_cross_eye_mode
from .epipolar_geometry import EpipolarLevel, _sample, conservative_direct_valid


def _bounded_bilinear_rgb(source, grid):
    """Bilinear interpolation with exact constant preservation and tap bounds."""
    h, w = source.shape[-2:]
    px, py = grid.clamp(-1, 1).unbind(-1)
    px = ((px + 1) * (w / 2) - .5).clamp(0, w - 1)
    py = ((py + 1) * (h / 2) - .5).clamp(0, h - 1)
    x, y = px.floor().long(), py.floor().long()
    fx, fy = (px - x).unsqueeze(1), (py - y).unsqueeze(1)
    x1, y1 = (x + 1).clamp_max(w - 1), (y + 1).clamp_max(h - 1)
    flat = source.flatten(2)

    def gather(ix, iy):
        index = (iy * w + ix).flatten(1)[:, None].expand(-1, 3, -1)
        return flat.gather(2, index).reshape_as(source)

    def lerp(a, b, fraction):
        return torch.lerp(a, b, fraction).clamp(min=torch.minimum(a, b), max=torch.maximum(a, b))

    return lerp(lerp(gather(x, y), gather(x1, y), fx), lerp(gather(x, y1), gather(x1, y1), fx), fy)


class StereoAffinityKernelHead(nn.Module):
    def __init__(
        self, in_channels, *, raw_channels=9, embed_dim=8, hidden_channels=48,
        use_residual=True, residual_bound=0.25,
    ):
        super().__init__()
        if min(in_channels, embed_dim, hidden_channels) < 1 or raw_channels < 3:
            raise ValueError("expected positive feature, embedding and hidden sizes and at least three raw channels")
        if not math.isfinite(residual_bound) or residual_bound < 0:
            raise ValueError("residual_bound must be finite and nonnegative")
        self.in_channels = in_channels
        self.raw_channels = raw_channels
        self.embed_dim = embed_dim
        self.use_residual = use_residual
        self.residual_bound = residual_bound
        self.predict_in = nn.Conv2d(in_channels + 4 * raw_channels, 2 * hidden_channels, 3, padding=1)
        self.gate = SimpleGate()
        self.predict_out = nn.Conv2d(hidden_channels, 4 * (embed_dim + 1 + 3 * use_residual), 1)
        if use_residual:
            with torch.no_grad():
                self.predict_out.weight[-12:].zero_()
                self.predict_out.bias[-12:].zero_()
        self.raw_depth_penalty = nn.Parameter(torch.tensor(math.log(math.expm1(2.0))))
        self.self_bias = nn.Parameter(torch.tensor(0.5))
        self.cross_bias = nn.Parameter(torch.tensor(0.0))

    @property
    def depth_penalty(self):
        return F.softplus(self.raw_depth_penalty.float())

    def _cross_tap(self, rgb, embed, inv_temp, source_valid, level, pair_shape):
        # Conservative 4-tap bilinear depth, surface, and source-finiteness check:
        # every nonzero bilinear corner must pass so occluder color cannot bleed.
        valid = conservative_direct_valid(
            level, source_valid=source_valid.unflatten(0, pair_shape),
        ).flatten(0, 1)
        grid = level.grid.float().flatten(0, 1)
        grid = torch.where(valid.movedim(1, -1), grid, 2.0)

        source = torch.cat((embed, rgb), dim=1).unflatten(0, pair_shape).flip(1).flatten(0, 1)
        sampled = _sample(source, grid, "bilinear")
        other_embed, other_rgb = sampled.split((self.embed_dim, 3), dim=1)
        if not self.use_residual:
            other_rgb = _bounded_bilinear_rgb(source[:, -3:], grid)
        other_embed = torch.where(valid, other_embed, 0.0)
        other_rgb = torch.where(valid, other_rgb, 0.0)

        other_depth = _sample(level.other_depth.float().flatten(0, 1), grid, "nearest")
        predicted = level.predicted_other_depth.float().flatten(0, 1)
        depth = torch.where(valid, other_depth, 0.0)
        predicted = torch.where(valid, predicted, 0.0)
        dlogz = ((depth + 1e-4).log() - (predicted + 1e-4).log()).abs()
        distance = (embed - other_embed).square().sum(1, keepdim=True)
        logit = -inv_temp * distance - self.depth_penalty * dlogz + self.cross_bias.float()
        return other_rgb, logit, valid

    def _filter(self, rgb, embed, inv_temp, rgb_valid, dilation, cross=None):
        h, w = rgb.shape[-2:]
        pad = (dilation,) * 4
        # Use BF16 on CUDA for the 8-channel embedding reads (same FP32 exponent
        # range -> zero overflow risk, half the memory bandwidth), keeping logits,
        # exponentials, and RGB accumulation strictly in FP32.
        use_bf16 = embed.is_cuda and torch.cuda.is_bf16_supported()
        embed_d = embed.bfloat16() if use_bf16 else embed
        padded_embed = F.pad(embed_d, pad)
        padded_rgb = F.pad(rgb, pad)
        padded_valid = F.pad(rgb_valid, pad)

        # Two-pass max-subtracted softmax avoids rescaling the 3-channel numerator
        # on every tap while keeping exact constant-color preservation via (color - rgb).
        center = self.self_bias.float().expand_as(inv_temp).masked_fill(~rgb_valid, -torch.inf)
        maximum = center
        taps = []
        for dy in (0, dilation, 2 * dilation):
            for dx in (0, dilation, 2 * dilation):
                if dy == dx == dilation:
                    continue
                window = (..., slice(dy, dy + h), slice(dx, dx + w))
                distance = (embed_d - padded_embed[window]).square().sum(dim=1, keepdim=True).float()
                valid = padded_valid[window]
                logit = (-inv_temp * distance).masked_fill(~valid, -torch.inf)
                maximum = torch.maximum(maximum, logit)
                taps.append((padded_rgb[window], logit, valid))
        if cross is not None:
            color, logit, valid = cross
            logit = logit.masked_fill(~valid, -torch.inf)
            maximum = torch.maximum(maximum, logit)
            taps.append((color, logit, valid))

        has_support = torch.isfinite(maximum)
        maximum = torch.where(has_support, maximum, 0.0)
        denominator = (center - maximum).exp()
        numerator = torch.zeros_like(rgb)
        if not self.use_residual:
            lower = torch.where(rgb_valid, rgb, torch.inf)
            upper = torch.where(rgb_valid, rgb, -torch.inf)
        for color, logit, valid in taps:
            weight = (logit - maximum).exp()
            numerator = torch.addcmul(numerator, weight, color - rgb)
            denominator = denominator + weight
            if not self.use_residual:
                lower = torch.minimum(lower, torch.where(valid, color, torch.inf))
                upper = torch.maximum(upper, torch.where(valid, color, -torch.inf))

        out = rgb + numerator / denominator.clamp_min(1.0)
        if not self.use_residual:
            out = torch.where(has_support, out.clamp(min=lower, max=upper), 0.0)
        else:
            out = torch.where(has_support, out, 0.0)
        return out, has_support

    def forward(
        self, h2_feat, raw, level1: EpipolarLevel | None = None, *,
        cross_eye_mode="stereo", raw_finite=None, raw_unshuffled=None,
    ):
        validate_cross_eye_mode(cross_eye_mode)
        if raw.ndim != 5 or raw.shape[1:3] != (2, self.raw_channels):
            raise ValueError(f"raw must be [B,2,{self.raw_channels},H,W]")
        if cross_eye_mode == "stereo" and level1 is None:
            raise ValueError("stereo affinity head requires a scale-1 EpipolarLevel")
        b, _, _, h, w = raw.shape
        if h % 2 or w % 2 or h2_feat.shape != (b, 2, self.in_channels, h // 2, w // 2):
            raise ValueError("h2_feat must be paired features at half the raw resolution")
        raw_flat = raw.flatten(0, 1)
        if raw_finite is None:
            raw_finite_flat = torch.isfinite(raw_flat)
            clean_raw = torch.where(raw_finite_flat, raw_flat, 0.0)
        else:
            raw_finite_flat = raw_finite.flatten(0, 1) & torch.isfinite(raw_flat)
            clean_raw = torch.where(raw_finite_flat, raw_flat, 0.0)
        feat = h2_feat.flatten(0, 1)
        feat_finite = torch.isfinite(feat)
        feat = torch.where(feat_finite, feat, 0.0)
        unshuffled = (
            F.pixel_unshuffle(clean_raw.to(feat.dtype), 2)
            if raw_unshuffled is None
            else raw_unshuffled.to(feat.dtype)
        )
        joined = torch.cat((feat, unshuffled), dim=1)
        hidden = self.predict_in(joined)

        # Evaluate SimpleGate and output projection in FP32 so large activations
        # cannot overflow FP16 before pixel_shuffle / affinity filtering.
        with torch.autocast(device_type=raw.device.type, enabled=False):
            gated = self.gate(hidden.float())
            params = F.pixel_shuffle(
                F.conv2d(gated, self.predict_out.weight.float(), self.predict_out.bias.float()), 2,
            )
            embed = params[:, :self.embed_dim]
            inv_temp = F.softplus(params[:, self.embed_dim:self.embed_dim + 1]) + 0.1
            rgb_valid = raw_finite_flat[:, :3].all(1, keepdim=True)
            source_valid = raw_finite_flat.all(1, keepdim=True) & feat_finite_to_full(feat_finite)
            rgb = torch.where(rgb_valid, clean_raw[:, :3], 0.0).float()
            cross = None
            if cross_eye_mode == "stereo":
                cross = self._cross_tap(rgb, embed, inv_temp, source_valid, level1, (b, 2))
            filtered, support = self._filter(rgb, embed, inv_temp, rgb_valid, 1, cross)
            filtered, _ = self._filter(filtered, embed, inv_temp, support, 2)
            if self.use_residual:
                filtered = filtered + self.residual_bound * params[:, -3:].tanh()
        return filtered.unflatten(0, (b, 2))


def feat_finite_to_full(feat_finite):
    """Expand H2 feature finiteness to H1 so corrupt H2 cells cannot guide cross-eye taps."""
    cell_ok = feat_finite.all(dim=1, keepdim=True).float()
    return F.interpolate(cell_ok, scale_factor=2, mode="nearest") > .5
