"""Small NAFNet layers shared by the backbone and its stereo branches."""

import torch
from torch import nn
import torch.nn.functional as F


class LayerNorm2d(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))

    def forward(self, value):
        if value.is_cuda and value.dtype in (torch.float16, torch.bfloat16):
            # Channel-wise normalization directly in NCHW with FP32 statistics:
            # avoids movedim() transpose copies while preserving FP32 variance precision.
            mean = value.mean(dim=1, keepdim=True, dtype=torch.float32)
            centered = value - mean.to(value.dtype)
            var = centered.square().mean(dim=1, keepdim=True, dtype=torch.float32)
            inv_std = torch.rsqrt(var + 1e-6).to(value.dtype)
            weight = self.weight.to(value.dtype).view(1, -1, 1, 1)
            bias = self.bias.to(value.dtype).view(1, -1, 1, 1)
            return centered * inv_std * weight + bias
        normalized = F.layer_norm(
            value.movedim(1, -1).float(), self.weight.shape,
            self.weight.float(), self.bias.float(), eps=1e-6,
        )
        return normalized.movedim(-1, 1).to(value.dtype)


class SimpleGate(nn.Module):
    def forward(self, value):
        left, right = value.chunk(2, dim=1)
        return left * right


def validate_cross_eye_mode(mode):
    if mode not in ("stereo", "target-only"):
        raise ValueError('cross_eye_mode must be "stereo" or "target-only"')
