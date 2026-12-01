"""H1 LocalSkip-Direct: native enc1 bypass after full-resolution gather.

Gathered H1x64 + native enc_conv1/ReLU H1x32 -> concat96 -> 3x3/64
-> ReLU -> 3x3/64, signed output. No added residual or private trunk.
Identity-center initialization preserves the base H1 initial function.
"""
import torch
from torch import nn
from .scf_h1_model import H1StereoCenterFusionOIDN

MODEL_ID = 'centered-trunk-h1-h1-scf-local-direct-splat'


class H1LocalSkipDirectOIDN(H1StereoCenterFusionOIDN):
    local_skip_scales = (1,)

    def __init__(self, mono=None, activation_checkpointing=True):
        super().__init__(mono, activation_checkpointing)
        self.local_fusion = nn.Sequential(
            nn.Conv2d(96, 64, 3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1))
        for layer in (self.local_fusion[0], self.local_fusion[2]):
            nn.init.dirac_(layer.weight)
            nn.init.zeros_(layer.bias)

    def _fuse_native_h1(self, returned, local_enc1):
        if (returned.ndim != 4 or local_enc1.ndim != 4 or
                returned.shape[1] != 64 or local_enc1.shape[1] != 32 or
                returned.shape[0] != local_enc1.shape[0] or
                returned.shape[2:] != local_enc1.shape[2:]):
            raise ValueError('Expected aligned native-eye H1 features: 64 + 32 channels')
        return self.local_fusion(torch.cat((returned, local_enc1), dim=1))

    def forward(self, value, geometry=None, *, return_debug=False, route_mode='splat'):
        result = super().forward(value, geometry, return_debug=return_debug, route_mode=route_mode)
        if not return_debug:
            return result
        output, debug = result
        debug.update(path='scf-h1-local-direct-v1',
                     native_skip='enc_conv1_relu-32ch,raw-input-9ch',
                     local_fusion='post-gather native-eye 96-64-64 direct signed',
                     local_fusion_residual=False)
        return output, debug
