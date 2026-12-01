"""H8 LocalSkip-Direct: post-gather native pool3 bypass, one central trunk.

Gathered H8x112 and native pool3 H8x64 -> concat176 -> 3x3/112 ->
ReLU -> 3x3/112, signed output. No residual addition or private deep trunk.
Identity-center initialization preserves the unmodified H8 initial function.
"""
import torch
from torch import nn
from .scf_h8_model import H8StereoCenterFusionOIDN

MODEL_ID = 'centered-trunk-h8-h8-scf-local-direct-splat'


class H8LocalSkipDirectOIDN(H8StereoCenterFusionOIDN):
    local_skip_scales = (1, 2, 4, 8)

    def __init__(self, mono=None, activation_checkpointing=True):
        super().__init__(mono, activation_checkpointing)
        self.local_fusion = nn.Sequential(
            nn.Conv2d(176, 112, 3, padding=1), nn.ReLU(),
            nn.Conv2d(112, 112, 3, padding=1))
        for layer in (self.local_fusion[0], self.local_fusion[2]):
            nn.init.dirac_(layer.weight)
            nn.init.zeros_(layer.bias)

    def _fuse_native_h8(self, returned, local_pool3):
        if (returned.ndim != 4 or local_pool3.ndim != 4 or
                returned.shape[1] != 112 or local_pool3.shape[1] != 64 or
                returned.shape[0] != local_pool3.shape[0] or
                returned.shape[2:] != local_pool3.shape[2:]):
            raise ValueError('Expected aligned native-eye H8 features: 112 + 64 channels')
        return self.local_fusion(torch.cat((returned, local_pool3), dim=1))

    def forward(self, value, geometry=None, *, return_debug=False, route_mode='splat'):
        result = super().forward(value, geometry, return_debug=return_debug, route_mode=route_mode)
        if not return_debug:
            return result
        output, debug = result
        debug.update(path='scf-h8-local-direct-v1',
                     native_skip='pool3-64ch,pool2-48ch,pool1-32ch,raw-input-9ch',
                     local_fusion='post-gather native-eye 176-112-112 direct signed',
                     local_fusion_residual=False)
        return output, debug
