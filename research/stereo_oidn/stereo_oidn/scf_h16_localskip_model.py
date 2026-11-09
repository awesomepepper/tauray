"""H16 LocalSkip-Direct: gathered H16x96 + native pool4 H16x80.

Concat176 -> 3x3/96 -> ReLU -> 3x3/96, signed output. No added residual
or private deep trunk. Identity-center initialization preserves base H16.
"""
import torch
from torch import nn
from .scf_h16_model import H16StereoCenterFusionOIDN

MODEL_ID = 'centered-trunk-h16-h16-scf-local-direct-splat'


class H16LocalSkipDirectOIDN(H16StereoCenterFusionOIDN):
    local_skip_scales = (1, 2, 4, 8, 16)

    def __init__(self, mono=None, activation_checkpointing=True):
        super().__init__(mono, activation_checkpointing)
        self.local_fusion = nn.Sequential(
            nn.Conv2d(176, 96, 3, padding=1), nn.ReLU(),
            nn.Conv2d(96, 96, 3, padding=1))
        for layer in (self.local_fusion[0], self.local_fusion[2]):
            nn.init.dirac_(layer.weight)
            nn.init.zeros_(layer.bias)

    def _fuse_native_h16(self, returned, local_pool4):
        if (returned.ndim != 4 or local_pool4.ndim != 4 or
                returned.shape[1] != 96 or local_pool4.shape[1] != 80 or
                returned.shape[0] != local_pool4.shape[0] or
                returned.shape[2:] != local_pool4.shape[2:]):
            raise ValueError('Expected aligned native-eye H16 features: 96 + 80 channels')
        return self.local_fusion(torch.cat((returned, local_pool4), dim=1))

    def forward(self, value, geometry=None, *, return_debug=False, route_mode='splat'):
        result = super().forward(value, geometry, return_debug=return_debug, route_mode=route_mode)
        if not return_debug:return result
        output, debug = result
        debug.update(path='scf-h16-local-direct-v1',
                     native_skip='pool4-80ch,pool3-64ch,pool2-48ch,pool1-32ch,raw-input-9ch',
                     local_fusion='post-gather native-eye 176-96-96 direct signed',
                     local_fusion_residual=False)
        return output, debug
