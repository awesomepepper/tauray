"""H2 LS-D: post-gather native pool1 bypass, before native H1 upsample.

One shared center trunk and one shared 96 -> 64 -> 64 direct fusion.
The final convolution is signed; Dirac initialization preserves base H2.
"""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from .scf_h2_model import H2StereoCenterFusionOIDN
from .scf_model import importance_splat
from .scf_geometry import SCFGeometry

MODEL_ID = 'centered-trunk-h2-h2-scf-local-direct-splat'


class H2LocalSkipDirectOIDN(H2StereoCenterFusionOIDN):
    @property
    def local_skip_scales(self):
        return (1, 2)

    def __init__(self, mono=None, activation_checkpointing=True):
        super().__init__(mono)
        self.activation_checkpointing = activation_checkpointing
        self.local_fusion = nn.Sequential(
            nn.Conv2d(96, 64, 3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1))
        for layer in (self.local_fusion[0], self.local_fusion[2]):
            nn.init.dirac_(layer.weight)
            nn.init.zeros_(layer.bias)

    def _run(self, fn, *args):
        if self.training and torch.is_grad_enabled() and self.activation_checkpointing:
            return checkpoint(fn, *args, use_reentrant=False)
        return fn(*args)

    def _front(self, value):
        return self.mono.encode_to_pool1(value)['pool1']

    def _trunk(self, center):
        return self.mono.run_pool1_to_h2_compact(center)

    def _fuse_native_h2(self, returned, local_pool1):
        if (returned.ndim != 4 or local_pool1.ndim != 4 or
                returned.shape[1] != 64 or local_pool1.shape[1] != 32 or
                returned.shape[0] != local_pool1.shape[0] or
                returned.shape[2:] != local_pool1.shape[2:]):
            raise ValueError('Expected aligned native-eye H2 features: 64 + 32 channels')
        return self.local_fusion(torch.cat((returned, local_pool1), 1))

    def forward(self, value, geometry=None, *, return_debug=False, route_mode='splat'):
        if route_mode != 'splat':
            raise ValueError('SCF-H2 LS-D requires splat routing')
        if not isinstance(geometry, SCFGeometry) or geometry.schema not in (
                'scf-physical-center-v1', 'scf-wide-canvas-v2'):
            raise ValueError('SCF-H2 LS-D requires physical depth/camera geometry')
        if value.ndim != 5 or value.shape[1:3] != (2, 9):
            raise ValueError('Expected [B,2,9,H,W]')
        b, _, _, h, w = value.shape
        if (h, w) != geometry.image_size or h % 16 or w % 16:
            raise ValueError('Unaligned input/geometry')
        ch, cw = geometry.center_size or (h, w)
        if ch % 16 or cw % 16:
            raise ValueError('Unaligned center canvas')
        source = geometry.levels[2]
        if source.grid.shape != (b, 2, h // 2, w // 2, 2):
            raise ValueError('H2 requires native scale-2 geometry')
        local = self._run(self._front, value.flatten(0, 1))
        ratio = source.grid.new_tensor((cw / w, ch / h))
        inputs = torch.cat((torch.log1p(source.center_depth.clamp_min(0)) / 16,
                            source.visibility,
                            (source.grid * ratio).movedim(-1, 2).clamp(-1, 1)), 2)
        logits = 12 * torch.tanh(self._run(self.source_importance,
                                         inputs.flatten(0, 1).to(local.dtype)))

        def splat(f, g, v, l):
            kwargs = {'output_size': (ch // 2, cw // 2)} if geometry.schema == 'scf-wide-canvas-v2' else {}
            routed, support = importance_splat(f, g, v, l, **kwargs)
            return routed.to(f.dtype), support.to(f.dtype)

        routed, support = self._run(splat, local, source.grid.flatten(0, 1),
                                    source.valid.flatten(0, 1), logits)
        center, coverage = self._run(self.center_fusion,
                                     routed.reshape(b, 2, 32, ch // 2, cw // 2),
                                     support.reshape(b, 2, 1, ch // 2, cw // 2))
        center_h2 = self._run(self._trunk, center)

        def gather(feature, cov, grid, mask):
            with torch.autocast(device_type=value.device.type, enabled=False):
                s = F.grid_sample(cov.float(), grid.float(), align_corners=False) * mask.float()
                r = F.grid_sample(feature.float(), grid.float(), align_corners=False) * mask.float() * (s > 0)
            return r.to(feature.dtype), s

        outputs, supports = [], []
        for eye in range(2):
            r, s = self._run(gather, center_h2, coverage, source.grid[:, eye], source.valid[:, eye])
            r = self._run(self._fuse_native_h2, r, local.reshape(b, 2, 32, h // 2, w // 2)[:, eye])
            outputs.append(self._run(self.mono.decode_h2_to_output_compact, r, value[:, eye]))
            supports.append(s)
        output = torch.stack(outputs, 1)
        if not return_debug:
            return output
        return output, dict(path='scf-h2-local-direct-v1', source_scale=2, return_scale=2,
                            source_channels=32, return_channels=64, source_valid=source.valid,
                            center_feature=center, center_support=coverage,
                            returned_support=torch.stack(supports, 1), center_trunk_batch=b,
                            private_deep_trunks=0, gather_after='dec_conv2b_relu',
                            upsample_space='native-eye', native_skip='pool1-32ch,raw-input-9ch',
                            local_fusion='post-gather native-eye 96-64-64 direct signed',
                            local_fusion_residual=False)
