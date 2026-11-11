"""SCF H2->H2: parallel level shift of SCF H4->H4.

Splat immediately after pool1 (32ch), just as H4 splats after pool2 (48ch).
Gather after dec_conv2b+ReLU (64ch), just as H4 gathers after dec_conv3b
+ReLU (96ch), before the next upsample. Central fused pool1 supplies the
official H2 decoder skip; only the full-resolution tail runs in eye space.
"""
import torch
from torch import nn
from torch.nn import functional as F
from .models import StereoModelBase
from .scf_model import StereoCenterFusionOIDN, SymmetricConcatFusion, importance_splat
from .scf_geometry import SCFGeometry

MODEL_ID = 'centered-trunk-h2-h2-scf-splat'

class H2StereoCenterFusionOIDN(StereoCenterFusionOIDN):
    centering_scale = 2
    branching_scale = 2

    @property
    def local_skip_scales(self):
        return (1,)

    def __init__(self, mono=None):
        StereoModelBase.__init__(self, mono)
        self.source_importance = nn.Sequential(nn.Conv2d(4,16,1),nn.ReLU(),nn.Conv2d(16,1,1))
        nn.init.zeros_(self.source_importance[-1].weight)
        nn.init.zeros_(self.source_importance[-1].bias)
        # Reuse the unchanged symmetric support-normalized SCF fusion rule.
        # Only feature widths change: (2*32 + 2 support) -> 32 -> 32.
        self.center_fusion = SymmetricConcatFusion()
        self.center_fusion.residual = nn.Sequential(nn.Conv2d(66,32,3,padding=1),nn.ReLU(),nn.Conv2d(32,32,3,padding=1))
        nn.init.zeros_(self.center_fusion.residual[-1].weight)
        nn.init.zeros_(self.center_fusion.residual[-1].bias)

    def forward(self, value, geometry=None, *, return_debug=False, route_mode='splat'):
        if route_mode!='splat': raise ValueError('SCF-H2 requires splat routing')
        if not isinstance(geometry,SCFGeometry) or geometry.schema not in ('scf-physical-center-v1','scf-wide-canvas-v2'):
            raise ValueError('SCF-H2 requires physical SCF geometry')
        if value.ndim!=5 or value.shape[1:3]!=(2,9): raise ValueError('Expected [B,2,9,H,W]')
        if tuple(value.shape[-2:])!=geometry.image_size or any(s%16 for s in geometry.image_size):
            raise ValueError('SCF-H2 input/geometry mismatch or unaligned input')
        b=value.shape[0]
        encoded=self.mono.encode_to_pool1(value.flatten(0,1))
        local=encoded['pool1'].reshape(b,2,32,*encoded['pool1'].shape[-2:])
        front={'input':value,'pool1':local}
        ch,cw=getattr(geometry,'center_size',None) or geometry.image_size
        if ch%16 or cw%16: raise ValueError('Center canvas must align to 16')
        source=geometry.levels[2]
        ratio=source.grid.new_tensor((cw/geometry.image_size[1],ch/geometry.image_size[0]))
        inputs=torch.cat((torch.log1p(source.center_depth.clamp_min(0))/16,
            source.visibility,(source.grid*ratio).movedim(-1,2).clamp(-1,1)),2)
        logits=12*torch.tanh(self.source_importance(inputs.flatten(0,1).to(local.dtype)))
        kwargs={'output_size':(ch//2,cw//2)} if geometry.schema=='scf-wide-canvas-v2' else {}
        routed,support=importance_splat(local.flatten(0,1),source.grid.flatten(0,1),
            source.valid.flatten(0,1),logits,**kwargs)
        routed=routed.reshape(b,2,32,ch//2,cw//2).to(local.dtype)
        support=support.reshape(b,2,1,ch//2,cw//2).to(local.dtype)
        center,coverage=self.center_fusion(routed,support)
        center_h2=self.mono.run_pool1_to_h2_compact(center)
        returned,return_support=[],[]
        with torch.autocast(device_type=value.device.type,enabled=False):
            for eye in range(2):
                grid=source.grid[:,eye].float();mask=source.valid[:,eye].float()
                s=F.grid_sample(coverage.float(),grid,align_corners=False)*mask
                r=F.grid_sample(center_h2.float(),grid,align_corners=False)
                returned.append(r*mask*(s>0));return_support.append(s)
        returned=torch.stack(returned,1).to(local.dtype)
        output,_=self._decode_h2(returned,front,return_debug=False)
        if not return_debug:return output
        return output,dict(path='scf-h2-parallel-return-v1',source_scale=2,return_scale=2,
            source_channels=32,return_channels=64,source_valid=source.valid,
            source_importance=logits.reshape(b,2,1,*local.shape[-2:]),
            center_feature=center,center_support=coverage,returned_support=torch.stack(return_support,1),
            center_trunk_batch=b,private_deep_trunks=0,h2_decoder_space='center',
            gather_after='dec_conv2b_relu',upsample_space='native-eye',native_skip='raw_input_9ch')
