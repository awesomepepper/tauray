"""SCF H->H: 32ch enc_conv1 splat, 64ch upsampled trunk gather.

The raw 9ch skip and complete dec_conv1a/b/0 remain in each eye. No RGB
warping, private deep trunk, interpolated H2 geometry, or changed OIDN tensors.
Activation recomputation changes training memory use, not the forward graph.
"""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from .models import StereoModelBase
from .scf_model import SymmetricConcatFusion, importance_splat
from .scf_geometry import SCFGeometry

MODEL_ID = 'centered-trunk-h1-h1-scf-splat'

class H1StereoCenterFusionOIDN(StereoModelBase):
    centering_scale = branching_scale = 1
    local_skip_scales = (1,)

    def __init__(self, mono=None, activation_checkpointing=True):
        super().__init__(mono)
        self.activation_checkpointing = activation_checkpointing
        self.source_importance = nn.Sequential(nn.Conv2d(4,16,1),nn.ReLU(),nn.Conv2d(16,1,1))
        nn.init.zeros_(self.source_importance[-1].weight)
        nn.init.zeros_(self.source_importance[-1].bias)
        self.center_fusion = SymmetricConcatFusion()
        self.center_fusion.residual = nn.Sequential(nn.Conv2d(66,32,3,padding=1),nn.ReLU(),nn.Conv2d(32,32,3,padding=1))
        nn.init.zeros_(self.center_fusion.residual[-1].weight)
        nn.init.zeros_(self.center_fusion.residual[-1].bias)

    def _run(self, fn, *args):
        if self.training and torch.is_grad_enabled() and self.activation_checkpointing:
            return checkpoint(fn,*args,use_reentrant=False)
        return fn(*args)

    def _front(self, x):
        return F.relu(self.mono.enc_conv1(F.relu(self.mono.enc_conv0(x))))

    def _trunk(self, center):
        return self.mono.run_pool1_to_h2_compact(F.max_pool2d(center,2,2))

    def _tail(self, returned, raw):
        x=F.relu(self.mono.dec_conv1a(torch.cat((returned,raw),1)))
        return self.mono.dec_conv0(F.relu(self.mono.dec_conv1b(x)))

    def _fuse_native_h1(self, returned, local_enc1):
        """Identity hook: gathered H1x64 and native enc_conv1/ReLU H1x32."""
        return returned

    def forward(self,value,geometry=None,*,return_debug=False,route_mode='splat'):
        if route_mode!='splat':raise ValueError('SCF-H requires splat routing')
        if not isinstance(geometry,SCFGeometry) or geometry.schema not in ('scf-physical-center-v1','scf-wide-canvas-v2'):
            raise ValueError('SCF-H requires physical depth/camera geometry')
        if value.ndim!=5 or value.shape[1:3]!=(2,9):raise ValueError('Expected [B,2,9,H,W]')
        b,_,_,h,w=value.shape
        if (h,w)!=geometry.image_size or h%16 or w%16:raise ValueError('unaligned input/geometry')
        ch,cw=getattr(geometry,'center_size',None) or (h,w)
        if ch%16 or cw%16:raise ValueError('unaligned center canvas')
        source=geometry.levels[1]
        if source.grid.shape!=(b,2,h,w,2):raise ValueError('H maps must come from full-resolution depth')
        local=self._run(self._front,value.flatten(0,1))
        ratio=source.grid.new_tensor((cw/w,ch/h))
        inputs=torch.cat((torch.log1p(source.center_depth.clamp_min(0))/16,
            source.visibility,(source.grid*ratio).movedim(-1,2).clamp(-1,1)),2)
        logits=12*torch.tanh(self._run(self.source_importance,inputs.flatten(0,1).to(local.dtype)))
        def splat(f,g,v,l):
            kwargs={'output_size':(ch,cw)} if geometry.schema=='scf-wide-canvas-v2' else {}
            routed,support=importance_splat(f,g,v,l,**kwargs)
            return routed.to(f.dtype),support.to(f.dtype)
        routed,support=self._run(splat,local,source.grid.flatten(0,1),source.valid.flatten(0,1),logits)
        center,coverage=self._run(self.center_fusion,routed.reshape(b,2,32,ch,cw),support.reshape(b,2,1,ch,cw))
        center_h2=self._run(self._trunk,center)
        def gather(feature,cov,grid,mask):
            with torch.autocast(device_type=value.device.type,enabled=False):
                # Upsample in the central coordinate system BEFORE H-level gather.
                full=F.interpolate(feature.float(),scale_factor=2,mode='nearest')
                s=F.grid_sample(cov.float(),grid.float(),align_corners=False)*mask.float()
                r=F.grid_sample(full,grid.float(),align_corners=False)*mask.float()*(s>0)
            return r.to(feature.dtype),s
        outputs=[];supports=[]
        for eye in range(2):
            r,s=self._run(gather,center_h2,coverage,source.grid[:,eye],source.valid[:,eye])
            r=self._run(self._fuse_native_h1,r,local.reshape(b,2,32,h,w)[:,eye])
            outputs.append(self._run(self._tail,r,value[:,eye]));supports.append(s)
        output=torch.stack(outputs,1)
        if not return_debug:return output
        return output,dict(path='scf-h-full-resolution-v1',source_scale=1,return_scale=1,
            source_channels=32,return_channels=64,source_valid=source.valid,
            center_feature=center,center_support=coverage,returned_support=torch.stack(supports,1),
            center_trunk_batch=b,private_deep_trunks=0,native_skip='raw-input-9ch',
            gather_after='central_H_upsample',native_tail='dec_conv1a/dec_conv1b/dec_conv0')
