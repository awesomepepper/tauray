"""SCF H8->H8: move both routing cuts one pooling level deeper than H4.

Source = pool3 (64ch, after enc_conv3+ReLU+pool); central skip = fused pool3.
Return = dec_conv4b+ReLU (112ch, H8), before any native-eye upsampling.
Native pool2(48ch), pool1(32ch), raw9 skips and all official tensors unchanged.
This is ordinary single-slot SCF, NOT SCF-2Slot or a resized H4 geometry grid.
"""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from .models import StereoModelBase
from .scf_model import SymmetricConcatFusion, importance_splat
from .scf_geometry import SCFGeometry

MODEL_ID='centered-trunk-h8-h8-scf-splat'


class H8StereoCenterFusionOIDN(StereoModelBase):
    centering_scale=branching_scale=8
    local_skip_scales=(1,2,4)

    def __init__(self,mono=None,activation_checkpointing=True):
        super().__init__(mono)
        self.activation_checkpointing=activation_checkpointing
        self.source_importance=nn.Sequential(nn.Conv2d(4,16,1),nn.ReLU(),nn.Conv2d(16,1,1))
        nn.init.zeros_(self.source_importance[-1].weight)
        nn.init.zeros_(self.source_importance[-1].bias)
        self.center_fusion=SymmetricConcatFusion()
        self.center_fusion.residual=nn.Sequential(nn.Conv2d(130,64,3,padding=1),nn.ReLU(),nn.Conv2d(64,64,3,padding=1))
        nn.init.zeros_(self.center_fusion.residual[-1].weight)
        nn.init.zeros_(self.center_fusion.residual[-1].bias)

    def _run(self,fn,*args):
        if self.training and torch.is_grad_enabled() and self.activation_checkpointing:
            return checkpoint(fn,*args,use_reentrant=False)
        return fn(*args)

    def _front(self,x):
        m=self.mono
        p1=m._pool(F.relu(m.enc_conv1(F.relu(m.enc_conv0(x)))))
        p2=m._pool(F.relu(m.enc_conv2(p1)))
        p3=m._pool(F.relu(m.enc_conv3(p2)))
        return p1,p2,p3

    def _trunk(self,center):
        m=self.mono
        x=m._pool(F.relu(m.enc_conv4(center)))
        x=F.relu(m.enc_conv5b(F.relu(m.enc_conv5a(x))))
        x=torch.cat((m._upsample(x),center),1)
        return F.relu(m.dec_conv4b(F.relu(m.dec_conv4a(x))))

    def _fuse_native_h8(self,returned,local_pool3):
        """Identity hook after gather; both inputs are in native-eye coordinates."""
        return returned

    def _tail(self,returned,p2,p1,raw):
        m=self.mono
        x=torch.cat((m._upsample(returned),p2),1)
        x=F.relu(m.dec_conv3b(F.relu(m.dec_conv3a(x))))
        x=torch.cat((m._upsample(x),p1),1)
        x=F.relu(m.dec_conv2b(F.relu(m.dec_conv2a(x))))
        return m.decode_h2_to_output_compact(x,raw)

    def forward(self,value,geometry=None,*,return_debug=False,route_mode='splat'):
        if route_mode!='splat':raise ValueError('SCF-H8 requires splat routing')
        if not isinstance(geometry,SCFGeometry) or geometry.schema not in ('scf-physical-center-v1','scf-wide-canvas-v2'):
            raise ValueError('SCF-H8 requires physical depth/camera geometry')
        if value.ndim!=5 or value.shape[1:3]!=(2,9):raise ValueError('Expected [B,2,9,H,W]')
        b,_,_,h,w=value.shape
        if (h,w)!=geometry.image_size or h%16 or w%16:raise ValueError('unaligned input/geometry')
        ch,cw=getattr(geometry,'center_size',None) or (h,w)
        if ch%16 or cw%16:raise ValueError('unaligned center canvas')
        source=geometry.levels[8]
        if source.grid.shape!=(b,2,h//8,w//8,2):raise ValueError('H8 maps must be built at H8 pixel centers')
        p1,p2,p3=self._run(self._front,value.flatten(0,1))
        ratio=source.grid.new_tensor((cw/w,ch/h))
        inputs=torch.cat((torch.log1p(source.center_depth.clamp_min(0))/16,
            source.visibility,(source.grid*ratio).movedim(-1,2).clamp(-1,1)),2)
        logits=12*torch.tanh(self._run(self.source_importance,inputs.flatten(0,1).to(p3.dtype)))
        def splat(f,g,v,l):
            kwargs={'output_size':(ch//8,cw//8)} if geometry.schema=='scf-wide-canvas-v2' else {}
            routed,support=importance_splat(f,g,v,l,**kwargs)
            return routed.to(f.dtype),support.to(f.dtype)
        routed,support=self._run(splat,p3,source.grid.flatten(0,1),source.valid.flatten(0,1),logits)
        center,coverage=self._run(self.center_fusion,routed.reshape(b,2,64,ch//8,cw//8),support.reshape(b,2,1,ch//8,cw//8))
        center_h8=self._run(self._trunk,center)
        def gather(feature,cov,grid,mask):
            with torch.autocast(device_type=value.device.type,enabled=False):
                s=F.grid_sample(cov.float(),grid.float(),align_corners=False)*mask.float()
                r=F.grid_sample(feature.float(),grid.float(),align_corners=False)*mask.float()*(s>0)
            return r.to(feature.dtype),s
        outputs=[];supports=[]
        for eye in range(2):
            r,s=self._run(gather,center_h8,coverage,source.grid[:,eye],source.valid[:,eye])
            r=self._run(self._fuse_native_h8,r,p3.reshape(b,2,64,h//8,w//8)[:,eye])
            outputs.append(self._run(self._tail,r,p2.reshape(b,2,48,h//4,w//4)[:,eye],
                p1.reshape(b,2,32,h//2,w//2)[:,eye],value[:,eye]));supports.append(s)
        output=torch.stack(outputs,1)
        if not return_debug:return output
        return output,dict(path='scf-h8-parallel-return-v1',source_scale=8,return_scale=8,
            source_channels=64,return_channels=112,source_valid=source.valid,source_importance=logits.reshape(b,2,1,h//8,w//8),
            center_feature=center,center_support=coverage,returned_support=torch.stack(supports,1),
            center_trunk_batch=b,private_deep_trunks=0,center_skip='fused-pool3-64ch',
            native_skip='pool2-48ch,pool1-32ch,raw-input-9ch',gather_after='dec_conv4b_relu',upsample_space='native-eye')
