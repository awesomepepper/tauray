"""SCF H16->H16: native pool4 -> central bottleneck -> native decoder.

Source is enc_conv4+ReLU+pool4 (80ch). Gather follows enc_conv5b+ReLU
(96ch), BEFORE any upsampling. There is no added H32 stage. All official
mono tensors remain; native pool3/pool2/pool1/raw skips bypass routing.
"""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from .models import StereoModelBase
from .scf_model import SymmetricConcatFusion, importance_splat
from .scf_geometry import SCFGeometry

MODEL_ID='centered-trunk-h16-h16-scf-splat'


class H16StereoCenterFusionOIDN(StereoModelBase):
    centering_scale=branching_scale=16
    local_skip_scales=(1,2,4,8)

    def __init__(self,mono=None,activation_checkpointing=True):
        super().__init__(mono)
        self.activation_checkpointing=activation_checkpointing
        self.source_importance=nn.Sequential(nn.Conv2d(4,16,1),nn.ReLU(),nn.Conv2d(16,1,1))
        nn.init.zeros_(self.source_importance[-1].weight)
        nn.init.zeros_(self.source_importance[-1].bias)
        self.center_fusion=SymmetricConcatFusion()
        self.center_fusion.residual=nn.Sequential(nn.Conv2d(162,80,3,padding=1),nn.ReLU(),nn.Conv2d(80,80,3,padding=1))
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
        p4=m._pool(F.relu(m.enc_conv4(p3)))
        return p1,p2,p3,p4

    def _trunk(self,center):
        m=self.mono
        return F.relu(m.enc_conv5b(F.relu(m.enc_conv5a(center))))

    def _fuse_native_h16(self,returned,local_pool4):
        """Identity hook after gather: both tensors use native-eye H16 coordinates."""
        return returned

    def _tail(self,returned,p3,p2,p1,raw):
        m=self.mono
        x=torch.cat((m._upsample(returned),p3),1)
        x=F.relu(m.dec_conv4b(F.relu(m.dec_conv4a(x))))
        x=torch.cat((m._upsample(x),p2),1)
        x=F.relu(m.dec_conv3b(F.relu(m.dec_conv3a(x))))
        x=torch.cat((m._upsample(x),p1),1)
        x=F.relu(m.dec_conv2b(F.relu(m.dec_conv2a(x))))
        return m.decode_h2_to_output_compact(x,raw)

    def forward(self,value,geometry=None,*,return_debug=False,route_mode='splat'):
        if route_mode!='splat':raise ValueError('SCF-H16 requires splat routing')
        if not isinstance(geometry,SCFGeometry) or geometry.schema not in ('scf-physical-center-v1','scf-wide-canvas-v2'):
            raise ValueError('SCF-H16 requires physical depth/camera geometry')
        if value.ndim!=5 or value.shape[1:3]!=(2,9):raise ValueError('Expected [B,2,9,H,W]')
        b,_,_,h,w=value.shape
        if (h,w)!=geometry.image_size or h%16 or w%16:raise ValueError('unaligned input/geometry')
        ch,cw=getattr(geometry,'center_size',None) or (h,w)
        if ch%16 or cw%16:raise ValueError('unaligned center canvas')
        source=geometry.levels[16]
        if source.grid.shape!=(b,2,h//16,w//16,2):raise ValueError('H16 maps must be built at H16 pixel centers')
        p1,p2,p3,p4=self._run(self._front,value.flatten(0,1))
        ratio=source.grid.new_tensor((cw/w,ch/h))
        inputs=torch.cat((torch.log1p(source.center_depth.clamp_min(0))/16,
            source.visibility,(source.grid*ratio).movedim(-1,2).clamp(-1,1)),2)
        logits=12*torch.tanh(self._run(self.source_importance,inputs.flatten(0,1).to(p4.dtype)))
        def splat(f,g,v,l):
            kwargs={'output_size':(ch//16,cw//16)} if geometry.schema=='scf-wide-canvas-v2' else {}
            routed,support=importance_splat(f,g,v,l,**kwargs)
            return routed.to(f.dtype),support.to(f.dtype)
        routed,support=self._run(splat,p4,source.grid.flatten(0,1),source.valid.flatten(0,1),logits)
        center,coverage=self._run(self.center_fusion,routed.reshape(b,2,80,ch//16,cw//16),support.reshape(b,2,1,ch//16,cw//16))
        center_h16=self._run(self._trunk,center)
        def gather(feature,cov,grid,mask):
            with torch.autocast(device_type=value.device.type,enabled=False):
                s=F.grid_sample(cov.float(),grid.float(),align_corners=False)*mask.float()
                r=F.grid_sample(feature.float(),grid.float(),align_corners=False)*mask.float()*(s>0)
            return r.to(feature.dtype),s
        outputs=[];supports=[]
        for eye in range(2):
            r,s=self._run(gather,center_h16,coverage,source.grid[:,eye],source.valid[:,eye])
            r=self._run(self._fuse_native_h16,r,p4.reshape(b,2,80,h//16,w//16)[:,eye])
            outputs.append(self._run(self._tail,r,p3.reshape(b,2,64,h//8,w//8)[:,eye],
                p2.reshape(b,2,48,h//4,w//4)[:,eye],p1.reshape(b,2,32,h//2,w//2)[:,eye],value[:,eye]))
            supports.append(s)
        output=torch.stack(outputs,1)
        if not return_debug:return output
        return output,dict(path='scf-h16-parallel-return-v1',source_scale=16,return_scale=16,
            source_channels=80,return_channels=96,source_valid=source.valid,source_importance=logits.reshape(b,2,1,h//16,w//16),
            center_feature=center,center_support=coverage,returned_support=torch.stack(supports,1),
            center_trunk_batch=b,private_deep_trunks=0,center_skip=None,
            native_skip='pool3-64ch,pool2-48ch,pool1-32ch,raw-input-9ch',gather_after='enc_conv5b_relu',upsample_space='native-eye')
