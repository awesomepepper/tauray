"""SCF-2Slot WideCanvas: learned source allocation, two normalized 48ch slots.

Slots are NOT guaranteed foreground/background layers. Per-slot eye fusion is
shared; the ordinary central trunk consumes concatenated 96ch without a 96->48
precompression. Both enc_conv3 and its pool2 skip in dec_conv3a are widened.
Other trunk widths, H4 gather, and native-eye decoder remain unchanged.
"""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from .models import OIDNBalancedUNet
from .scf_model import StereoCenterFusionOIDN
from .scf_geometry import SCFGeometry

MODEL_ID = 'centered-trunk-h4-h4-scf-2slot-wide-splat'


@torch.compiler.disable
def two_slot_splat(features, grid, valid, logits, allocation, output_size):
    """FP32 accumulation: w=b*exp(importance)*allocation, separate normalization.

Returns features [N,2,C,Hc,Wc], allocated geometric support [N,2,1,Hc,Wc]
and union geometric coverage [N,1,Hc,Wc]. Support excludes importance, but
DOES include slot allocation. Empty slots are zero. Invalid sources sanitized.
"""
    n,c,h,w=features.shape;oh,ow=output_size
    if grid.shape!=(n,h,w,2) or valid.shape!=(n,1,h,w) or logits.shape!=valid.shape or allocation.shape!=(n,2,h,w):
        raise ValueError('incompatible two-slot splat shapes')
    with torch.autocast(device_type=features.device.type, enabled=False):
        f,g,m,s,a=features.float(),grid.float(),valid.float(),logits.float(),allocation.float()
        active=(m[:,0]>0)&torch.isfinite(m[:,0])&torch.isfinite(g).all(-1)
        active &= torch.isfinite(f).all(1)&torch.isfinite(s[:,0])&torch.isfinite(a).all(1)&(a>=0).all(1)
        active &= (g.abs()<=2).all(-1)
        g=torch.where(active[...,None],g,0).clamp(-2,2)
        a=torch.where(active[:,None],a,0)
        f=torch.where(active[:,None],f,0).permute(0,2,3,1).reshape(-1,c)
        imp=torch.exp(torch.where(active,s[:,0],0).clamp(-12,12)).reshape(-1)
        a=a.permute(0,2,3,1).reshape(-1,2)
        x=((g[...,0]+1)*ow-1)*.5;y=((g[...,1]+1)*oh-1)*.5
        x0,y0=x.floor(),y.floor();fx,fy=x-x0,y-y0
        batch=torch.arange(n,device=g.device)[:,None,None]*(oh*ow)
        num=f.new_zeros(n*oh*ow,2,c);den=f.new_zeros(n*oh*ow,2)
        support=f.new_zeros(n*oh*ow,2);union=f.new_zeros(n*oh*ow)
        for ox,oy,bw in ((0,0,(1-fx)*(1-fy)),(1,0,fx*(1-fy)),(0,1,(1-fx)*fy),(1,1,fx*fy)):
            px,py=x0.long()+ox,y0.long()+oy
            inside=active&(px>=0)&(px<ow)&(py>=0)&(py<oh)
            index=(batch+py.clamp(0,oh-1)*ow+px.clamp(0,ow-1)).reshape(-1)
            geom=torch.where(inside,bw*m[:,0].nan_to_num().clamp(0,1),0).reshape(-1)
            mass=geom[:,None]*a;weight=mass*imp[:,None]
            num.index_add_(0,index,weight[:,:,None]*f[:,None,:])
            den.index_add_(0,index,weight);support.index_add_(0,index,mass);union.index_add_(0,index,geom)
        routed=(num/den.clamp_min(1e-12)[:,:,None]).reshape(n,oh,ow,2,c).permute(0,3,4,1,2)
        sup=support.reshape(n,oh,ow,2).permute(0,3,1,2)[:,:,None].clamp(0,1)
        cov=union.reshape(n,1,oh,ow).clamp(0,1)
        return routed,sup,cov


def _widen(conv, prefix_channels=0):
    """Duplicate the slot input block with half weights; preserve bias/prefix."""
    old=conv.in_channels;slot=old-prefix_channels
    new=nn.Conv2d(old+slot,conv.out_channels,3,padding=1,device=conv.weight.device,dtype=conv.weight.dtype)
    with torch.no_grad():
        new.weight[:,:prefix_channels].copy_(conv.weight[:,:prefix_channels])
        new.weight[:,prefix_channels:old].copy_(conv.weight[:,prefix_channels:]*.5)
        new.weight[:,old:].copy_(conv.weight[:,prefix_channels:]*.5)
        new.bias.copy_(conv.bias)
    return new


class TwoSlotStereoCenterFusionOIDN(StereoCenterFusionOIDN):
    def __init__(self, mono=None, *, activation_checkpointing=True):
        super().__init__(mono)
        if self.mono.enc_conv3.in_channels!=48 or self.mono.dec_conv3a.in_channels!=160:
            raise ValueError('construct with an unexpanded Balanced OIDN backbone')
        self.mono.enc_conv3=_widen(self.mono.enc_conv3)  # 96 -> 64
        self.mono.dec_conv3a=_widen(self.mono.dec_conv3a,112)  # 112+96 -> 96
        self.slot_assignment=nn.Sequential(nn.Conv2d(52,16,1),nn.ReLU(),nn.Conv2d(16,2,1))
        # Nonidentical source-dependent allocation; not two constant biases.
        nn.init.normal_(self.slot_assignment[-1].weight,std=.02)
        nn.init.zeros_(self.slot_assignment[-1].bias)
        self.activation_checkpointing=activation_checkpointing

    def _compute(self, fn, *args):
        if self.activation_checkpointing and self.training and torch.is_grad_enabled():
            return checkpoint(fn,*args,use_reentrant=False)
        return fn(*args)

    def forward(self,value,geometry=None,*,return_debug=False,route_mode='splat'):
        if route_mode!='splat' or not isinstance(geometry,SCFGeometry):
            raise ValueError('SCF-2Slot requires SCF physical/WideCanvas geometry and splat')
        if geometry.schema not in ('scf-physical-center-v1','scf-wide-canvas-v2'):
            raise ValueError('unsupported geometry schema')
        if tuple(value.shape[-2:])!=geometry.image_size or any(s%16 for s in geometry.image_size):
            raise ValueError('unaligned input or geometry mismatch')
        front=self._compute(self._encode_front,value)
        features,local=front['pool2'],front['pool1'];b,_,c,h,w=features.shape
        ch,cw=getattr(geometry,'center_size',None) or geometry.image_size
        if ch%16 or cw%16:raise ValueError('unaligned center canvas')
        source=geometry.levels[4]
        ratio=source.grid.new_tensor((cw/geometry.image_size[1],ch/geometry.image_size[0]))
        conditioning=torch.cat((torch.log1p(source.center_depth.clamp_min(0))/16,
            source.visibility,(source.grid*ratio).movedim(-1,2).clamp(-1,1)),2).flatten(0,1).to(features.dtype)
        conditioning=conditioning.nan_to_num()
        flat=features.flatten(0,1)
        importance=12*torch.tanh(self.source_importance(conditioning))
        # The new allocation head has very small initial gradients. Keep BOTH
        # convolutions in FP32, not just the softmax. Functional weight casts
        # also support a .half() inference model without dtype mismatches.
        with torch.autocast(device_type=value.device.type,enabled=False):
            joined=torch.cat((flat.float(),conditioning.float()),1)
            first,last=self.slot_assignment[0],self.slot_assignment[2]
            hidden=F.relu(F.conv2d(joined,first.weight.float(),first.bias.float()))
            scores=F.conv2d(hidden,last.weight.float(),last.bias.float())
            allocation=torch.softmax(4*torch.tanh(scores/4),dim=1)
        def route(f,imp,a):
            return two_slot_splat(f,source.grid.flatten(0,1),source.valid.flatten(0,1),imp,a,(ch//4,cw//4))
        routed,support,union=self._compute(route,flat,importance,allocation)
        routed=routed.reshape(b,2,2,c,ch//4,cw//4).to(features.dtype)
        support=support.reshape(b,2,2,1,ch//4,cw//4).to(features.dtype)
        # Shared fusion weights: identical operation for either slot and eye order.
        fused=[]
        for k in range(2):
            center,_=self._compute(self.center_fusion,routed[:,:,k],support[:,:,k]);fused.append(center)
        center=torch.cat(fused,1)
        central=self._compute(self.mono.run_pool2_to_h4_compact,center)
        coverage=union.reshape(b,2,1,ch//4,cw//4).sum(1).clamp(0,1)
        returned=[];return_support=[]
        with torch.autocast(device_type=value.device.type,enabled=False):
            for eye in range(2):
                grid=source.grid[:,eye].float();mask=source.valid[:,eye].float()
                safe_grid=torch.where(torch.isfinite(grid),grid,torch.zeros_like(grid))
                mask=mask.nan_to_num().clamp(0,1)*torch.isfinite(grid).all(-1)[:,None]
                s=F.grid_sample(coverage.float(),safe_grid,align_corners=False)*mask
                r=F.grid_sample(central.float(),safe_grid,align_corners=False)
                returned.append(r*mask*(s>0));return_support.append(s)
        returned=torch.stack(returned,1).to(local.dtype)
        def decode(r,l,raw):
            r=self.mono._upsample(r.flatten(0,1))
            joined=torch.cat((r,l.flatten(0,1)),1)
            h2=F.relu(self.mono.dec_conv2b(F.relu(self.mono.dec_conv2a(joined))))
            return self.mono.decode_h2_to_output_compact(h2,raw.flatten(0,1)).reshape(b,2,3,*value.shape[-2:])
        output=self._compute(decode,returned,local,value)
        if not return_debug:return output
        with torch.no_grad():
            mask=(source.valid>0).float()
            alloc=allocation.reshape(b,2,2,h,w)
            occupancy=(alloc*mask).sum((0,1,3,4))/mask.sum().clamp_min(1)
            collision_diff=(fused[0]-fused[1]).float().abs().mean()
        return output,dict(path='scf-2slot-wide-v1',slot_allocation=alloc,
            slot_occupancy=occupancy,slot_feature_mean_abs_difference=collision_diff,
            source_importance=importance.reshape(b,2,1,h,w),slot_support=support,
            center_support=coverage,returned_support=torch.stack(return_support,1),
            center_feature=center,center_trunk_batch=b,private_deep_trunks=0,
            source_scale=4,return_scale=4,center_input_channels=96,return_channels=96)


def build_official_two_slot(weights):
    """Load and validate all 32 official tensors BEFORE explicit widening.

The two changed weight tensors are reported as adapted, not bitwise official.
No old stereo checkpoint is loaded. All parameters remain trainable.
"""
    from .oidn_weights import apply_official_mono_weights,validate_official_initialization_record
    mono=OIDNBalancedUNet()
    record=apply_official_mono_weights(mono,weights)
    validate_official_initialization_record(record,model_id='mono')
    original={k:v.detach().clone() for k,v in mono.state_dict().items()}
    net=TwoSlotStereoCenterFusionOIDN(mono)
    expected=dict(original)
    expected['enc_conv3.weight']=torch.cat((original['enc_conv3.weight']*.5,original['enc_conv3.weight']*.5),1)
    w=original['dec_conv3a.weight'];expected['dec_conv3a.weight']=torch.cat((w[:,:112],w[:,112:]*.5,w[:,112:]*.5),1)
    assert all(torch.equal(net.mono.state_dict()[k],v) for k,v in expected.items())
    return net,dict(schema='scf-2slot-official-adaptation-v1',model_id=MODEL_ID,official=record,
        adaptation=dict(bitwise_unchanged_tensors=30,adapted_weight_tensors=2,
            enc_conv3='[W/2,W/2]; 48->96 input',
            dec_conv3a='[W_deep,W_skip/2,W_skip/2]; 160->208 input',
            bias_unchanged=True,duplicate_slot_function_preserving=True),
        all_trainable=all(p.requires_grad for p in net.parameters()),resume_from_old_model=False)
