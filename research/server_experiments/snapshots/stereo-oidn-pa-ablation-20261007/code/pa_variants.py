"""PA factorial ablations. Frozen September PA is never modified.

V = private full-depth self-eye fallback, NOT removal of cross-eye safety masks.
W = bounded source-space importance + depth-window soft splat, before fusion.
All backbones share the same official parameters; V adds computation, not weights.
"""
import torch
from torch import nn
import torch.nn.functional as F
from stereo_oidn.models import PreActivationH4H2CenteredTrunkStereoOIDN, _stereo_allow_mask
from stereo_oidn.geometry import get_geometry_field, resize_grid, resize_depth, resize_mask
from stereo_oidn.transfers import fp32_geometry_transfer


@torch.compiler.disable
@fp32_geometry_transfer
def soft_depth_splat(values, grid, depth, mask, logits, relative_window=.05, temperature=.01):
    """Per-eye splat: finite valid sources; <=5% depth window; exp(-rel/.01+w).

    The window is broader than hard-z, but never admits an arbitrarily distant
    background. Geometry support excludes learned logits, so confidence cannot
    be inflated simply by increasing importance. Reductions are FP32 under AMP.
    """
    n,c,h,w=values.shape;pixels=h*w
    assert grid.shape==(n,h,w,2) and depth.shape==mask.shape==logits.shape==(n,1,h,w)
    finite=torch.isfinite(grid).all(-1)&torch.isfinite(depth[:,0])&(depth[:,0]>0)
    safe_grid=torch.nan_to_num(grid,nan=2.,posinf=2.,neginf=-2.)
    gx=((safe_grid[...,0]+1)*w-1)*.5;gy=((safe_grid[...,1]+1)*h-1)*.5
    x0=gx.floor();y0=gy.floor();fx=gx-x0;fy=gy-y0
    batch=torch.arange(n,device=values.device)[:,None,None]*pixels
    z=torch.nan_to_num(depth[:,0],nan=0.,posinf=0.,neginf=0.)
    m=torch.nan_to_num(mask[:,0]).clamp(0,1)
    candidates=[];zmin=values.new_full((n*pixels,),float('inf'))
    for ox,oy,bw in [(0,0,(1-fx)*(1-fy)),(1,0,fx*(1-fy)),(0,1,(1-fx)*fy),(1,1,fx*fy)]:
        px=x0.long()+ox;py=y0.long()+oy
        ok=finite&(px>=0)&(px<w)&(py>=0)&(py<h)&(m>0)&(bw>0)
        idx=(batch+py.clamp(0,h-1)*w+px.clamp(0,w-1)).reshape(-1)
        zz=torch.where(ok,z,torch.full_like(z,float('inf'))).reshape(-1)
        zmin.scatter_reduce_(0,idx,zz,reduce='amin',include_self=True)
        candidates.append((idx,ok.reshape(-1),(bw*m).reshape(-1)))
    zflat=z.reshape(-1);lflat=logits[:,0].reshape(-1).clamp(-2,2)
    vf=values.permute(0,2,3,1).reshape(-1,c)
    numerator=values.new_zeros((n*pixels,c));denom=values.new_zeros(n*pixels);support=values.new_zeros(n*pixels)
    for idx,ok,bw in candidates:
        closest=zmin[idx]
        rel=((zflat-torch.nan_to_num(closest,posinf=0.))/torch.nan_to_num(closest,posinf=1.).clamp_min(1e-6)).clamp_min(0)
        eligible=ok&torch.isfinite(closest)&(rel<=relative_window)
        geom=torch.where(eligible,bw*torch.exp(-rel/temperature),torch.zeros_like(bw))
        weight=geom*torch.exp(lflat)
        numerator.index_add_(0,idx,vf*weight[:,None]);denom.index_add_(0,idx,weight);support.index_add_(0,idx,geom)
    result=numerator/denom.clamp_min(1e-12)[:,None]
    result=torch.where(denom[:,None]>0,result,torch.zeros_like(result))
    return result.reshape(n,h,w,c).permute(0,3,1,2),support.reshape(n,1,h,w).clamp(0,1)


class PAAblation(PreActivationH4H2CenteredTrunkStereoOIDN):
    def __init__(self,variant):
        super().__init__()
        if variant not in ('pa-v','pa-w','pa-vw'):raise ValueError(variant)
        self.variant=variant;self.private_fallback=variant in ('pa-v','pa-vw');self.soft_splat=variant in ('pa-w','pa-vw')
        if self.soft_splat:
            # Only geometry inputs; shared between eyes. Final zero means depth
            # prior only initially. Extra parameters do not alter backbone init.
            self.source_importance=nn.Sequential(nn.Conv2d(4,16,1),nn.ReLU(),nn.Conv2d(16,1,1))
            nn.init.zeros_(self.source_importance[-1].weight);nn.init.zeros_(self.source_importance[-1].bias)

    def _route_eyes_to_center(self,features,geometry):
        if not self.soft_splat:return super()._route_eyes_to_center(features,geometry)
        b,e,c,h,w=features.shape
        grid=resize_grid(get_geometry_field(geometry,'eye_to_center_splat',scale=4),(h,w))
        depth=resize_depth(get_geometry_field(geometry,'depth',scale=4),(h,w))
        mask=resize_mask(get_geometry_field(geometry,'eye_to_center_splat_mask',scale=4),(h,w))
        mask=mask.clamp(0,1)*_stereo_allow_mask(geometry,features,scale=4)
        logdepth=torch.log1p(depth.clamp_min(0)).clamp(max=16)/16
        importance_input=torch.cat([logdepth,mask,grid.movedim(-1,2).clamp(-1,1)],2)
        logits=2*torch.tanh(self.source_importance(importance_input.reshape(b*e,4,h,w)))
        routed,support=soft_depth_splat(features.reshape(b*e,c,h,w),grid.reshape(b*e,h,w,2),
            depth.reshape(b*e,1,h,w),mask.reshape(b*e,1,h,w),logits)
        return routed.reshape(b,e,c,h,w),support.reshape(b,e,1,h,w),dict(source_mask=mask,source_logits=logits)

    def forward(self,value,geometry=None,*,return_debug=False,**kwargs):
        if not self.private_fallback:return super().forward(value,geometry,return_debug=return_debug,**kwargs)
        if kwargs:raise ValueError('Private-fallback ablation accepts only standard stereo routing')
        b=value.shape[0];front=self._encode_front(value);pool2=front['pool2'];pool1=front['pool1']
        routed,support,route_debug=self._route_eyes_to_center(pool2,geometry)
        center,center_support,fusion_debug=self._fuse_center(routed,support,'stereo')
        _,_,transfer=self._run_center_to_h2(center)
        returned_support,geometry_valid=self._gather_center_field_to_eyes(center_support,geometry,pool2,scale=4)
        h4_valid=geometry_valid*(returned_support>0).to(geometry_valid.dtype)*_stereo_allow_mask(geometry,pool2,scale=4)
        _,gate4=self.transfer_gate(pool2.flatten(0,1),returned_support.flatten(0,1),h4_valid.flatten(0,1),None)
        returned,return_valid=self._gather_center_field_to_eyes(transfer,geometry,pool1,scale=2)
        gate2=F.interpolate(gate4,size=pool1.shape[-2:],mode='nearest').reshape(b,2,1,*pool1.shape[-2:])
        gate2=gate2*return_valid*_stereo_allow_mask(geometry,pool1,scale=2)
        # Crucially: no other-eye features and no cross-eye masks on this path.
        # It uses existing mono weights in native eye coordinates, not fabricated
        # central coordinates at invalid sentinel locations.
        _,_,own=self._run_center_to_h2(pool2)
        mixed=gate2*returned+(1-gate2)*own
        fused=self._fuse_eye_h2(pool1.flatten(0,1),mixed.flatten(0,1),torch.ones_like(gate2.flatten(0,1)))
        fused=fused.reshape(b,2,*fused.shape[1:]);output,_=self._decode_h2(fused,front,return_debug=False)
        if not return_debug:return output
        return output,dict(gate_h2=gate2,private_transfer=own,returned_center=returned,route=route_debug,fusion=fusion_debug)
