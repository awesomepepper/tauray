"""Equivalent live preparation for Mono and SCF H4-return (also H2-return).

Only immutable pixel coordinates and camera-derived constants are cached.
All noisy pixels, surface tests, exposure, and depth maps are fresh per call.
"""
import sys, json
from pathlib import Path
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
sys.path.insert(0, '/data2/syq/stereo-oidn-rt-comparison-20261021')
import suite_common as ref
from stereo_oidn.scf_geometry import SCFGeometry, SCFLevel, midpoint_camera

# Instantiate outside compiled code: official constructor calls Tensor.item().
PU = ref.c.base.PUTransferFunction()

@triton.jit
def rejected_pu_pack_kernel(C,A,N,E,O,H:tl.constexpr,W:tl.constexpr,CS0:tl.constexpr,CS1:tl.constexpr,CS2:tl.constexpr,CS3:tl.constexpr,
                      AS0:tl.constexpr,AS1:tl.constexpr,AS2:tl.constexpr,AS3:tl.constexpr,
                      NS0:tl.constexpr,NS1:tl.constexpr,NS2:tl.constexpr,NS3:tl.constexpr,
                      PA:tl.constexpr,PB:tl.constexpr,PC:tl.constexpr,PD:tl.constexpr,PE:tl.constexpr,PF:tl.constexpr,
                      PG:tl.constexpr,PY0:tl.constexpr,PY1:tl.constexpr,SCALE:tl.constexpr,BLOCK:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK);valid=i<18*H*W
    eye=i//(9*H*W);ch=(i//(H*W))%9;cc=ch%3;pix=i%(H*W);y=pix//W;x=pix%W
    color=tl.load(C+eye*CS0+cc*CS1+y*CS2+x*CS3,valid&(ch<3),other=0.)
    albedo=tl.load(A+eye*AS0+cc*AS1+y*AS2+x*AS3,valid&(ch>=3)&(ch<6),other=0.)
    normal=tl.load(N+eye*NS0+cc*NS1+y*NS2+x*NS3,valid&(ch>=6),other=0.)
    albedo=tl.where((albedo==albedo)&(tl.abs(albedo)!=float('inf')),albedo,0.)
    normal=tl.where((normal==normal)&(tl.abs(normal)!=float('inf')),normal,0.)
    albedo=tl.minimum(tl.maximum(albedo,0.),1.);normal=tl.minimum(tl.maximum(normal,-1.),1.)
    v=color*tl.load(E)
    # CUDA libdevice functions, not approximate exp2/log2 rewrite of pow.
    pu=tl.where(v<=PY0,PA*v,tl.where(v<=PY1,PB*libdevice.pow(v,PC)+PD,PE*libdevice.log(v+PF)+PG))*SCALE
    output=tl.where(ch<3,pu,tl.where(ch<6,albedo,normal*.5+.5))
    tl.store(O+i,output,valid)

def rejected_pu_pack(color,albedo,normal,exp):
    """Rejected prototype retained for audit; NOT used by OptimizedPrep."""
    h,w=color.shape[-2:];out=torch.empty((1,2,9,h,w),device=color.device,dtype=torch.float16)
    g=PU.forward.__globals__
    constants=[g['PU_'+k] for k in ('A','B','C','D','E','F','G','Y0','Y1','NORM_SCALE')]
    rejected_pu_pack_kernel[(triton.cdiv(out.numel(),256),)](color,albedo,normal,exp,out,h,w,*color.stride(),*albedo.stride(),*normal.stride(),
        *constants,256,enable_fp_fusion=False)
    return out

@triton.jit
def pack_aux_kernel(C,A,N,O,H:tl.constexpr,W:tl.constexpr,CS0:tl.constexpr,CS1:tl.constexpr,CS2:tl.constexpr,CS3:tl.constexpr,
                    AS0:tl.constexpr,AS1:tl.constexpr,AS2:tl.constexpr,AS3:tl.constexpr,
                    NS0:tl.constexpr,NS1:tl.constexpr,NS2:tl.constexpr,NS3:tl.constexpr,BLOCK:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK);valid=i<18*H*W
    eye=i//(9*H*W);ch=(i//(H*W))%9;cc=ch%3;pix=i%(H*W);y=pix//W;x=pix%W
    pu=tl.load(C+eye*CS0+cc*CS1+y*CS2+x*CS3,valid&(ch<3),other=0.)
    albedo=tl.load(A+eye*AS0+cc*AS1+y*AS2+x*AS3,valid&(ch>=3)&(ch<6),other=0.)
    normal=tl.load(N+eye*NS0+cc*NS1+y*NS2+x*NS3,valid&(ch>=6),other=0.)
    albedo=tl.where((albedo==albedo)&(tl.abs(albedo)!=float('inf')),albedo,0.)
    normal=tl.where((normal==normal)&(tl.abs(normal)!=float('inf')),normal,0.)
    albedo=tl.minimum(tl.maximum(albedo,0.),1.);normal=tl.minimum(tl.maximum(normal,-1.),1.)
    tl.store(O+i,tl.where(ch<3,pu,tl.where(ch<6,albedo,normal*.5+.5)),valid)

def conservative_pack(color,albedo,normal,exp):
    # Original PyTorch PU is deliberately retained. Fused pow/log can differ
    # at FP16 rounding boundaries even with identical mathematical constants.
    pu=PU.forward(color*exp)
    h,w=color.shape[-2:];out=torch.empty((1,2,9,h,w),device=color.device,dtype=torch.float16)
    pack_aux_kernel[(triton.cdiv(out.numel(),256),)](pu,albedo,normal,out,h,w,*pu.stride(),*albedo.stride(),*normal.stride(),
        256,enable_fp_fusion=False)
    return out
def input_prepare(color, albedo, normal):
    color=torch.nan_to_num(color,nan=0.,posinf=0.,neginf=0.).clamp_min(0)
    albedo=torch.nan_to_num(albedo,nan=0.,posinf=0.,neginf=0.).clamp(0,1)
    normal=torch.nan_to_num(normal,nan=0.,posinf=0.,neginf=0.).clamp(-1,1)
    exposure=ref.bridge.exposure(color)
    packed=torch.cat((PU.forward(color*exposure),albedo,normal*.5+.5),1).contiguous()[None].half()
    return packed,exposure

def clean_color(color):
    return torch.nan_to_num(color,nan=0.,posinf=0.,neginf=0.).clamp_min(0)

def pack_given_exposure(color,albedo,normal,exposure):
    albedo=torch.nan_to_num(albedo,nan=0.,posinf=0.,neginf=0.).clamp(0,1)
    normal=torch.nan_to_num(normal,nan=0.,posinf=0.,neginf=0.).clamp(-1,1)
    return torch.cat((PU.forward(color*exposure),albedo,normal*.5+.5),1).contiguous()[None].half()

def transform(m, q):
    return tuple(m[i,0]*q[0]+m[i,1]*q[1]+m[i,2]*q[2]+m[i,3]*q[3] for i in range(4))

def world_at(depth, x, y, ip, iv, h, w):
    x=x.double()+.5;y=y.double()+.5
    def unproject(x,y):
        v=transform(ip,(x/w*2-1,1-y/h*2,depth.double(),torch.ones_like(x)))
        vd=torch.where(v[3].abs()>1e-12,v[3],1.)
        z=transform(iv,tuple(t/vd for t in v))
        zd=torch.where(z[3].abs()>1e-12,z[3],1.)
        return torch.stack(tuple(t/zd for t in z[:3]))
    z=unproject(x,y)
    fp=torch.maximum((unproject(x+1,y)-z).norm(dim=0),(unproject(x,y+1)-z).norm(dim=0))
    valid=torch.isfinite(depth)&(depth>=0)&(depth<1)&torch.isfinite(z).all(0)&torch.isfinite(fp)&(fp>1e-10)
    return z.float(),fp.float(),valid

def sparse_confidence(depth, flat, material, keys, ip64, iv64, pv64, xx, yy):
    h,w=depth.shape[-2:];outputs=[]
    for target in range(2):
        source=1-target
        tw,tf,tv=world_at(depth[target,0,yy,xx],xx,yy,ip64[target],iv64[target],h,w)
        clip=transform(pv64[source],(*tw.double().unbind(0),torch.ones_like(xx,dtype=torch.float64)))
        den=clip[3];ndc=torch.stack(clip[:3])/torch.where(den.abs()>1e-12,den,1.)
        projvalid=(torch.isfinite(torch.stack(clip)).all(0)&(den>0)&(ndc[:2].abs()<=1).all(0)&
                   (ndc[2]>=0)&(ndc[2]<=1)&torch.isfinite(tw).all(0))
        px=(ndc[0]*.5+.5)*w;py=(1-(ndc[1]*.5+.5))*h
        bx=torch.floor(torch.nan_to_num(px,nan=-1e9,posinf=1e9,neginf=-1e9)-.5).long()
        by=torch.floor(torch.nan_to_num(py,nan=-1e9,posinf=1e9,neginf=-1e9)-.5).long()
        fx=px-(bx+.5);fy=py-(by+.5)
        tn=flat[target,:,yy,xx];tnlen=tn.norm(dim=0);tn=tn/tnlen.clamp_min(1e-12)
        tolerance=(1.5*tf).clamp_min(1e-8);out=torch.zeros_like(tf)
        for weight,(dx,dy) in zip(((1-fx)*(1-fy),fx*(1-fy),(1-fx)*fy,fx*fy),((0,0),(1,0),(0,1),(1,1))):
            ix=bx+dx;iy=by+dy;inside=(ix>=0)&(ix<w)&(iy>=0)&(iy<h)
            sx=ix.clamp(0,w-1);sy=iy.clamp(0,h-1)
            sw,sf,sv=world_at(depth[source,0,sy,sx],sx,sy,ip64[source],iv64[source],h,w)
            sn=flat[source,:,sy,sx];snlen=sn.norm(dim=0);sn=sn/snlen.clamp_min(1e-12)
            dot=(tn*sn).sum(0);rough=(material[source,1,sy,sx]-material[target,1,yy,xx]).abs()
            delta=(sw-tw).norm(dim=0)
            good=tv&projvalid&inside&sv&(keys[source,:,sy,sx]==keys[target,:,yy,xx]).all(0)
            good=good&(tnlen>1e-8)&(snlen>1e-8)&(dot>=.95)&(rough<=.10)&(delta<=tolerance)
            quality=((dot-.95)/.05).clamp(0,1)*(1-rough/.10).clamp(0,1)*torch.exp(-delta/tolerance)
            out=out+torch.nan_to_num(weight.float()).clamp(0,1)*torch.where(good,quality,0)
        outputs.append(out)
    return torch.stack(outputs)[None,:,None]

def sparse_geometry(depth, ip, iv, cp, cv, raw_xy, feature_clip):
    # Raw depth sampling and feature ray centers intentionally differ by 0.5px.
    d=depth.float()
    valid=torch.isfinite(d)&(d>=0)&(d<1)
    clip=torch.cat((raw_xy,torch.where(valid,d,0),torch.ones_like(d)),2)
    view=torch.einsum('beij,bejhw->beihw',ip,clip)
    den=view[:,:,3:4]
    valid=valid&torch.isfinite(view).all(2,keepdim=True)&(den.abs()>1e-8)
    linear=-view[:,:,2:3]/torch.where(den.abs()>1e-8,den,1)
    linear=torch.where(valid&(linear>0),linear,0)
    valid=valid[:,:,0]&(linear[:,:,0]>0)
    ray4=torch.einsum('beij,jhw->beihw',ip,feature_clip)
    divisor=ray4[:,:,3:4];valid=valid&(divisor[:,:,0].abs()>1e-8)
    ray=ray4[:,:,:3]/torch.where(divisor.abs()>1e-8,divisor,1)
    rz=-ray[:,:,2:3];valid=valid&(rz[:,:,0]>1e-8)
    position=ray*linear/rz.clamp_min(1e-8)
    world=torch.einsum('beij,bejhw->beihw',iv,torch.cat((position,torch.ones_like(linear)),2))
    center=torch.einsum('bij,bejhw->beihw',cv,world)
    projected=torch.einsum('bij,bejhw->beihw',cp,center)
    den=projected[:,:,3:4];ndc=projected[:,:,:3]/torch.where(den.abs()>1e-8,den,1)
    z=-center[:,:,2:3]
    valid=valid&torch.isfinite(ndc).all(2)&(den[:,:,0]>1e-8)&(z[:,:,0]>0)
    valid=valid&(ndc[:,:,2]>=0)&(ndc[:,:,2]<=1)&(ndc[:,:,:2].abs()<=1).all(2)
    grid=torch.stack((ndc[:,:,0],-ndc[:,:,1]),-1)
    return torch.where(valid[...,None],grid,2.),valid[:,:,None].float(),torch.where(valid[:,:,None],z,0.)

class OptimizedPrep:
    def __init__(self,h,w,scf=False,padding=512,return_scale=4,refresh_camera=True):
        self.padding=padding;self.return_scale=return_scale;self.refresh_camera=refresh_camera
        assert h%16==0 and w%16==0
        self.h=h;self.w=w;self.scf=scf;self.camera_key=None;self.camera_updates=0
        # Do not alter the model's inference path or enable CUDA graph input copies.
        opts={'triton.cudagraphs':False, 'max_autotune':False}
        self.clean=torch.compile(clean_color,fullgraph=True,options=opts)
        self.pack=conservative_pack
        self.conf=torch.compile(sparse_confidence,fullgraph=True,options=opts) if scf else None
        self.geom=sparse_geometry
        if scf:
            yy,xx=torch.meshgrid(torch.arange(h//4,device='cuda'),torch.arange(w//4,device='cuda'),indexing='ij')
            self.xx=xx*4+2;self.yy=yy*4+2
            self.raw_xy=torch.stack(((self.xx.float()+.5)*2/w-1,1-(self.yy.float()+.5)*2/h)).expand(1,2,-1,-1,-1)
            self.feature_clip=torch.stack(((xx.float()+.5)*2/(w//4)-1,1-(yy.float()+.5)*2/(h//4),
                                          torch.full_like(xx,.5,dtype=torch.float32),torch.ones_like(xx,dtype=torch.float32)))
            if return_scale==2:
                y2,x2=torch.meshgrid(torch.arange(h//2,device='cuda'),torch.arange(w//2,device='cuda'),indexing='ij')
                r2=torch.stack(((x2.float()*2+1.5)*2/w-1,1-(y2.float()*2+1.5)*2/h)).expand(1,2,-1,-1,-1)
                f2=torch.stack(((x2.float()+.5)*2/(w//2)-1,1-(y2.float()+.5)*2/(h//2),
                               torch.full_like(x2,.5,dtype=torch.float32),torch.ones_like(x2,dtype=torch.float32)))
                self.h2_coords=r2,f2
    def cameras(self,cameras):
        key=tuple(tuple(cameras[e][k]) for e in ('left','right') for k in ('projection','inverse_projection','view','inverse_view'))
        if key==self.camera_key:return
        # Same GPU camera validation / midpoint convention as reference. Tiny
        # camera-only constants may be reused, never depth/visibility/exposure.
        def pair(k,dtype):return torch.stack([ref.bridge.matrix(cameras[e],k,'cuda',dtype) for e in ('left','right')])
        self.ip=pair('inverse_projection',torch.float32)[None];self.iv=pair('inverse_view',torch.float32)[None]
        p=pair('projection',torch.float32)[None]
        assert torch.allclose(p@self.ip,torch.eye(4,device='cuda').expand_as(p),atol=2e-4,rtol=1e-4)
        self.cp,self.cv=midpoint_camera(p,self.iv)
        expected=p.new_tensor([0.,0.,-1.,0.])
        assert torch.allclose(torch.linalg.inv(self.ip).flatten(0,1)[:,3],expected.expand(2,-1),atol=1e-5)
        assert torch.allclose(self.cp[:,3],expected[None],atol=1e-5)
        self.cp=self.cp.clone();self.cp[:,0]*=self.w/(self.w+2*self.padding)
        self.ip64=pair('inverse_projection',torch.float64);self.iv64=pair('inverse_view',torch.float64)
        self.pv64=pair('projection',torch.float64)@pair('view',torch.float64)
        self.camera_key=key;self.camera_updates+=1
    def __call__(self,a,cameras=None):
        geo=None
        if self.scf:
            if self.refresh_camera:self.camera_key=None
            self.cameras(cameras)
            vis=self.conf(a['depth'],a['flat_normal'],a['material'],a['key'],self.ip64,self.iv64,self.pv64,self.xx,self.yy)
            levels={}
            for scale in ((4,) if self.return_scale==4 else (4,2)):
                if scale==4:raw_xy,feature_clip=self.raw_xy,self.feature_clip
                else:
                    raw_xy,feature_clip=self.h2_coords
                d=a['depth'][None,:,:,scale//2::scale,scale//2::scale]
                grid,valid,z=self.geom(d,self.ip,self.iv,self.cp,self.cv,raw_xy,feature_clip)
                # H2 visibility is never consumed by SCF; no full-resolution visibility allocation.
                levels[scale]=SCFLevel(grid,valid,z,vis if scale==4 else torch.zeros_like(valid))
            geo=SCFGeometry(levels,(self.h,self.w),center_size=(self.h,self.w+2*self.padding))
        color=self.clean(a['color'])
        # Keep the original reduction ordering: even 1 ULP in exposure can
        # flip FP16 rounding in a bright pixel and amplify through the network.
        exp=ref.bridge.exposure(color)
        x=self.pack(color,a['albedo'],a['normal'],exp)
        # Inductor may legally change output strides despite inner contiguous;
        # enforce the deployed eager network's original NCHW at this boundary.
        return x.contiguous(),exp,geo
