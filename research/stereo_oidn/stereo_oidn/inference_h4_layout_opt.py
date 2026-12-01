"""Opt-in H4 central joins and tiled NHWC gather, retaining FP32 boundaries."""
import torch
import triton
import triton.language as tl
from .inference_io_decoder import _join


@triton.jit
def _gather(C,S,G,M,O,H:tl.constexpr,W:tl.constexpr,OH:tl.constexpr,OW:tl.constexpr,CH:tl.constexpr,
            C0:tl.constexpr,C1:tl.constexpr,C2:tl.constexpr,C3:tl.constexpr,
            S0:tl.constexpr,S2:tl.constexpr,S3:tl.constexpr,P:tl.constexpr,K:tl.constexpr):
    p=tl.program_id(0)*P+tl.arange(0,P)
    c=tl.program_id(1)*K+tl.arange(0,K)
    eye=tl.program_id(2);batch=eye//2
    q=eye*H*W+p;ok=p<H*W
    gx=tl.load(G+q*2,ok,other=2.);gy=tl.load(G+q*2+1,ok,other=2.)
    x=((gx+1.)*OW-1.)*.5;y=((gy+1.)*OH-1.)*.5
    ix=tl.floor(x).to(tl.int32);iy=tl.floor(y).to(tl.int32)
    support=tl.full((P,),0,tl.float32)
    value=tl.full((P,K),0,tl.float32)
    for j in tl.static_range(4):
        dx=j%2;dy=j//2;sx=ix+dx;sy=iy+dy
        wx=x-ix if dx else ix+1-x
        wy=y-iy if dy else iy+1-y
        weight=wx*wy
        inside=ok&(sx>=0)&(sx<OW)&(sy>=0)&(sy<OH)
        cov=tl.load(S+batch*S0+sy*S2+sx*S3,inside,other=0.).to(tl.float32)
        support=support+cov*weight
        f=tl.load(C+batch*C0+c[None,:]*C1+sy[:,None]*C2+sx[:,None]*C3,
                  inside[:,None]&(c[None,:]<CH),other=0.).to(tl.float32)
        value=value+f*weight[:,None]
    mask=tl.load(M+q,ok,other=0.)
    support=support*mask;value=value*mask[:,None]
    value=tl.where(support[:,None]>0.,value,0.)
    tl.store(O+(eye*CH+c[None,:])*H*W+p[:,None],value,ok[:,None]&(c[None,:]<CH))


def gather_nhwc(center,coverage,grid,valid,dtype,*,pixels=16,channels=64,warps=8):
    if torch.is_grad_enabled():raise RuntimeError('Inference only')
    b,e,h,w,_=grid.shape;oh,ow=center.shape[-2:];c=center.shape[1]
    assert e==2 and grid.shape[-1]==2 and center.shape==(b,c,oh,ow)
    assert center.dtype==coverage.dtype==dtype==torch.float16
    assert coverage.shape==(b,1,oh,ow) and valid.shape==(b,2,1,h,w)
    assert grid.dtype==valid.dtype==torch.float32
    assert all(v.is_cuda and v.device==center.device for v in (center,coverage,grid,valid))
    assert center.device==torch.device('cuda',torch.cuda.current_device())
    assert min(b,c,h,w,oh,ow)>0 and max(b*2*c*h*w,b*c*oh*ow)<2**31
    g=grid.contiguous();m=valid.contiguous()
    out=torch.empty((b,2,c,h,w),device=center.device,dtype=dtype)
    _gather[(triton.cdiv(h*w,pixels),triton.cdiv(c,channels),b*2)](
        center,coverage,g,m,out,h,w,oh,ow,c,*center.stride(),
        coverage.stride(0),coverage.stride(2),coverage.stride(3),pixels,channels,
        num_warps=warps,enable_fp_fusion=False)
    return out


def central_join(a,b,*,block=512,warps=None):
    if torch.is_grad_enabled():raise RuntimeError('Inference only')
    assert a.ndim==b.ndim==4 and a.shape[0]==b.shape[0]
    assert a.shape[-2]*2==b.shape[-2] and a.shape[-1]*2==b.shape[-1]
    assert a.dtype==b.dtype==torch.float16 and a.is_cuda and a.device==b.device
    n,cb,h,w=b.shape;ca=a.shape[1];co=ca+cb
    if warps is None:warps=8 if h*w>=440*676 else 4
    out=torch.empty((n,co,h,w),device=a.device,dtype=a.dtype,memory_format=torch.channels_last)
    _join[(triton.cdiv(n*h*w*co,block),)](a,b,out,h,w,ca,cb,co,*a.stride(),*b.stride(),n,block,num_warps=warps)
    return out


class H4Layout:
    """Instance-local opt-in switches; originals remain available for A/B checks."""
    def __init__(self,ad):
        if ad.scale!=4:raise ValueError('Expected H4->H4 adapter')
        if torch.cuda.get_device_capability(ad.tail.base.w1.device)!=(8,9):
            raise ValueError('Launch policy targets SM89')
        self.central_enabled=True;self.gather_enabled=True;self.validate=False
        self.checked=[];self.original_join=ad.blocks.join;self.original_gather=ad.routing.gather
        ad.blocks.join=self.join;ad.routing.gather=self.gather

    def join(self,a,b):
        if not self.central_enabled:return self.original_join(a,b)
        result=central_join(a,b)
        if self.validate:
            expected=self.original_join(a,b)
            assert torch.equal(result.view(torch.int16),expected.view(torch.int16))
            self.checked.append(dict(stage='central_join',shape=list(result.shape),exact=True))
        return result

    def gather(self,center,coverage,grid,valid,dtype):
        args=(center,coverage,grid,valid,dtype)
        if not self.gather_enabled or not center.is_contiguous(memory_format=torch.channels_last):
            return self.original_gather(*args)
        result=gather_nhwc(*args)
        if self.validate:
            expected=self.original_gather(*args)
            assert torch.equal(result.view(torch.int16),expected.view(torch.int16))
            self.checked.append(dict(stage='gather',shape=list(result.shape),center_stride=list(center.stride()),exact=True))
        return result
