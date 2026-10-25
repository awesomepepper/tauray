"""Inference-only fused align_corners=False bilinear return, FP32 accumulation."""
import torch,triton
import triton.language as tl
@triton.jit
def kernel(C,S,G,M,O,H:tl.constexpr,W:tl.constexpr,HC:tl.constexpr,WC:tl.constexpr,
           CS0:tl.constexpr,CS1:tl.constexpr,CS2:tl.constexpr,CS3:tl.constexpr,
           SS0:tl.constexpr,SS2:tl.constexpr,SS3:tl.constexpr,
           GS0:tl.constexpr,GS1:tl.constexpr,GS2:tl.constexpr,GS3:tl.constexpr,GS4:tl.constexpr,
           MS0:tl.constexpr,MS1:tl.constexpr,MS3:tl.constexpr,MS4:tl.constexpr,N:tl.constexpr,BLOCK:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK);ok=i<N
    pix=i%(H*W);y=pix//W;x=pix%W;channel=(i//(H*W))%96
    eye=(i//(96*H*W))%2;batch=i//(2*96*H*W)
    gp=batch*GS0+eye*GS1+y*GS2+x*GS3
    gx=tl.load(G+gp,ok,other=2.).to(tl.float32);gy=tl.load(G+gp+GS4,ok,other=2.).to(tl.float32)
    mask=tl.load(M+batch*MS0+eye*MS1+y*MS3+x*MS4,ok,other=0.).to(tl.float32)
    px=((gx+1.)*WC-1.)*.5;py=((gy+1.)*HC-1.)*.5
    ix=tl.floor(px).to(tl.int32);iy=tl.floor(py).to(tl.int32)
    # Match ATen grid_sampler's corner-distance weights and accumulation order.
    nw=(ix+1-px)*(iy+1-py);ne=(px-ix)*(iy+1-py);sw=(ix+1-px)*(py-iy);se=(px-ix)*(py-iy)
    val=tl.full((BLOCK,),0.,tl.float32);cov=tl.full((BLOCK,),0.,tl.float32)
    for corner in tl.static_range(4):
        dx=corner%2;dy=corner//2;sx=ix+dx;sy=iy+dy
        weight=nw if corner==0 else (ne if corner==1 else (sw if corner==2 else se))
        inside=ok&(sx>=0)&(sx<WC)&(sy>=0)&(sy<HC)
        v=tl.load(C+batch*CS0+channel*CS1+sy*CS2+sx*CS3,inside,other=0.).to(tl.float32)
        s=tl.load(S+batch*SS0+sy*SS2+sx*SS3,inside,other=0.).to(tl.float32)
        val=val+v*weight;cov=cov+s*weight
    cov=cov*mask;val=val*mask
    tl.store(O+i,tl.where(cov>0,val,0.),ok)
def fused_gather(center,coverage,grid,valid,dtype):
    b,eyes,h,w,_=grid.shape;assert eyes==2 and center.shape[1]==96
    out=torch.empty((b,2,96,h,w),device=center.device,dtype=dtype)
    kernel[(triton.cdiv(out.numel(),256),)](center,coverage,grid,valid,out,h,w,*center.shape[-2:],
        *center.stride(),coverage.stride(0),coverage.stride(2),coverage.stride(3),*grid.stride(),
        valid.stride(0),valid.stride(1),valid.stride(3),valid.stride(4),out.numel(),256,enable_fp_fusion=False)
    return out
