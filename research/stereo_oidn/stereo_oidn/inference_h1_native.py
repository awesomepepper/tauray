"""Opt-in H1 native routing and shared decoder; unchanged full-resolution graph."""
import copy
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from .inference_blocks import FusedBlocks
from .inference_h8 import H8Inference,OPTIONS
from .inference_h4_layout_opt import central_join
from .inference_routing import Routing
from .inference_native_cuda import Native,H2,Tail
from .inference_io_decoder import HWCH2,HWCTail
from .inference_aligned_tail import AlignedDecoderTail


@triton.jit
def _concat(A,B,O,H:tl.constexpr,W:tl.constexpr,CA:tl.constexpr,CB:tl.constexpr,CO:tl.constexpr,
            A0:tl.constexpr,A1:tl.constexpr,A2:tl.constexpr,A3:tl.constexpr,
            B0:tl.constexpr,B1:tl.constexpr,B2:tl.constexpr,B3:tl.constexpr,P:tl.constexpr,K:tl.constexpr):
    p=tl.program_id(0)*P+tl.arange(0,P);c=tl.program_id(1)*K+tl.arange(0,K);n=tl.program_id(2)
    y=p//W;x=p%W
    a=tl.load(A+n*A0+c[None,:]*A1+y[:,None]*A2+x[:,None]*A3,(p[:,None]<H*W)&(c[None,:]<CA),other=0.)
    b=tl.load(B+n*B0+(c[None,:]-CA)*B1+y[:,None]*B2+x[:,None]*B3,
              (p[:,None]<H*W)&(c[None,:]>=CA)&(c[None,:]<CA+CB),other=0.)
    tl.store(O+(n*H*W+p[:,None])*CO+c[None,:],tl.where(c[None,:]<CA,a,b),(p[:,None]<H*W)&(c[None,:]<CO))


def concat_same_scale(a,b,pad=7):
    if torch.is_grad_enabled():raise RuntimeError('Inference only')
    assert a.ndim==b.ndim==4 and a.shape[0]==b.shape[0] and a.shape[-2:]==b.shape[-2:]
    assert a.dtype==b.dtype==torch.float16 and a.is_cuda and a.device==b.device
    n,cb,h,w=b.shape;ca=a.shape[1];co=ca+cb+pad
    out=torch.empty((n,co,h,w),device=a.device,dtype=a.dtype,memory_format=torch.channels_last)
    _concat[(triton.cdiv(h*w,32),triton.cdiv(co,32),n)](a,b,out,h,w,ca,cb,co,*a.stride(),*b.stride(),32,32,num_warps=4)
    return out


@triton.jit
def _gather_upsampled(C,S,G,M,O,H:tl.constexpr,W:tl.constexpr,OH:tl.constexpr,OW:tl.constexpr,CH:tl.constexpr,
                      C0:tl.constexpr,C1:tl.constexpr,C2:tl.constexpr,C3:tl.constexpr,
                      S0:tl.constexpr,S2:tl.constexpr,S3:tl.constexpr,P:tl.constexpr,K:tl.constexpr):
    p=tl.program_id(0)*P+tl.arange(0,P);c=tl.program_id(1)*K+tl.arange(0,K)
    eye=tl.program_id(2);batch=eye//2;q=eye*H*W+p;ok=p<H*W
    gx=tl.load(G+q*2,ok,other=2.);gy=tl.load(G+q*2+1,ok,other=2.)
    x=((gx+1.)*OW-1.)*.5;y=((gy+1.)*OH-1.)*.5
    ix=tl.floor(x).to(tl.int32);iy=tl.floor(y).to(tl.int32)
    support=tl.full((P,),0,tl.float32);value=tl.full((P,K),0,tl.float32)
    for j in tl.static_range(4):
        dx=j%2;dy=j//2;sx=ix+dx;sy=iy+dy
        wx=x-ix if dx else ix+1-x;wy=y-iy if dy else iy+1-y;weight=wx*wy
        inside=ok&(sx>=0)&(sx<OW)&(sy>=0)&(sy<OH)
        cov=tl.load(S+batch*S0+sy*S2+sx*S3,inside,other=0.).to(tl.float32)
        support=support+cov*weight
        # Nearest-neighbor CENTRAL upsampling precedes H1 bilinear sampling.
        f=tl.load(C+batch*C0+c[None,:]*C1+(sy[:,None]//2)*C2+(sx[:,None]//2)*C3,
                  inside[:,None]&(c[None,:]<CH),other=0.).to(tl.float32)
        value=value+f*weight[:,None]
    mask=tl.load(M+q,ok,other=0.);support=support*mask
    value=(value*mask[:,None])*(support[:,None]>0.).to(tl.float32)
    tl.store(O+(eye*H*W+p[:,None])*CH+c[None,:],value,ok[:,None]&(c[None,:]<CH))


def gather_upsampled(center,coverage,grid,valid,*,pixels=16,channels=64,warps=8):
    if torch.is_grad_enabled():raise RuntimeError('Inference only')
    b,e,h,w,_=grid.shape;c=center.shape[1];oh,ow=coverage.shape[-2:]
    assert e==2 and grid.shape[-1]==2 and center.shape==(b,c,oh//2,ow//2)
    assert oh%2==ow%2==0 and coverage.shape==(b,1,oh,ow) and valid.shape==(b,2,1,h,w)
    assert center.dtype==coverage.dtype==torch.float16 and grid.dtype==valid.dtype==torch.float32
    assert all(v.is_cuda and v.device==center.device for v in (coverage,grid,valid))
    g=grid.contiguous();m=valid.contiguous()
    out=torch.empty((b*2,c,h,w),device=center.device,dtype=center.dtype,memory_format=torch.channels_last)
    _gather_upsampled[(triton.cdiv(h*w,pixels),triton.cdiv(c,channels),b*2)](
        center,coverage,g,m,out,h,w,oh,ow,c,*center.stride(),coverage.stride(0),coverage.stride(2),coverage.stride(3),
        pixels,channels,num_warps=warps,enable_fp_fusion=False)
    return out.reshape(b,2,c,h,w)


class H1Native:
    def __init__(self,net,pu,*,native_library,routing_library):
        if net.training or net.centering_scale!=1 or net.branching_scale!=1:raise ValueError('Expected eval H1 model')
        self.net=copy.deepcopy(net).to(memory_format=torch.channels_last).eval()
        self.native=Native(pu,native_library);self.routing=Routing(routing_library)
        self.blocks=FusedBlocks(net.mono);self.blocks.join=central_join
        self.h2=H2(HWCH2(net.mono),self.native,tile=1)
        tail=HWCTail(AlignedDecoderTail(net.mono));tail.prep=concat_same_scale
        self.tail=Tail(tail,self.native,tile=1)
        self.importance=torch.compile(self._importance,fullgraph=True,options=OPTIONS)
        self.fusion=torch.compile(self._fusion,fullgraph=True,options=OPTIONS)
    _importance=H8Inference._importance
    _fusion=H8Inference._fusion

    def encode(self,x):
        p=self.blocks.layout(x.flatten(0,1))
        return self.blocks.conv('enc_conv1',self.blocks.conv('enc_conv0',p))

    def trunk(self,center):
        pool1=self.blocks.pool(self.blocks.layout(center))
        pool2=self.blocks.pool(self.blocks.conv('enc_conv2',pool1))
        h4=self.blocks.trunk(pool2)
        return self.h2(central_join(h4,pool1))

    def __call__(self,x,geometry,meter):
        if torch.is_grad_enabled():raise RuntimeError('Inference only')
        b,e,c,h,w=x.shape;ch,cw=geometry.center_size
        assert (e,c)==(2,9) and geometry.image_size==(h,w) and set(geometry.levels)=={1}
        source=geometry.levels[1];assert source.grid.shape==(b,2,h,w,2)
        features=meter.run('network.encode',self.encode,x)
        ratio=source.grid.new_tensor((cw/w,ch/h))
        logits=meter.run('network.importance',self.importance,source,features,ratio)
        routed,support=meter.run('network.splat',self.routing.splat,features,source.grid.flatten(0,1),
            source.valid.flatten(0,1),logits,(ch,cw))
        center,coverage=meter.run('network.fusion',self.fusion,routed.reshape(b,2,32,ch,cw),support.reshape(b,2,1,ch,cw))
        center=meter.run('network.center_trunk',self.trunk,center)
        returned=meter.run('network.gather',gather_upsampled,center,coverage,source.grid,source.valid)
        out=meter.run('network.decode_h1',self.tail,returned.flatten(0,1),x.flatten(0,1))
        return out.reshape(b,2,*out.shape[1:])
