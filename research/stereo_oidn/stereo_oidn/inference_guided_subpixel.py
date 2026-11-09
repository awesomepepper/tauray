"""Inference-only guided subpixel tail. Same 100->32->12 learned operators.

Fused unshuffle/concat/padding to channels-last; selectable cuDNN/CUTLASS
3x3+ReLU; optional fused tensor-core 1x1+PixelShuffle output in NCHW.
No retraining, approximation of activation, or pruning in these optimizations.
"""
import torch
from torch.nn import functional as F
import triton
import triton.language as tl
from .inference_h16 import H16Inference
from .inference_same_scale import H8LocalInference


@triton.jit
def _pack(H2,RAW,OUT,H:tl.constexpr,W:tl.constexpr,C:tl.constexpr,
          A0:tl.constexpr,A1:tl.constexpr,A2:tl.constexpr,A3:tl.constexpr,
          B0:tl.constexpr,B1:tl.constexpr,B2:tl.constexpr,B3:tl.constexpr,
          N:tl.constexpr,BLOCK:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK);ok=i<N*H*W*C
    ch=i%C;p=i//C;x=p%W;y=p//W%H;n=p//(H*W)
    a=tl.load(H2+n*A0+ch*A1+y*A2+x*A3,ok&(ch<64),other=0)
    q=ch-64;rc=q//4;dy=q//2%2;dx=q%2
    b=tl.load(RAW+n*B0+rc*B1+(y*2+dy)*B2+(x*2+dx)*B3,ok&(ch>=64)&(ch<100),other=0)
    tl.store(OUT+i,tl.where(ch<64,a,b),ok)


@triton.jit
def _pack_tiled(H2,RAW,OUT,H:tl.constexpr,W:tl.constexpr,C:tl.constexpr,
                A0:tl.constexpr,A1:tl.constexpr,A2:tl.constexpr,A3:tl.constexpr,
                B0:tl.constexpr,B1:tl.constexpr,B2:tl.constexpr,B3:tl.constexpr,
                BP:tl.constexpr,BC:tl.constexpr):
    p=tl.program_id(0)*BP+tl.arange(0,BP);ch=tl.program_id(1)*BC+tl.arange(0,BC);n=tl.program_id(2)
    x=p%W;y=p//W;q=ch-64
    a=tl.load(H2+n*A0+ch[None,:]*A1+y[:,None]*A2+x[:,None]*A3,(p[:,None]<H*W)&(ch[None,:]<64),other=0)
    b=tl.load(RAW+n*B0+(q[None,:]//4)*B1+(y[:,None]*2+q[None,:]//2%2)*B2+(x[:,None]*2+q[None,:]%2)*B3,
              (p[:,None]<H*W)&(ch[None,:]>=64)&(ch[None,:]<100),other=0)
    tl.store(OUT+(n*H*W+p[:,None])*C+ch[None,:],tl.where(ch[None,:]<64,a,b),(p[:,None]<H*W)&(ch[None,:]<C))


@triton.jit
def _project_shuffle(X,WEIGHT,BIAS,OUT,H:tl.constexpr,W:tl.constexpr,
                     BM:tl.constexpr):
    p=tl.program_id(0)*BM+tl.arange(0,BM);n=tl.program_id(1)
    k=tl.arange(0,32);co=tl.arange(0,16)
    a=tl.load(X+(n*H*W+p[:,None])*32+k[None,:],p[:,None]<H*W,other=0)
    b=tl.load(WEIGHT+co[None,:]*32+k[:,None],co[None,:]<12,other=0)
    acc=tl.dot(a,b,out_dtype=tl.float32)
    bias=tl.load(BIAS+co,co<12,other=0)
    value=(acc+bias[None,:]).to(tl.float16)
    channel=co//4;dy=co//2%2;dx=co%2
    dest=(n*3+channel[None,:])*4*H*W+(p[:,None]//W*2+dy[None,:])*2*W+p[:,None]%W*2+dx[None,:]
    tl.store(OUT+dest,value,(p[:,None]<H*W)&(co[None,:]<12))


class GuidedTail:
    def __init__(self, mono, native, *, backend='native', padding=104, tile=2, fused_output=True, block=64, pack_tile=0):
        if mono.training or not hasattr(mono,'guided_head'):
            raise ValueError('Expected eval guided-subpixel mono network')
        head=mono.guided_head
        if head.conv.weight.dtype!=torch.float16 or not head.conv.weight.is_cuda:
            raise ValueError('Expected FP16 CUDA head')
        if backend not in ('native','cudnn') or padding not in (100,104,112,128):raise ValueError('Unsupported backend/padding')
        if backend=='native' and padding%8:raise ValueError('Native convolution requires aligned channels')
        if block not in (32,64,128):raise ValueError('Unsupported projection tile')
        if pack_tile not in (0,16,32,64):raise ValueError('Unsupported input tile')
        self.pack_tile=pack_tile
        self.native=native;self.backend=backend;self.padding=padding;self.tile=tile;self.fused_output=fused_output;self.block=block
        self.w=F.pad(head.conv.weight.detach(),(0,0,0,0,0,padding-100)).contiguous(memory_format=torch.channels_last)
        self.b=head.conv.bias.detach().clone().contiguous()
        self.wp=head.project.weight.detach().clone().contiguous()
        self.bp=head.project.bias.detach().clone().contiguous()

    def pack(self,h2,raw):
        n,c,h,w=h2.shape
        if c!=64 or raw.ndim!=4 or raw.shape[0]!=n or raw.shape[1] not in (9,16) or raw.shape[-2:]!=(2*h,2*w):
            raise ValueError('Expected aligned H2x64 and Hx9 (or padded Hx16)')
        if h2.dtype!=raw.dtype or h2.dtype!=torch.float16 or h2.device!=raw.device or not h2.is_cuda:
            raise ValueError('Expected same-device CUDA FP16 features')
        out=torch.empty((n,self.padding,h,w),device=h2.device,dtype=h2.dtype,memory_format=torch.channels_last)
        if self.pack_tile:
            _pack_tiled[(triton.cdiv(h*w,self.pack_tile),triton.cdiv(self.padding,32),n)](h2,raw,out,h,w,self.padding,*h2.stride(),*raw.stride(),self.pack_tile,32)
        else:
            _pack[(triton.cdiv(out.numel(),256),)](h2,raw,out,h,w,self.padding,*h2.stride(),*raw.stride(),n,256)
        return out

    def conv(self,x):
        if self.backend=='native':return self.native.conv(x,self.w,self.b,True,self.tile)
        return torch.ops.aten.cudnn_convolution_relu.default(x,self.w,self.b,[1,1],[1,1],[1,1],1)

    def project(self,x):
        if not self.fused_output:return F.pixel_shuffle(F.conv2d(x,self.wp,self.bp),2).contiguous()
        if not x.is_contiguous(memory_format=torch.channels_last):raise ValueError('Expected channels-last projection input')
        n,c,h,w=x.shape
        out=torch.empty((n,3,2*h,2*w),device=x.device,dtype=x.dtype)
        _project_shuffle[(triton.cdiv(h*w,self.block),n)](x,self.wp,self.bp,out,h,w,self.block)
        return out

    def __call__(self,h2,raw):
        if torch.is_grad_enabled():raise RuntimeError('Inference only')
        if getattr(self,'profile',False):
            with torch.profiler.record_function('guided::pack'):x=self.pack(h2,raw)
            with torch.profiler.record_function('guided::conv'):x=self.conv(x)
            with torch.profiler.record_function('guided::project_shuffle'):return self.project(x)
        return self.project(self.conv(self.pack(h2,raw)))


class H16LocalGuidedInference(H16Inference):
    def __init__(self,net,pu,*,native_library,frontend_library,routing_library,head_options=None):
        if net.centering_scale!=16 or net.training or not hasattr(net,'local_fusion'):raise ValueError('Expected eval H16 local guided model')
        self._initialize(net,pu,native_library,frontend_library,routing_library,net._trunk,net._fuse_native_h16,
                         tail_factory=lambda mono,native:GuidedTail(mono,native,**(head_options or {})))

    def __call__(self,*args,profile=False,**kwargs):
        self.tail.profile=profile
        try:return super().__call__(*args,profile=profile,**kwargs)
        finally:self.tail.profile=False


class H8LocalGuidedInference(H8LocalInference):
    def __init__(self,net,pu,*,native_library,frontend_library,routing_library,head_options=None):
        if net.centering_scale!=8 or net.training or not hasattr(net,'local_fusion'):raise ValueError('Expected eval H8 local guided model')
        self._initialize(net,pu,native_library,frontend_library,routing_library,net._trunk,net._fuse_native_h8,
                         tail_factory=lambda mono,native:GuidedTail(mono,native,**(head_options or {})))
        self.pool3=self.pool

    def __call__(self,*args,profile=False,**kwargs):
        self.tail.profile=profile
        try:return super().__call__(*args,profile=profile,**kwargs)
        finally:self.tail.profile=False
