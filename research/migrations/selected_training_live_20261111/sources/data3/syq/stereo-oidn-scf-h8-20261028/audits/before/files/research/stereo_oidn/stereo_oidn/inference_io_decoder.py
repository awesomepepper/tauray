"""Opt-in SCF inference candidates: explicit rounding, HWC decoder and PU packing.

No training/model changes. Caller supplies the original PU constants and functions.
Transcendentals deliberately use PyTorch, rather than approximating pow/log/exp.
"""
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

@triton.jit
def _join_tiled(A,B,O,H:tl.constexpr,W:tl.constexpr,CA:tl.constexpr,CB:tl.constexpr,CO:tl.constexpr,
          A0:tl.constexpr,A1:tl.constexpr,A2:tl.constexpr,A3:tl.constexpr,
          B0:tl.constexpr,B1:tl.constexpr,B2:tl.constexpr,B3:tl.constexpr,
          BP:tl.constexpr,BC:tl.constexpr):
    p=tl.program_id(0)*BP+tl.arange(0,BP);c=tl.program_id(1)*BC+tl.arange(0,BC);n=tl.program_id(2)
    y=p//W;x=p%W
    a=tl.load(A+n*A0+c[None,:]*A1+(y[:,None]//2)*A2+(x[:,None]//2)*A3,(p[:,None]<H*W)&(c[None,:]<CA),other=0)
    b=tl.load(B+n*B0+(c[None,:]-CA)*B1+y[:,None]*B2+x[:,None]*B3,(p[:,None]<H*W)&(c[None,:]>=CA)&(c[None,:]<CA+CB),other=0)
    tl.store(O+(n*H*W+p[:,None])*CO+c[None,:],tl.where(c[None,:]<CA,a,b),(p[:,None]<H*W)&(c[None,:]<CO))

@triton.jit
def _join(A,B,O,H:tl.constexpr,W:tl.constexpr,CA:tl.constexpr,CB:tl.constexpr,CO:tl.constexpr,
          A0:tl.constexpr,A1:tl.constexpr,A2:tl.constexpr,A3:tl.constexpr,
          B0:tl.constexpr,B1:tl.constexpr,B2:tl.constexpr,B3:tl.constexpr,N:tl.constexpr,BLOCK:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK);ok=i<N*H*W*CO
    c=i%CO;p=i//CO;x=p%W;y=(p//W)%H;n=p//(W*H)
    a=tl.load(A+n*A0+c*A1+(y//2)*A2+(x//2)*A3,ok&(c<CA),other=0)
    b=tl.load(B+n*B0+(c-CA)*B1+y*B2+x*B3,ok&(c>=CA)&(c<CA+CB),other=0)
    tl.store(O+i,tl.where(c<CA,a,b),ok)

def join_hwc(a,b,pad=0):
    assert a.ndim==b.ndim==4 and a.shape[0]==b.shape[0] and a.shape[-2]*2==b.shape[-2] and a.shape[-1]*2==b.shape[-1]
    assert a.dtype==b.dtype==torch.float16 and a.is_cuda and b.is_cuda
    n,cb,h,w=b.shape;ca=a.shape[1];co=ca+cb+pad
    out=torch.empty((n,co,h,w),device=a.device,dtype=a.dtype,memory_format=torch.channels_last)
    _join_tiled[(triton.cdiv(h*w,32),triton.cdiv(co,32),n)](a,b,out,h,w,ca,cb,co,*a.stride(),*b.stride(),32,32)
    return out

@triton.jit
def _bias(X,B,O,C:tl.constexpr,HW:tl.constexpr,TOTAL:tl.constexpr,RELU:tl.constexpr,NCHW:tl.constexpr,BLOCK:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK);ok=i<TOTAL
    ch=i%C;v=tl.load(X+i,ok,other=0).to(tl.float32)+tl.load(B+ch)
    if RELU:v=tl.maximum(v,0.)
    j=i
    if NCHW:j=(i//(HW*C))*HW*C+ch*HW+(i//C)%HW
    tl.store(O+j,v,ok)

def bias_round(x,b,relu=True,nchw=False):
    assert x.is_contiguous(memory_format=torch.channels_last) and x.dtype==b.dtype==torch.float16
    out=torch.empty(x.shape,device=x.device,dtype=x.dtype,memory_format=torch.contiguous_format if nchw else torch.channels_last)
    _bias[(triton.cdiv(x.numel(),256),)](x,b,out,x.shape[1],x.shape[2]*x.shape[3],x.numel(),relu,nchw,256,enable_fp_fusion=False)
    return out

class HWCTail:
    def __init__(self,baseline):
        for name in ('w1','w2','w0','b1','b2','b0'):setattr(self,name,getattr(baseline,name))
    def prep(self,h2,raw):return join_hwc(h2,raw,7)
    def activate(self,x,b):return bias_round(x,b)
    def finish(self,x):return bias_round(x,self.b0,relu=False,nchw=True)
    def __call__(self,h2,raw):
        x=self.prep(h2,raw)
        x=self.activate(F.conv2d(x,self.w1,padding=1),self.b1)
        x=self.activate(F.conv2d(x,self.w2,padding=1),self.b2)
        return self.finish(F.conv2d(x,self.w0,padding=1))

class HWCH2:
    def __init__(self,mono):
        self.w1=mono.dec_conv2a.weight.detach().clone().contiguous(memory_format=torch.channels_last)
        self.w2=mono.dec_conv2b.weight.detach().clone().contiguous(memory_format=torch.channels_last)
        self.b1=mono.dec_conv2a.bias.detach().clone();self.b2=mono.dec_conv2b.bias.detach().clone()
    def join(self,returned,local):return join_hwc(returned.flatten(0,1),local.flatten(0,1))
    def __call__(self,x):
        x=bias_round(F.conv2d(x,self.w1,padding=1),self.b1)
        return bias_round(F.conv2d(x,self.w2,padding=1),self.b2)

@triton.jit
def _pack(V,P,L,A,N,O,H:tl.constexpr,W:tl.constexpr,
          AS0:tl.constexpr,AS1:tl.constexpr,AS2:tl.constexpr,AS3:tl.constexpr,
          NS0:tl.constexpr,NS1:tl.constexpr,NS2:tl.constexpr,NS3:tl.constexpr,
          PA:tl.constexpr,PB:tl.constexpr,PD:tl.constexpr,PE:tl.constexpr,PG:tl.constexpr,
          Y0:tl.constexpr,Y1:tl.constexpr,SCALE:tl.constexpr,BLOCK:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK);valid=i<18*H*W
    e=i//(9*H*W);ch=(i//(H*W))%9;cc=ch%3;p=i%(H*W);y=p//W;x=p%W
    j=(e*3+cc)*H*W+p
    v=tl.load(V+j,valid&(ch<3),other=0);pw=tl.load(P+j,valid&(ch<3),other=0);lg=tl.load(L+j,valid&(ch<3),other=0)
    pu=tl.where(v<=Y0,PA*v,tl.where(v<=Y1,PB*pw+PD,PE*lg+PG))*SCALE
    a=tl.load(A+e*AS0+cc*AS1+y*AS2+x*AS3,valid&(ch>=3)&(ch<6),other=0.)
    n=tl.load(N+e*NS0+cc*NS1+y*NS2+x*NS3,valid&(ch>=6),other=0.)
    a=tl.where((a==a)&(tl.abs(a)!=float('inf')),a,0.);n=tl.where((n==n)&(tl.abs(n)!=float('inf')),n,0.)
    a=tl.minimum(tl.maximum(a,0.),1.);n=tl.minimum(tl.maximum(n,-1.),1.)*.5+.5
    tl.store(O+i,tl.where(ch<3,pu,tl.where(ch<6,a,n)),valid)

@triton.jit
def _inverse_combine(X,P,E,EXP,O,TOTAL:tl.constexpr,PA:tl.constexpr,PF:tl.constexpr,X0:tl.constexpr,X1:tl.constexpr,BLOCK:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK);ok=i<TOTAL
    x=tl.load(X+i,ok,other=0.);p=tl.load(P+i,ok,other=0.);e=tl.load(E+i,ok,other=0.)
    # Tensor division is RN; constants use PyTorch's scalar reciprocal convention.
    y=tl.where(x<=X0,x*(1./PA),tl.where(x<=X1,p,e-PF))
    tl.store(O+i,tl.div_rn(y,tl.load(EXP)),ok)

class ConservativePU:
    def __init__(self,pu):
        self.pu=pu;self.g=pu.forward.__globals__
    def pack(self,color,albedo,normal,exposure):
        g=self.g;v=(color*exposure).contiguous()
        pw=torch.pow(v,g['PU_C']);lg=torch.log(v+g['PU_F'])
        h,w=color.shape[-2:];out=torch.empty((1,2,9,h,w),device=color.device,dtype=torch.float16)
        keys=('A','B','D','E','G','Y0','Y1','NORM_SCALE')
        _pack[(triton.cdiv(out.numel(),256),)](v,pw,lg,albedo,normal,out,h,w,*albedo.stride(),*normal.stride(),
            *(g['PU_'+k] for k in keys),256,enable_fp_fusion=False)
        return out
    def inverse(self,y,exposure):
        g=self.g;x=(y.float().clamp_min(0)/g['PU_NORM_SCALE']).contiguous()
        pw=torch.pow((x-g['PU_D'])/g['PU_B'],1./g['PU_C'])
        ex=torch.exp((x-g['PU_G'])/g['PU_E']);out=torch.empty_like(x)
        _inverse_combine[(triton.cdiv(x.numel(),256),)](x,pw,ex,exposure,out,x.numel(),g['PU_A'],g['PU_F'],g['PU_X0'],g['PU_X1'],256,enable_fp_fusion=False)
        return out
