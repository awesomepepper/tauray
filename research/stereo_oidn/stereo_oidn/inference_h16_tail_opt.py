"""Opt-in H16 tail: FP32-accumulating cuDNN and exact RGB bias/layout fusion."""
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

@triton.jit
def _rgb_bias(X,B,O,HW:tl.constexpr,N:tl.constexpr,BLOCK:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    valid=i<N*3*HW
    pixel=i%HW;channel=i//HW%3;eye=i//(HW*3)
    value=tl.load(X+(eye*HW+pixel)*8+channel,valid,other=0).to(tl.float32)
    bias=tl.load(B+channel).to(tl.float32)
    tl.store(O+i,value+bias,valid)

def rgb_bias(x,b):
    assert x.ndim==4 and x.shape[1]==8 and x.is_contiguous(memory_format=torch.channels_last)
    assert x.dtype==b.dtype==torch.float16 and b.shape==(8,) and b.is_contiguous()
    n,_,h,w=x.shape
    out=torch.empty((n,3,h,w),device=x.device,dtype=x.dtype)
    _rgb_bias[(triton.cdiv(out.numel(),256),)](x,b,out,h*w,n,256,enable_fp_fusion=False)
    return out

class H16TailBackend:
    def __init__(self,adapter):
        if adapter.scale!=16 or adapter.local is not None:raise ValueError('Plain H16 only')
        self.enabled=True
        self.reference=adapter.native.conv
        self.tail_reference=adapter.tail
        self.bias_layout_checked=False
        adapter.native.conv=self.conv
        adapter.tail=self

    def __getattr__(self,name):return getattr(self.tail_reference,name)

    def conv(self,x,w,b,relu=True,tile=1):
        shape=(x.shape[0],x.shape[1],x.shape[2],x.shape[3],w.shape[0])
        if self.enabled and shape==(2,64,1760,1680,32) and relu:
            return torch.ops.aten.cudnn_convolution_relu.default(x,w,b,[1,1],[1,1],[1,1],1)
        return self.reference(x,w,b,relu,tile)

    def __call__(self,x,raw):
        if not self.enabled or raw.shape!=(2,9,1760,1680):return self.tail_reference(x,raw)
        if torch.is_grad_enabled():raise RuntimeError('Inference only')
        tail=self.tail_reference;b=tail.base;n=tail.native
        x=b.prep(x,raw)
        x=n.conv(x,b.w1,b.b1,True,tail.tile)
        x=n.conv(x,b.w2,b.b2,True,0)
        z=F.conv2d(x,tail.w0,None,padding=1)
        out=rgb_bias(z,tail.b0)
        if not self.bias_layout_checked:
            expected=F.conv2d(x,tail.w0,tail.b0,padding=1)[:,:3].contiguous()
            assert torch.equal(out,expected),'Bias/layout fusion changed cuDNN half output'
            self.bias_layout_checked=True
        return out
