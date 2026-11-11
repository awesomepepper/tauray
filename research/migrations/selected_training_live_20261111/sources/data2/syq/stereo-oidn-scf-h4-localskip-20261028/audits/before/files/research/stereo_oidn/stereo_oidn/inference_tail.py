"""Experimental inference-only decoder tails inspired by OIDN's CUDA backend.

No parameters are retrained. Immutable weights are prepacked once. CUDA-only,
FP16 storage, no autograd. These adapters are opt-in and do not change training.
The backend is cuDNN, not the OIDN RT API; quality/performance must be validated.
"""
import torch
import torch.nn.functional as F

def _packed(weight):
    return weight.detach().clone().contiguous(memory_format=torch.channels_last)

class FusedDecoderTail:
    def __init__(self, mono, *, split=False, padded=False, compile_prep=True):
        if mono.training:
            raise ValueError('Expected an eval model')
        if mono.dec_conv1a.weight.dtype != torch.float16 or not mono.dec_conv1a.weight.is_cuda:
            raise ValueError('Expected FP16 CUDA weights')
        self.split=split;self.padded=padded
        w=mono.dec_conv1a.weight.detach()
        self.w1=_packed(w if not padded else F.pad(w,(0,0,0,0,0,7)))
        self.w1_main=_packed(w[:,:64])
        self.w1_skip=_packed(w[:,64:] if not padded else F.pad(w[:,64:],(0,0,0,0,0,7)))
        self.w2=_packed(mono.dec_conv1b.weight)
        self.w0=_packed(mono.dec_conv0.weight)
        self.b1=mono.dec_conv1a.bias.detach().clone()
        self.b2=mono.dec_conv1b.bias.detach().clone()
        self.b0=mono.dec_conv0.bias.detach().clone()
        self.prep=self._prepare
        self.finish=self._finish
        if compile_prep:
            opts={'triton.cudagraphs':False,'max_autotune':False}
            self.prep=torch.compile(self._prepare,fullgraph=True,options=opts)
            self.finish=torch.compile(self._finish,fullgraph=True,options=opts)

    def _prepare(self,h2,raw):
        up=F.interpolate(h2,scale_factor=2,mode='nearest')
        if self.split:
            raw=F.pad(raw,(0,0,0,0,0,7)) if self.padded else raw
            return (up.contiguous(memory_format=torch.channels_last),
                    raw.contiguous(memory_format=torch.channels_last))
        joined=torch.cat((up,raw),1)
        if self.padded:joined=F.pad(joined,(0,0,0,0,0,7))
        return joined.contiguous(memory_format=torch.channels_last)

    def _finish(self,x):
        return F.conv2d(x,self.w0,self.b0,padding=1).contiguous()

    @torch.inference_mode()
    def __call__(self,h2,raw):
        if h2.dtype != torch.float16 or raw.dtype != torch.float16:
            raise ValueError('FP16 inputs required')
        if self.split:
            up,skip=self.prep(h2,raw)
            # No activation on the first branch. Bias is applied exactly once.
            a=F.conv2d(up,self.w1_main,padding=1)
            x=torch.ops.aten.cudnn_convolution_add_relu.default(
                skip,self.w1_skip,a,1.,self.b1,[1,1],[1,1],[1,1],1)
        else:
            joined=self.prep(h2,raw)
            x=torch.ops.aten.cudnn_convolution_relu.default(
                joined,self.w1,self.b1,[1,1],[1,1],[1,1],1)
        x=torch.ops.aten.cudnn_convolution_relu.default(
            x,self.w2,self.b2,[1,1],[1,1],[1,1],1)
        return self.finish(x)
