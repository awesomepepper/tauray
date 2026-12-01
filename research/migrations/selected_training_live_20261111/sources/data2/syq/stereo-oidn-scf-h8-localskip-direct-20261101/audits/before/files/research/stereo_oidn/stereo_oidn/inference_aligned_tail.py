"""Conservative FP16 decoder with explicit conv-output rounding before bias.

Preserves the prior compiled path's rounding boundary while using cached HWC
weights and zero-padded input channels. Optional alternate inference backend.
"""
import torch
import torch.nn.functional as F

class AlignedDecoderTail:
    def __init__(self,mono):
        if mono.training or mono.dec_conv1a.weight.dtype!=torch.float16 or not mono.dec_conv1a.weight.is_cuda:
            raise ValueError('Expected FP16 CUDA eval weights')
        self.w1=F.pad(mono.dec_conv1a.weight.detach(),(0,0,0,0,0,7)).contiguous(memory_format=torch.channels_last)
        self.w2=mono.dec_conv1b.weight.detach().clone().contiguous(memory_format=torch.channels_last)
        self.w0=mono.dec_conv0.weight.detach().clone().contiguous(memory_format=torch.channels_last)
        self.b1=mono.dec_conv1a.bias.detach().clone();self.b2=mono.dec_conv1b.bias.detach().clone();self.b0=mono.dec_conv0.bias.detach().clone()
        opts={'triton.cudagraphs':False,'max_autotune':False}
        self.prep=torch.compile(self._prepare,fullgraph=True,options=opts)
        self.activate=torch.compile(lambda x,b:F.relu(x.float()+b.float()[None,:,None,None]).half(),fullgraph=True,options=opts)
        self.finish=torch.compile(lambda x:(x.float()+self.b0.float()[None,:,None,None]).half().contiguous(),fullgraph=True,options=opts)
    def _prepare(self,h2,raw):
        x=torch.cat((F.interpolate(h2,scale_factor=2,mode='nearest'),raw),1)
        return F.pad(x,(0,0,0,0,0,7)).contiguous(memory_format=torch.channels_last)
    @torch.inference_mode()
    def __call__(self,h2,raw):
        x=self.prep(h2,raw)
        # Python call boundaries prevent fusion across the FP16 rounding point.
        x=self.activate(F.conv2d(x,self.w1,padding=1),self.b1)
        x=self.activate(F.conv2d(x,self.w2,padding=1),self.b2)
        return self.finish(F.conv2d(x,self.w0,padding=1))

def configure_h4_inference(adapter, *, fuse_encoder=True):
    """Configure a fresh H4-return Staged adapter, not the training model.

    The caller must load the final checkpoint, move to CUDA FP16, and call eval
    first. This takes immutable weight snapshots: rebuild after changing weights.
    Warm up outside steady-state timing. Preserve the original adapter as a
    baseline by passing a NEW adapter here. No automatic renderer registration.
    Revalidate numerical quality for other checkpoints, precisions or resolutions.
    """
    if adapter.net.__class__.__name__ != 'H4ReturnStereoCenterFusionOIDN':
        raise ValueError('Only the measured SCF H4-return adapter is supported')
    adapter.fn_h1=AlignedDecoderTail(adapter.net.mono)
    if fuse_encoder:
        from .inference_blocks import FusedBlocks
        adapter.fn_encode=FusedBlocks(adapter.net.mono).encode
    return adapter
