"""Opt-in H16 tail backend selection, FP16 storage with FP32 accumulation."""
import torch
import torch.nn.functional as F

class H16TailBackend:
    def __init__(self,adapter):
        if adapter.scale!=16 or adapter.local is not None:raise ValueError('Plain H16 only')
        self.enabled=True
        self.reference=adapter.native.conv
        adapter.native.conv=self.conv

    def conv(self,x,w,b,relu=True,tile=1):
        shape=(x.shape[0],x.shape[1],x.shape[2],x.shape[3],w.shape[0])
        if self.enabled and shape==(2,64,1760,1680,32) and relu:
            return torch.ops.aten.cudnn_convolution_relu.default(x,w,b,[1,1],[1,1],[1,1],1)
        if self.enabled and shape==(2,32,1760,1680,8) and not relu:
            return F.conv2d(x,w,b,padding=1)
        return self.reference(x,w,b,relu,tile)
