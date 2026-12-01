"""Opt-in H16 NHWC skip storage; preserve FP16 values and original convolutions."""
import torch
import torch.nn.functional as F
from .inference_h8 import OPTIONS

class H16Layouts:
    def __init__(self,adapter):
        if adapter.scale!=16 or adapter.local is not None:
            raise ValueError('Only plain H16 is in the current validation scope')
        self.adapter=adapter
        self.reference=adapter.encode
        self.enabled=True
        self.pool=torch.compile(lambda x:F.max_pool2d(x,2,2),fullgraph=True,options=OPTIONS)
        adapter.encode=self.encode

    def encode(self,inputs):
        if not self.enabled:return self.reference(inputs)
        if torch.is_grad_enabled():raise RuntimeError('Inference only')
        a=self.adapter;e=a.blocks;encoder=a.encoder
        x=e.layout(inputs.flatten(0,1));w,b,s,p,d,g=encoder.first
        x=torch.ops.aten.cudnn_convolution_relu.default(x,w,b,s,p,d,g)
        x=e.conv('enc_conv1',x)
        out={'input':inputs[:,:,:9]}
        for level,name in ((1,'enc_conv2'),(2,'enc_conv3'),(3,'enc_conv4')):
            x=self.pool(x)
            out['pool'+str(level)]=x.reshape(inputs.shape[0],2,*x.shape[1:])
            x=e.conv(name,x)
        # Routing consumes NCHW. Keep only the final, much smaller conversion.
        x=a.pool(x)
        out['pool4']=x.reshape(inputs.shape[0],2,*x.shape[1:])
        return out
