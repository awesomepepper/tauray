"""Opt-in cuDNN fused blocks for SCF inference. No training/state-dict mutation."""
import torch
import torch.nn.functional as F

class FusedBlocks:
    def __init__(self,mono):
        if mono.training:raise ValueError('Expected eval mode')
        if mono.enc_conv0.weight.dtype!=torch.float16 or not mono.enc_conv0.weight.is_cuda:
            raise ValueError('Expected FP16 CUDA weights')
        self.layers={}
        for name in ('enc_conv0','enc_conv1','enc_conv2','enc_conv3','enc_conv4',
                     'enc_conv5a','enc_conv5b','dec_conv4a','dec_conv4b',
                     'dec_conv3a','dec_conv3b','dec_conv2a','dec_conv2b'):
            c=getattr(mono,name)
            self.layers[name]=(c.weight.detach().clone().contiguous(memory_format=torch.channels_last),
                               c.bias.detach().clone(),list(c.stride),list(c.padding),list(c.dilation),c.groups)
        opts={'triton.cudagraphs':False,'max_autotune':False}
        self.layout=torch.compile(lambda x:x.contiguous(memory_format=torch.channels_last),fullgraph=True,options=opts)
        self.pool=torch.compile(lambda x:F.max_pool2d(x,2,2),fullgraph=True,options=opts)
        self.join=torch.compile(lambda x,s:torch.cat((F.interpolate(x,scale_factor=2,mode='nearest'),s),1).contiguous(memory_format=torch.channels_last),fullgraph=True,options=opts)
        self.to_nchw=torch.compile(lambda x:x.contiguous(),fullgraph=True,options=opts)

    def conv(self,name,x):
        w,b,s,p,d,g=self.layers[name]
        return torch.ops.aten.cudnn_convolution_relu.default(x,w,b,s,p,d,g)

    @torch.inference_mode()
    def encode(self,inputs):
        b=inputs.shape[0];raw=inputs.flatten(0,1)
        x=self.layout(raw)
        x=self.conv('enc_conv0',x);x=self.conv('enc_conv1',x)
        pool1=self.pool(x);pool2=self.pool(self.conv('enc_conv2',pool1))
        pool1=self.to_nchw(pool1);pool2=self.to_nchw(pool2)
        return dict(input=inputs,pool1=pool1.reshape(b,2,*pool1.shape[1:]),pool2=pool2.reshape(b,2,*pool2.shape[1:]))

    @torch.inference_mode()
    def trunk(self,pool2):
        p=self.layout(pool2)
        skip=self.pool(self.conv('enc_conv3',p))
        x=self.pool(self.conv('enc_conv4',skip))
        x=self.conv('enc_conv5a',x);x=self.conv('enc_conv5b',x)
        x=self.conv('dec_conv4a',self.join(x,skip));x=self.conv('dec_conv4b',x)
        x=self.conv('dec_conv3a',self.join(x,p));x=self.conv('dec_conv3b',x)
        return x

    @torch.inference_mode()
    def decode_h2(self,joined):
        x=self.conv('dec_conv2a',self.layout(joined))
        return self.conv('dec_conv2b',x)
