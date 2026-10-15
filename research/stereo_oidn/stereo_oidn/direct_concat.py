"""DC6-OIDN: 18-channel direct concatenation, one UNet, six native-eye outputs."""
import copy
import torch
from torch import nn

MODEL_ID='direct-concat-6ch-oidn'

class DirectConcat6OIDN(nn.Module):
    model_id=MODEL_ID
    def __init__(self,official):
        super().__init__()
        self.network=copy.deepcopy(official)
        assert official.enc_conv0.weight.shape==(32,9,3,3)
        assert official.dec_conv1a.weight.shape==(64,73,3,3)
        assert official.dec_conv0.weight.shape==(3,32,3,3)
        for name,ic,oc in [('enc_conv0',18,32),('dec_conv1a',82,64),('dec_conv0',32,6)]:
            old=getattr(official,name)
            new=nn.Conv2d(ic,oc,3,padding=1,device=old.weight.device,dtype=old.weight.dtype)
            with torch.no_grad():
                if name=='enc_conv0':
                    new.weight[:,:9].copy_(old.weight*.5)
                    new.weight[:,9:].copy_(old.weight*.5)
                    new.bias.copy_(old.bias)
                elif name=='dec_conv1a':
                    new.weight[:,:64].copy_(old.weight[:,:64])
                    new.weight[:,64:73].copy_(old.weight[:,64:]*.5)
                    new.weight[:,73:82].copy_(old.weight[:,64:]*.5)
                    new.bias.copy_(old.bias)
                else:
                    new.weight[:3].copy_(old.weight);new.weight[3:].copy_(old.weight)
                    new.bias[:3].copy_(old.bias);new.bias[3:].copy_(old.bias)
            setattr(self.network,name,new)
        if hasattr(self.network, 'in_channels'):
            self.network.in_channels = 18
        if hasattr(self.network, 'out_channels'):
            self.network.out_channels = 6
        assert sum(p.numel() for p in self.parameters())-sum(p.numel() for p in official.parameters())==8643

    def forward(self,value,geometry=None):
        if value.ndim!=5 or value.shape[1]!=2 or value.shape[2]!=9:
            raise ValueError('DC6 requires [B,2,9,H,W] ordered left,right')
        b,_,_,h,w=value.shape
        if h%16 or w%16:raise ValueError('Pad each eye to multiples of 16 before DC6')
        joined=torch.cat((value[:,0],value[:,1]),dim=1)
        return self.network(joined).reshape(b,2,3,h,w)
