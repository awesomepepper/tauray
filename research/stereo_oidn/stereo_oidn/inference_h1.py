"""H1->H1 inference: full-resolution routing and original PyTorch operations.

The SM89 optimization is cuDNN channels-last convolution storage. FP32 splat,
central H upsample-before-gather, raw 9-channel skip and all weights remain
those of the frozen H1 model. This adapter cannot consume H2 geometry.
"""
import copy
import sys
import torch
from torch.nn import functional as F

NAMES = ('encode','importance','splat','fusion','center_trunk','gather','decode_h1','output_layout')


class H1Inference:
    def __init__(self, net, *, channels_last=True):
        if net.centering_scale != 1 or net.branching_scale != 1:
            raise ValueError('H1 weights and H1 model required')
        self.net = copy.deepcopy(net).eval()
        self.channels_last = channels_last
        if channels_last:
            self.net.to(memory_format=torch.channels_last)
        self.splat = sys.modules[net.__class__.__module__].importance_splat

    def layout(self, value):
        return value.contiguous(memory_format=torch.channels_last) if self.channels_last else value

    def __call__(self, value, geometry, meter):
        if torch.is_grad_enabled():
            raise RuntimeError('Inference only')
        b, eyes, channels, h, w = value.shape
        if (eyes,channels)!=(2,9) or geometry.image_size!=(h,w) or set(geometry.levels)!={1}:
            raise ValueError('H1 requires [B,2,9,H,W] and native scale=1 geometry')
        source=geometry.levels[1]
        if source.grid.shape!=(b,2,h,w,2):
            raise ValueError('H1 maps must come from full-resolution depth')
        ch,cw=geometry.center_size
        net=self.net
        local=meter.run('network.encode',lambda:net._front(self.layout(value.flatten(0,1))))

        def importance():
            ratio=source.grid.new_tensor((cw/w,ch/h))
            inputs=torch.cat((torch.log1p(source.center_depth.clamp_min(0))/16,
                source.visibility,(source.grid*ratio).movedim(-1,2).clamp(-1,1)),2)
            return 12*torch.tanh(net.source_importance(self.layout(inputs.flatten(0,1).to(local.dtype))))
        logits=meter.run('network.importance',importance)

        def splat():
            routed,support=self.splat(local,source.grid.flatten(0,1),source.valid.flatten(0,1),logits,output_size=(ch,cw))
            return routed.to(local.dtype),support.to(local.dtype)
        routed,support=meter.run('network.splat',splat)
        center,coverage=meter.run('network.fusion',net.center_fusion,
            routed.reshape(b,2,32,ch,cw),support.reshape(b,2,1,ch,cw))
        center_h2=meter.run('network.center_trunk',lambda:net._trunk(self.layout(center)))
        outputs=[]
        for eye in range(2):
            def gather():
                with torch.autocast(device_type=value.device.type,enabled=False):
                    full=F.interpolate(center_h2.float(),scale_factor=2,mode='nearest')
                    g=source.grid[:,eye].float();mask=source.valid[:,eye].float()
                    s=F.grid_sample(coverage.float(),g,align_corners=False)*mask
                    r=F.grid_sample(full,g,align_corners=False)*mask*(s>0)
                return r.to(center_h2.dtype)
            returned=meter.run('network.gather',gather)
            outputs.append(meter.run('network.decode_h1',lambda:net._tail(self.layout(returned),self.layout(value[:,eye]))))
        return meter.run('network.output_layout',lambda:torch.stack(outputs,1).contiguous())
