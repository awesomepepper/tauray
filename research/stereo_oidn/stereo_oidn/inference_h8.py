"""Opt-in SCF H8->H8 inference assembly. Original checkpoint/model stays intact.

All native library paths are explicit. Eval FP16 CUDA/SM86 only. Geometry must
be freshly prepared at H8 sample centers, with original surface-valid masks.
No CUDA Graph, fastMath, local-skip branch or reduced-precision surface geometry.
"""
import torch
from torch.nn import functional as F
from .inference_blocks import FusedBlocks
from .inference_aligned_tail import AlignedDecoderTail
from .inference_io_decoder import HWCH2,HWCTail,join_hwc
from .inference_native_cuda import Native,H2,Tail
from .inference_frontend import Front,Encoder
from .inference_routing import Routing,H8RoutingForward

NAMES=('encode','importance','splat','fusion','center_trunk','gather','native_h4','join_h2','decode_h2','decode_h1')
OPTIONS={'triton.cudagraphs':False,'max_autotune':False}
class H8Inference:
    kind='h8'
    def __init__(self,net,pu,*,native_library,frontend_library,routing_library):
        if net.training or getattr(net,'centering_scale',None)!=8 or getattr(net,'branching_scale',None)!=8:
            raise ValueError('Expected an eval SCF H8->H8 network')
        if hasattr(net,'local_fusion'):raise ValueError('LocalSkip model requires its own adapter')
        self.net=net
        self.native=Native(pu,native_library)
        self.front=Front(self.native.g['PU_NORM_SCALE'],padded=True,library=frontend_library)
        self.blocks=FusedBlocks(net.mono);self.encoder=Encoder(self.blocks,padded=True,fused_pool=True)
        self.h2=H2(HWCH2(net.mono),self.native)
        self.tail=Tail(HWCTail(AlignedDecoderTail(net.mono)),self.native)
        self.importance=torch.compile(self._importance,fullgraph=True,options=OPTIONS)
        self.fusion=torch.compile(self._fusion,fullgraph=True,options=OPTIONS)
        self.trunk=torch.compile(net._trunk,fullgraph=True,options=OPTIONS)
        self.pool3=torch.compile(lambda x:F.max_pool2d(x,2,2).contiguous(),fullgraph=True,options=OPTIONS)
        self.h4_weights=[(m.weight.detach().contiguous(memory_format=torch.channels_last),m.bias.detach().contiguous()) for m in (net.mono.dec_conv3a,net.mono.dec_conv3b)]
        self.routing=Routing(routing_library)
        self.dispatch=H8RoutingForward(self,self.routing)

    def encode(self,x):
        front=self.encoder.encode(x);p2=front['pool2']
        p=self.pool3(self.blocks.conv('enc_conv3',self.blocks.layout(p2.flatten(0,1))))
        front['pool3']=p.reshape(x.shape[0],2,*p.shape[1:]);return front

    def _importance(self,source,features,ratio):
        q=torch.cat((torch.log1p(source.center_depth.clamp_min(0))/16,source.visibility,(source.grid*ratio).movedim(-1,2).clamp(-1,1)),2)
        return 12*torch.tanh(self.net.source_importance(q.flatten(0,1).to(features.dtype)))

    def _fusion(self,routed,support):
        l,r=routed[:,0],routed[:,1];sl,sr=support[:,0],support[:,1]
        with torch.autocast('cuda',enabled=False):
            base=((l.float()*sl.float()+r.float()*sr.float())/(sl.float()+sr.float()).clamp_min(1e-8)).to(routed.dtype)
        x=torch.cat((torch.cat((l,r,sl,sr),1),torch.cat((r,l,sr,sl),1)),0)
        a,b=self.net.center_fusion.residual(x).chunk(2,0);coverage=(sl+sr).clamp(0,1)
        return (base+.5*(a+b))*(coverage>0),coverage

    def local_or_h4(self,r,front):
        x=join_hwc(r.flatten(0,1),front['pool2'].flatten(0,1))
        for w,b in self.h4_weights:x=self.native.conv(x,w,b,True,2)
        return x.reshape(r.shape[0],2,*x.shape[1:])

    def __call__(self,x,geometry,events=None,*,profile=False):
        return self.dispatch(x,geometry,events,profile=profile)
