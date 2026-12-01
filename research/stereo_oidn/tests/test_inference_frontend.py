"""Requires explicit SCF_FRONTEND_LIBRARY; does not substitute for real-scene gates."""
import os
import pytest
import torch
import torch.nn.functional as F
from test_inference_native_cuda import PU,PU_NORM_SCALE

@pytest.fixture
def front():
    if not torch.cuda.is_available() or not os.getenv('SCF_FRONTEND_LIBRARY'):
        pytest.skip('requires CUDA and explicit SCF_FRONTEND_LIBRARY')
    from stereo_oidn.inference_frontend import Front
    return Front(PU_NORM_SCALE,padded=True,library=os.environ['SCF_FRONTEND_LIBRARY'])

def reference_exposure(color):
    lum=color[:,0]*.212671+color[:,1]*.715160+color[:,2]*.072169
    bins=F.avg_pool2d(lum[:,None],16,16).flatten(1);mask=bins>1e-8;count=mask.sum(1)
    mean=torch.where(mask,torch.log2(bins.clamp_min(1e-8)),0).sum(1)/count.clamp_min(1)
    eyes=torch.where(count>0,.18/torch.exp2(mean),1)
    return torch.exp(torch.log(eyes).mean())

@pytest.mark.parametrize('layout',['nchw','nhwc','strided'])
@pytest.mark.parametrize('case',['zero','constant','wide-range','random'])
@torch.inference_mode()
def test_shared_exposure(front,layout,case):
    torch.manual_seed(311)
    x=torch.rand(2,3,64,96,device='cuda')
    if case=='zero':x.zero_()
    elif case=='constant':x.fill_(.18)
    elif case=='wide-range':x=torch.logspace(-12,7,x.numel(),device='cuda').reshape_as(x)
    if layout=='nhwc':x=x.contiguous(memory_format=torch.channels_last)
    elif layout=='strided':x=x[...,::2]
    expected=reference_exposure(x);actual=front.exposure(x)
    assert bool(torch.isfinite(actual))
    assert abs(float(actual/expected)-1)<3e-6

@pytest.mark.parametrize('layout',['nchw','nhwc','strided'])
@torch.inference_mode()
def test_padded_pack_exact(front,layout):
    x=torch.logspace(-10,5,2*3*34*46,device='cuda').reshape(2,3,34,46)
    a=torch.randn_like(x);n=torch.randn_like(x)
    a[0,0,0,:3]=torch.tensor([float('nan'),float('inf'),-float('inf')],device='cuda')
    n[1,1,0,:3]=a[0,0,0,:3]
    if layout=='nhwc':x,a,n=[v.contiguous(memory_format=torch.channels_last) for v in (x,a,n)]
    elif layout=='strided':x,a,n=[v[...,::2] for v in (x,a,n)]
    exp=torch.tensor(.713,device='cuda')
    clean=lambda v:torch.nan_to_num(v,nan=0.,posinf=0.,neginf=0.)
    ref=torch.cat((PU.forward(x*exp),clean(a).clamp(0,1),clean(n).clamp(-1,1)*.5+.5),1)[None].half()
    out=front.pack(x,a,n,exp)
    assert torch.equal(out[:,:,:9],ref) and bool((out[:,:,9:]==0).all())
    assert out.flatten(0,1).is_contiguous(memory_format=torch.channels_last)

def test_refuses_autograd(front):
    with pytest.raises(RuntimeError,match='Inference-only'):
        front.exposure(torch.ones(2,3,32,32,device='cuda'))

@torch.inference_mode()
def test_bad_exposure_shape(front):
    with pytest.raises(AssertionError):front.exposure(torch.ones(2,3,31,32,device='cuda'))

@pytest.mark.parametrize('padded',[False,True])
@torch.inference_mode()
def test_encoder_layout_pool_and_immutable_weights(front,padded):
    from stereo_oidn.inference_frontend import Encoder
    torch.manual_seed(91)
    class Base:
        def __init__(self):
            self.layers={}
            for name,ci,co in [('enc_conv0',9,32),('enc_conv1',32,32),('enc_conv2',32,48)]:
                w=(torch.randn(co,ci,3,3,device='cuda')*.02).half().contiguous(memory_format=torch.channels_last)
                b=(torch.randn(co,device='cuda')*.02).half()
                self.layers[name]=(w,b,[1,1],[1,1],[1,1],1)
        def layout(self,x):return x.contiguous(memory_format=torch.channels_last)
        def conv(self,name,x):
            w,b,s,p,d,g=self.layers[name]
            return torch.ops.aten.cudnn_convolution_relu.default(x,w,b,s,p,d,g)
        def pool(self,x):return F.max_pool2d(x,2,2)
        def to_nchw(self,x):return x.contiguous()
    b=Base();original={k:tuple(v.clone() if torch.is_tensor(v) else v for v in values) for k,values in b.layers.items()}
    x=torch.randn(2,9,64,96,device='cuda').half().contiguous(memory_format=torch.channels_last)
    p1=b.pool(b.conv('enc_conv1',b.conv('enc_conv0',x)))
    p2=b.pool(b.conv('enc_conv2',p1))
    inp=F.pad(x,(0,0,0,0,0,7)).contiguous(memory_format=torch.channels_last) if padded else x
    out=Encoder(b,padded=padded).encode(inp[None])
    for k,ref in [('pool1',p1),('pool2',p2)]:
        delta=(out[k][0]-ref).abs()
        if padded:assert float(delta.max())<.001
        else:assert torch.equal(out[k][0],ref)
    assert torch.equal(out['input'][0],x)
    assert all(torch.equal(b.layers[k][0],original[k][0]) and torch.equal(b.layers[k][1],original[k][1]) for k in original)
