"""Explicit CUDA library required; skipped tests are not GPU validation."""
import os
import pytest
import torch
import torch.nn.functional as F

@pytest.fixture
def routing():
    if not torch.cuda.is_available() or not os.environ.get('SCF_ROUTING_LIBRARY'):
        pytest.skip('requires CUDA and SCF_ROUTING_LIBRARY')
    from stereo_oidn.inference_routing import Routing
    return Routing(library=os.environ['SCF_ROUTING_LIBRARY'])

@pytest.mark.parametrize('case', ['random','collision','invalid','zero','extreme'])
@pytest.mark.parametrize('channels', [32,48,64,80])
@torch.inference_mode()
def test_splat(routing, case, channels):
    from stereo_oidn.scf_model import importance_splat
    torch.manual_seed(312)
    f=torch.randn(2,channels,32,48,device='cuda').half()
    g=torch.rand(2,32,48,2,device='cuda')*3-1.5
    v=torch.rand(2,1,32,48,device='cuda');l=(torch.randn_like(v)*5).half()
    if case=='collision':g.zero_()
    elif case=='zero':v.zero_()
    elif case=='extreme':l[:,:,::2]=12;l[:,:,1::2]=-12
    elif case=='invalid':
        f[0,0,0,0]=float('nan');f[1,2,1,1]=float('inf')
        g[0,3,3,0]=float('nan');g[1,4,4,1]=float('inf')
        v[0,0,5,5]=float('nan');l[1,0,6,6]=float('nan')
    a,s=importance_splat(f,g,v,l,(32,64));b,t=routing.splat(f,g,v,l,(32,64))
    a=a.half();s=s.half()
    assert torch.isfinite(b).all() and torch.isfinite(t).all()
    assert (a.float()-b.float()).square().mean().sqrt()<.0005
    assert (a-b).abs().max()<.01 and (s-t).abs().max()<.002

@pytest.mark.parametrize('layout',['nchw','nhwc'])
@pytest.mark.parametrize('mode',[0,1])
@pytest.mark.parametrize('channels',[64,96,112])
@torch.inference_mode()
def test_gather(routing, layout, mode, channels):
    torch.manual_seed(313)
    center=torch.randn(1,channels,32,64,device='cuda').half()
    cov=torch.rand(1,1,32,64,device='cuda').half()
    if layout=='nhwc':center=center.contiguous(memory_format=torch.channels_last)
    grid=torch.rand(1,2,32,48,2,device='cuda')*3-1.5
    valid=torch.rand(1,2,1,32,48,device='cuda')
    valid[:,:,:,::2]=0;cov[:,:,:,20:30]=0
    expected=[]
    for eye in range(2):
        mask=valid[:,eye]
        support=F.grid_sample(cov.float(),grid[:,eye],align_corners=False)*mask
        expected.append(F.grid_sample(center.float(),grid[:,eye],align_corners=False)*mask*(support>0))
    expected=torch.stack(expected,1).half();routing.gather_mode=mode
    actual=routing.gather(center,cov,grid,valid,torch.float16)
    assert (actual-expected).abs().max()<.002
    assert (actual.float()-expected.float()).square().mean().sqrt()<.0001

def test_refuses_training(routing):
    with pytest.raises(RuntimeError,match='Inference only'):
        routing.splat(None,None,None,None)

def test_explicit_library_required():
    from stereo_oidn.inference_routing import Routing
    with pytest.raises(ValueError,match='explicitly built'):
        Routing()
