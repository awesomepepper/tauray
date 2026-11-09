import os
import pytest
import torch
from test_inference_native_cuda import PU
from test_inference_h16 import libraries


@pytest.mark.parametrize('scale',[8,16])
@pytest.mark.parametrize('empty',[False,True])
@torch.inference_mode()
def test_full_network(libraries,scale,empty):
    from stereo_oidn.scf_guided_subpixel import H8LocalGuidedSubpixelOIDN,H16LocalGuidedSubpixelOIDN
    from stereo_oidn.inference_guided_subpixel import H8LocalGuidedInference,H16LocalGuidedInference
    from stereo_oidn.scf_geometry import SCFGeometry,SCFLevel
    torch.manual_seed(991)
    net=(H8LocalGuidedSubpixelOIDN if scale==8 else H16LocalGuidedSubpixelOIDN)().cuda().half().eval()
    net.local_fusion[2].bias.fill_(-.25)
    ad=(H8LocalGuidedInference if scale==8 else H16LocalGuidedInference)(net,PU,**libraries)
    x=torch.rand(1,2,9,64,96,device='cuda',dtype=torch.float16)
    padded=torch.zeros(2,16,64,96,device='cuda',dtype=torch.float16).contiguous(memory_format=torch.channels_last)
    padded[:,:9].copy_(x[0])
    y,xx=torch.meshgrid(torch.arange(64//scale,device='cuda'),torch.arange(96//scale,device='cuda'),indexing='ij')
    grid=torch.stack(((xx.float()+.5)/(128//scale)*2-1,(y.float()+.5)/(64//scale)*2-1),-1).expand(1,2,-1,-1,-1).contiguous()
    valid=torch.ones(1,2,1,64//scale,96//scale,device='cuda')
    if empty:valid.zero_()
    geo=SCFGeometry({scale:SCFLevel(grid,valid,valid*2,valid)},(64,96),schema='scf-wide-canvas-v2',center_size=(64,128))
    with torch.autocast('cuda',dtype=torch.float16):ref=net(x,geo);actual=ad(padded[None],geo)
    torch.cuda.synchronize()
    assert actual.shape==ref.shape and torch.isfinite(actual).all()
    assert float((actual.float()-ref.float()).square().mean().sqrt())<.0005
    assert float((actual-ref).abs().max())<.005


@pytest.mark.parametrize('layout',['nchw','nhwc','strided'])
@pytest.mark.parametrize('backend,padding',[('native',104),('cudnn',100)])
@torch.inference_mode()
def test_head_layouts(libraries,layout,backend,padding):
    from stereo_oidn.scf_guided_subpixel import GuidedSubpixelUNet
    from stereo_oidn.inference_guided_subpixel import GuidedTail
    from stereo_oidn.inference_native_cuda import Native
    torch.manual_seed(882);mono=GuidedSubpixelUNet().cuda().half().eval()
    ad=GuidedTail(mono,Native(PU,libraries['native_library']),backend=backend,padding=padding)
    x=torch.rand(2,64,16,24,device='cuda',dtype=torch.float16);raw=torch.rand(2,9,32,48,device='cuda',dtype=torch.float16)
    if layout=='nhwc':x,raw=[v.contiguous(memory_format=torch.channels_last) for v in (x,raw)]
    if layout=='strided':x,raw=x[...,::2],raw[...,::2]
    packed=ad.pack(x,raw)
    expected=torch.cat((x,torch.nn.functional.pixel_unshuffle(raw,2)),1)
    assert torch.equal(packed[:,:100],expected) and not packed[:,100:].any()
    with torch.autocast('cuda',dtype=torch.float16):ref=mono.guided_head(x,raw);actual=ad(x,raw)
    torch.testing.assert_close(actual,ref,atol=.002,rtol=.01)
