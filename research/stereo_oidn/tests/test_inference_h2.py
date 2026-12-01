"""Small-shape CUDA correctness; full-image trained-weight parity is separate."""
import os
import pytest
import torch
from test_inference_native_cuda import PU


@pytest.mark.parametrize('wide,invalid', [(False, False), (True, False), (True, True)])
@torch.inference_mode()
def test_h2_adapter(wide, invalid):
    names = ('SCF_NATIVE_LIBRARY', 'SCF_FRONTEND_LIBRARY', 'SCF_ROUTING_LIBRARY')
    if not torch.cuda.is_available() or not all(os.getenv(n) for n in names):
        pytest.skip('requires CUDA and explicit inference libraries')
    from stereo_oidn.scf_h2_model import H2StereoCenterFusionOIDN
    from stereo_oidn.scf_geometry import SCFGeometry, SCFLevel
    from stereo_oidn.inference_h2 import H2Inference, NAMES
    torch.manual_seed(20261105)
    net = H2StereoCenterFusionOIDN().cuda().half().eval()
    libs = dict(zip(('native_library','frontend_library','routing_library'),(os.environ[n] for n in names)))
    ad = H2Inference(net, PU, **libs)
    x = torch.rand(1,2,9,64,64,device='cuda',dtype=torch.float16)
    padded = torch.zeros(2,16,64,64,device='cuda',dtype=torch.float16).contiguous(memory_format=torch.channels_last)
    padded[:,:9].copy_(x[0])
    y,xx = torch.meshgrid(torch.arange(32,device='cuda'),torch.arange(32,device='cuda'),indexing='ij')
    g = torch.stack(((xx.float()+.5)/32*2-1,(y.float()+.5)/32*2-1),-1)
    if wide:g[...,0] *= .5
    g = g.expand(1,2,-1,-1,-1).contiguous()
    valid = torch.ones(1,2,1,32,32,device='cuda')
    if invalid:
        valid[..., :8, :] = 0
        g[..., -8:, :, 0] = 2
    geo = SCFGeometry({2:SCFLevel(g,valid,valid*2,valid)},(64,64),schema='scf-wide-canvas-v2',center_size=(64,128 if wide else 64))
    with torch.autocast('cuda',dtype=torch.float16):
        expected = net(x,geo)
        events = [torch.cuda.Event(enable_timing=True) for _ in range(len(NAMES)+1)]
        actual = ad(padded[None],geo,events)
        # Central H2 skip and 64-channel return must match the trained path.
        c = torch.rand(1,32,32,64 if wide else 32,device='cuda',dtype=torch.float16)
        center_expected = net.mono.run_pool1_to_h2_compact(c)
        center_actual = ad.center_trunk(c)
    events[-1].synchronize()
    assert actual.shape == expected.shape and torch.isfinite(actual).all()
    assert center_actual.shape[1] == 64
    torch.testing.assert_close(center_actual,center_expected,atol=.002,rtol=.01)
    assert (actual.float()-expected.float()).square().mean().sqrt() < .0005
    assert (actual-expected).abs().max() < .005
    with pytest.raises(ValueError,match='zero-padded'):ad(x,geo)
