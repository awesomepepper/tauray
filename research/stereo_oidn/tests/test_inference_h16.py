"""Small CUDA integration tests; full-image trained-weight gates are separate."""
import os
import pytest
import torch
from test_inference_native_cuda import PU


@pytest.fixture
def libraries():
    names = ('SCF_NATIVE_LIBRARY', 'SCF_FRONTEND_LIBRARY', 'SCF_ROUTING_LIBRARY')
    if not torch.cuda.is_available() or not all(os.getenv(n) for n in names):
        pytest.skip('requires CUDA and all three explicit native libraries')
    return dict(zip(('native_library', 'frontend_library', 'routing_library'),
                    (os.environ[n] for n in names)))


@pytest.mark.parametrize('local', [False, True])
@torch.inference_mode()
def test_h16_adapter_and_signed_local(libraries, local):
    from stereo_oidn.scf_h16_model import H16StereoCenterFusionOIDN
    from stereo_oidn.scf_h16_localskip_model import H16LocalSkipDirectOIDN
    from stereo_oidn.scf_geometry import SCFGeometry, SCFLevel
    from stereo_oidn.inference_h16 import H16Inference, NAMES
    torch.manual_seed(416)
    net = (H16LocalSkipDirectOIDN if local else H16StereoCenterFusionOIDN)().cuda().half().eval()
    if local:
        # A positive clamp or accidentally reused identity path must be caught.
        net.local_fusion[2].bias.fill_(-.25)
    ad = H16Inference(net, PU, **libraries)
    x = torch.rand(1, 2, 9, 64, 64, device='cuda', dtype=torch.float16)
    padded = torch.empty(2, 16, 64, 64, device='cuda', dtype=torch.float16,
                         memory_format=torch.channels_last).zero_()
    padded[:, :9].copy_(x[0])
    y, xx = torch.meshgrid(torch.arange(4, device='cuda'), torch.arange(4, device='cuda'), indexing='ij')
    g = torch.stack(((xx.float()+.5)/4- .5, (y.float()+.5)/2-1), -1).expand(1, 2, -1, -1, -1).contiguous()
    valid = torch.ones(1, 2, 1, 4, 4, device='cuda')
    geo = SCFGeometry({16:SCFLevel(g, valid, valid*2, valid)}, (64,64),
                      schema='scf-wide-canvas-v2', center_size=(64,128))
    with torch.autocast('cuda', dtype=torch.float16):
        expected = net(x, geo)
        actual = ad(padded[None], geo)
        events = [torch.cuda.Event(enable_timing=True) for _ in range(len(NAMES)+1)]
        ad(padded[None], geo, events)
        if local:
            r = torch.rand(2,96,4,4,device='cuda',dtype=torch.float16)
            skip = torch.rand(2,80,4,4,device='cuda',dtype=torch.float16)
            signed = ad.local(r, skip)
            assert (signed < 0).any()
            torch.testing.assert_close(signed, net._fuse_native_h16(r,skip), atol=.001, rtol=.002)
    events[-1].synchronize()
    assert actual.shape == expected.shape and torch.isfinite(actual).all()
    assert (actual.float()-expected.float()).square().mean().sqrt() < .0005
    assert (actual-expected).abs().max() < .005
    with pytest.raises(ValueError, match='zero-padded'):
        ad(x, geo)
    with pytest.raises(ValueError, match='stage events'):
        ad(padded[None], geo, events[:2])
