"""CUDA-only isolated layout/rounding checks; end-to-end HDR gates are separate."""
import pytest
import torch
import torch.nn.functional as F

pytestmark=pytest.mark.skipif(not torch.cuda.is_available(),reason='requires CUDA')

@pytest.mark.parametrize('shape',[(2,64,17,23),(2,96,32,48)])
@pytest.mark.parametrize('channels_last',[False,True])
def test_join_preserves_values(shape,channels_last):
    from stereo_oidn.inference_io_decoder import join_hwc
    a=torch.randn(shape,device='cuda',dtype=torch.float16)
    b=torch.randn(shape[0],9,shape[2]*2,shape[3]*2,device='cuda',dtype=torch.float16)
    if channels_last:a=a.contiguous(memory_format=torch.channels_last)
    expected=F.pad(torch.cat((F.interpolate(a,scale_factor=2,mode='nearest'),b),1),(0,0,0,0,0,7))
    actual=join_hwc(a,b,7)
    assert torch.equal(actual,expected)
    assert actual.is_contiguous(memory_format=torch.channels_last)

@pytest.mark.parametrize('relu',[False,True])
@pytest.mark.parametrize('nchw',[False,True])
def test_bias_preserves_fp16_rounding(relu,nchw):
    from stereo_oidn.inference_io_decoder import bias_round
    x=torch.randn(2,32,17,23,device='cuda',dtype=torch.float16).contiguous(memory_format=torch.channels_last)
    b=torch.randn(32,device='cuda',dtype=torch.float16)
    expected=x.float()+b.float()[None,:,None,None]
    if relu:expected=expected.relu()
    actual=bias_round(x,b,relu,nchw)
    assert torch.equal(actual,expected.half())
    assert actual.is_contiguous(memory_format=torch.contiguous_format if nchw else torch.channels_last)
