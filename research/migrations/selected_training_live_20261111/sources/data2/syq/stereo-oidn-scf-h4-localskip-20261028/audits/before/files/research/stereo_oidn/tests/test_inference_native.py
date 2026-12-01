"""CPU safety checks; real CUDA quality/timing lives in the experiment report."""
from types import SimpleNamespace
import pytest
import torch
from stereo_oidn.inference_tail import FusedDecoderTail
from stereo_oidn.inference_blocks import FusedBlocks
from stereo_oidn.inference_aligned_tail import AlignedDecoderTail, configure_h4_inference

@pytest.mark.parametrize('factory',[FusedDecoderTail,FusedBlocks,AlignedDecoderTail])
def test_inference_only_requires_cuda_half_eval(factory):
    conv=torch.nn.Conv2d(9,32,3)
    m=SimpleNamespace(training=False,enc_conv0=conv,dec_conv1a=conv)
    with pytest.raises(ValueError,match='FP16 CUDA'):factory(m)
    m.training=True
    with pytest.raises(ValueError):factory(m)

def test_configuration_rejects_non_h4_adapter_without_mutation():
    a=SimpleNamespace(net=torch.nn.Identity(),fn_h1='original')
    with pytest.raises(ValueError,match='H4-return'):configure_h4_inference(a)
    assert a.fn_h1=='original'
