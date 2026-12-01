"""Run with SCF_NATIVE_LIBRARY=/absolute/path/native.so on an SM86 GPU.

These isolated tests do not replace full-image, per-eye HDR quality gates.
"""
import os
import pytest
import torch
import torch.nn.functional as F

PU_A=1.41283765e3;PU_B=1.64593172;PU_C=.431384981;PU_D=-.00294139609
PU_E=.192653254;PU_F=.00626026094;PU_G=.998620152
PU_Y0=1.57945760e-6;PU_Y1=.0322087631;PU_X0=.00223151711;PU_X1=.370974749
PU_NORM_SCALE=.3
class PU:
    @staticmethod
    def forward(x):
        return torch.where(x<=PU_Y0,PU_A*x,torch.where(x<=PU_Y1,PU_B*x.pow(PU_C)+PU_D,PU_E*torch.log(x+PU_F)+PU_G))*PU_NORM_SCALE
    @staticmethod
    def inverse(y):
        x=y.float().clamp_min(0)/PU_NORM_SCALE
        return torch.where(x<=PU_X0,x/PU_A,torch.where(x<=PU_X1,torch.pow((x-PU_D)/PU_B,1/PU_C),torch.exp((x-PU_G)/PU_E)-PU_F))

@pytest.fixture
def native():
    if not torch.cuda.is_available() or not os.getenv('SCF_NATIVE_LIBRARY'):pytest.skip('requires CUDA and explicit SCF_NATIVE_LIBRARY')
    from stereo_oidn.inference_native_cuda import Native
    return Native(PU,os.environ['SCF_NATIVE_LIBRARY'])

@pytest.mark.parametrize('layout',['nchw','nhwc','strided'])
@torch.inference_mode()
def test_pu_pack_rounding(native,layout):
    color=torch.logspace(-10,5,2*3*34*46,device='cuda').reshape(2,3,34,46)
    albedo=torch.randn_like(color);normal=torch.randn_like(color)
    albedo[0,0,0,:3]=torch.tensor([float('nan'),float('inf'),-float('inf')],device='cuda')
    if layout=='nhwc':color,albedo,normal=[v.contiguous(memory_format=torch.channels_last) for v in (color,albedo,normal)]
    if layout=='strided':color,albedo,normal=[v[...,::2] for v in (color,albedo,normal)]
    exp=torch.tensor(.713,device='cuda')
    a=torch.nan_to_num(albedo,nan=0.,posinf=0.,neginf=0.).clamp(0,1)
    n=torch.nan_to_num(normal,nan=0.,posinf=0.,neginf=0.).clamp(-1,1)*.5+.5
    reference=torch.cat((PU.forward(color*exp),a,n),1)[None].half()
    assert torch.equal(native.pack(color,albedo,normal,exp),reference)

@pytest.mark.parametrize('exposure',[.001,.713,100.])
@torch.inference_mode()
def test_inverse_all_finite_nonnegative_half_values(native,exposure):
    y=torch.arange(65536,device='cuda',dtype=torch.int32).to(torch.int16).view(torch.float16)
    y=y[torch.isfinite(y)&(y>=0)&(y<=2)].contiguous();exp=torch.tensor(exposure,device='cuda')
    assert torch.equal(native.inverse(y,exp),PU.inverse(y)/exp)

@pytest.mark.parametrize('tile',[0,1,2])
@torch.inference_mode()
def test_fp32_accum_half_epilogue(native,tile):
    torch.manual_seed(123)
    x=(torch.randn(2,16,34,46,device='cuda')*.1).half().contiguous(memory_format=torch.channels_last)
    w=(torch.randn(32,16,3,3,device='cuda')*.1).half().contiguous(memory_format=torch.channels_last)
    b=torch.randn(32,device='cuda').half()
    expected=(F.conv2d(x,w,padding=1)+b[None,:,None,None]).relu()
    actual=native.conv(x,w,b,tile=tile)
    assert bool(torch.isfinite(actual).all())
    assert float((actual.float()-expected.float()).square().mean().sqrt())<1e-4
    assert float((actual-expected).abs().max())<=.002

@torch.inference_mode()
def test_nonfinite_output_is_not_hidden(native):
    y=torch.tensor([float('nan'),float('inf'),-float('inf'),-1.,0.,1.],device='cuda',dtype=torch.float16)
    exp=torch.tensor(.713,device='cuda')
    expected=PU.inverse(y)/exp;actual=native.inverse(y,exp)
    assert torch.equal(torch.isnan(actual),torch.isnan(expected))
    assert torch.equal(actual[~torch.isnan(actual)],expected[~torch.isnan(expected)])
