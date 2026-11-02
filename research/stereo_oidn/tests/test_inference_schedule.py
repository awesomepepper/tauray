import os
import pytest
import torch
from stereo_oidn.inference_schedule import FrameWriteback,camera_values_for_gpu
from stereo_oidn.inference_routing import H8RoutingForward
from test_inference_camera import fixture

@pytest.mark.parametrize('kind',['nan','inverse','scale','reflection','ambiguous','size'])
def test_fast_pack_rejects_current_bad_metadata(kind):
    p,c=fixture();f,d=camera_values_for_gpu(p,c)
    assert f.shape==d.shape==(96,)
    if kind=='nan':c['left']['view'][0]=float('nan')
    elif kind=='inverse':c['left']['projection'][0]*=2
    elif kind=='scale':c['left']['inverse_view'][0]*=2
    elif kind=='reflection':c['left']['inverse_view'][0]*=-1
    elif kind=='ambiguous':c['left']['inverse_view'][0]*=-1;c['left']['inverse_view'][5]*=-1
    elif kind=='size':p.w=0
    with pytest.raises(ValueError):camera_values_for_gpu(p,c)

@pytest.mark.skipif(os.environ.get('SCF_GEOMETRY_TEST_GPU')!='1',reason='explicit GPU test required')
@pytest.mark.parametrize('layout',['nchw','nhwc'])
@torch.inference_mode()
def test_checked_copy_and_rejection(layout):
    lib=os.environ['SCF_WRITEBACK_LIBRARY'];op=FrameWriteback(lib)
    src=torch.randn(2,3,48,64,device='cuda')
    src[0,0,0,0]=-0.0
    if layout=='nhwc':src=src.contiguous(memory_format=torch.channels_last)
    dst=torch.empty_like(src,memory_format=torch.channels_last)
    info=torch.zeros(1,dtype=torch.int32,device='cuda')
    op.submit(src,dst,info)
    with pytest.raises(RuntimeError,match='Previous frame'):op.submit(src,dst,info)
    torch.cuda.synchronize();op.finish()
    assert torch.equal(src.view(torch.int32),dst.view(torch.int32))
    for value in (float('nan'),float('inf'),float('-inf')):
        src[1,2,5,6]=value;op.submit(src,dst,info);torch.cuda.synchronize()
        with pytest.raises(RuntimeError,match='status=1'):op.finish()
    src.zero_();info.fill_(1);op.submit(src,dst,info);torch.cuda.synchronize()
    with pytest.raises(RuntimeError,match='status=2'):op.finish()
    src.fill_(float('nan'));op.submit(src,dst,info);torch.cuda.synchronize()
    with pytest.raises(RuntimeError,match='status=3'):op.finish()
    with pytest.raises(RuntimeError,match='No pending'):op.finish()

@pytest.mark.skipif(os.environ.get('SCF_GEOMETRY_TEST_GPU')!='1',reason='explicit GPU test required')
@torch.inference_mode()
def test_canvas_constant_reuse_and_shape_invalidation():
    from types import SimpleNamespace
    a=H8RoutingForward(SimpleNamespace(kind='h8'),None);src=torch.empty(0,device='cuda')
    x=a.canvas_ratio(src,(1760,1680),(1760,2704));ptr=x.data_ptr()
    assert torch.equal(x,src.new_tensor((2704/1680,1.)))
    assert a.canvas_ratio(src,(1760,1680),(1760,2704)).data_ptr()==ptr
    y=a.canvas_ratio(src,(64,80),(96,128))
    assert torch.equal(y,src.new_tensor((128/80,96/64)))
