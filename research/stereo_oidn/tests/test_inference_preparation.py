"""Explicit GPU acceptance for current-metadata cache and fused raw frontend."""
import os,copy
import numpy as np
import pytest
import torch
from test_inference_camera import fixture
from test_inference_native_cuda import PU_NORM_SCALE

pytestmark=pytest.mark.skipif(os.getenv('SCF_GEOMETRY_TEST_GPU')!='1',reason='explicit GPU validation required')

@torch.inference_mode()
def test_exact_camera_cache_dynamic_and_invalid_inputs():
    from stereo_oidn.inference_schedule import CameraUpdater
    from stereo_oidn.inference_camera_cache import ExactCameraCache
    p,c=fixture();q=copy.copy(p)
    for s in (p,q):s.raw_xy=torch.empty(0,device='cuda');s.camera_updates=0
    baseline=CameraUpdater(torch.device('cuda',0),compiled=True,fast_pack=True)
    opt=ExactCameraCache(torch.device('cuda',0));rng=np.random.default_rng(713)
    for i in range(64):
        z=copy.deepcopy(c)
        for eye in z:
            a=float(rng.normal(0,.15));co,si=np.cos(a),np.sin(a)
            pose=np.asarray(z[eye]['inverse_view']).reshape(4,4).T.copy()
            pose[:3,:3]=[[co,0,si],[0,1,0],[-si,0,co]];pose[:3,3]+=rng.normal(0,.1,3)
            z[eye]['inverse_view']=pose.T.reshape(-1).tolist();z[eye]['view']=np.linalg.inv(pose).T.reshape(-1).tolist()
        p.padding=q.padding=16+(i%2)*8
        baseline(p,z);opt(q,z)
        for name in opt.fields:assert torch.equal(getattr(p,name),getattr(q,name)),(i,name)
        # The same mutable JSON object and independently copied JSON both hit.
        opt(q,z);opt(q,copy.deepcopy(z))
        for name in opt.fields:assert torch.equal(getattr(p,name),getattr(q,name))
    assert opt.hits==128 and opt.misses==64
    z['left']['view'][0]=float('nan')
    with pytest.raises(ValueError,match='nonfinite'):opt(q,z)
    z=copy.deepcopy(c);z['right']['projection'][0]*=2
    with pytest.raises(ValueError,match='inverse'):opt(q,z)
    # Never accept a valid old key after a rejected update without revalidation.
    opt(q,c);assert opt.misses==65

@pytest.mark.parametrize('fixed_views',[False,True])
@pytest.mark.parametrize('fast_pack',[False,True])
@torch.inference_mode()
def test_cpu_camera_implements_numpy_reference(fixed_views,fast_pack):
    from stereo_oidn.inference_schedule import CameraUpdater
    from stereo_oidn.inference_camera_cache import CPUCameraUpdater
    from stereo_oidn.inference_geometry import _camera_values
    p,c=fixture();q=copy.copy(p)
    for s in (p,q):s.raw_xy=torch.empty(0,device='cuda');s.camera_updates=0
    old=CameraUpdater(torch.device('cuda',0),compiled=True,fast_pack=True);new=CPUCameraUpdater(torch.device('cuda',0),fixed_views=fixed_views,fast_pack=fast_pack)
    rng=np.random.default_rng(98);differences=[]
    for i in range(64):
        z=copy.deepcopy(c)
        for eye in z:
            a,b=rng.normal(0,.2,2);ca,sa=np.cos(a),np.sin(a);cb,sb=np.cos(b),np.sin(b)
            pose=np.asarray(z[eye]['inverse_view']).reshape(4,4).T.copy()
            pose[:3,:3]=np.array([[ca,0,sa],[0,1,0],[-sa,0,ca]])@np.array([[1,0,0],[0,cb,-sb],[0,sb,cb]])
            pose[:3,3]+=rng.normal(0,.3,3)
            z[eye]['inverse_view']=pose.T.reshape(-1).tolist();z[eye]['view']=np.linalg.inv(pose).T.reshape(-1).tolist()
        old(p,z);new(q,z)
        for field in ('ip','iv','cp','ip64','iv64','pv64'):assert torch.equal(getattr(p,field),getattr(q,field))
        expected,_=_camera_values(q,z)
        assert np.array_equal(q.cv.cpu().numpy().reshape(-1),expected[80:])
        differences.append(float((p.cv-q.cv).abs().max()))
        assert q.camera_info.item()==0
    # CPU implementation correctness is NOT GPU numerical-equivalence approval.
    # The original 1e-6 comparison failed and remains in the experiment audit;
    # adoption additionally requires real-frame geometry/mask/quality gates.
    print('CPU midpoint diagnostic:',dict(max_gpu_difference=max(differences),strict_1e6_passed=max(differences)<1e-6))
    z['left']['projection'][0]*=2
    with pytest.raises(ValueError,match='inverse'):new(q,z)

@pytest.mark.parametrize('layout',['nchw','nhwc','strided'])
@pytest.mark.parametrize('case',['zero','wide','invalid'])
@torch.inference_mode()
def test_raw_frontend_exact(layout,case):
    from stereo_oidn.inference_frontend import Front,RawFront
    lib=os.environ['SCF_FRONTEND_LIBRARY'];old=Front(PU_NORM_SCALE,True,lib);new=RawFront(PU_NORM_SCALE,True,lib)
    x=torch.logspace(-12,7,2*3*64*96,device='cuda').reshape(2,3,64,96)
    if case=='zero':x.zero_()
    if case=='invalid':
        x[0,0,0,:8]=torch.tensor([float('nan'),float('inf'),-float('inf'),-1.,-0.,0.,-1e-30,1e-30],device='cuda')
    a=torch.randn_like(x);n=torch.randn_like(x)
    if layout=='nhwc':x,a,n=[v.contiguous(memory_format=torch.channels_last) for v in (x,a,n)]
    if layout=='strided':x,a,n=[v[...,::2] for v in (x,a,n)]
    clean=torch.nan_to_num(x,nan=0.,posinf=0.,neginf=0.).clamp_min(0)
    e=old.exposure(clean);f=new.exposure(x);assert torch.equal(e.view(torch.int32),f.view(torch.int32))
    y=old.pack(clean,a,n,e);z=new.pack(x,a,n,f)
    assert torch.equal(y.view(torch.int16),z.view(torch.int16))
