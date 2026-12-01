"""Small CPU tests: no server experiment imports, data or CUDA required."""
import os
import math
from pathlib import Path
import pytest
import torch
from stereo_oidn.server_models import MODEL_IDS, build_server_model
from stereo_oidn.pa_variants import soft_depth_splat
from stereo_oidn.scf_geometry import SCFGeometry, SCFLevel

torch.set_num_threads(2)

def fixture(kind, size=32):
    h=w=size
    y,x=torch.meshgrid(torch.arange(h),torch.arange(w),indexing='ij')
    grid=torch.stack(((x+.5)*2/w-1,(y+.5)*2/h-1),-1).float()[None,None].repeat(1,2,1,1,1)
    ones=torch.ones(1,2,1,h,w)
    if kind in ('scf', 'scf-h4', 'scf-h2'):
        levels={}
        for s in (2,4):
            ys,xs=torch.meshgrid(torch.arange(h//s),torch.arange(w//s),indexing='ij')
            g=torch.stack(((xs+.5)*2/(w//s)-1,(ys+.5)*2/(h//s)-1),-1).float()[None,None].repeat(1,2,1,1,1)
            o=torch.ones(1,2,1,h//s,w//s)
            levels[s]=SCFLevel(g,o,o,o)
        geom=SCFGeometry(levels,(h,w))
    elif kind=='wc':geom={'grid':grid,'mask':ones}
    elif kind in ('mono-ft','dc6'):geom=None
    else:
        geom={k:ones.clone() for k in ('eye_to_center_splat_mask','center_to_eye_mask','depth','stereo_safe_mask','risk_mask')}
        geom.update(eye_to_center_splat=grid,center_to_eye_grid=grid.clone())
        geom['risk_mask'].zero_()
    return torch.rand(1,2,9,h,w),geom

@pytest.mark.parametrize('kind', MODEL_IDS)
def test_forward_backward_update_and_strict_roundtrip(kind):
    m=build_server_model(kind,random_init=True)
    x,g=fixture(kind)
    before={k:v.clone() for k,v in m.state_dict().items()}
    opt=torch.optim.Adam(m.parameters(),lr=5e-5)
    out=m(x,g)
    assert out.shape==(1,2,3,32,32) and torch.isfinite(out).all()
    (out-torch.rand_like(out)).square().mean().backward()
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
    opt.step()
    assert any(not torch.equal(v,before[k]) for k,v in m.state_dict().items())
    clone=build_server_model(kind,random_init=True)
    clone.load_state_dict(m.state_dict(),strict=True)
    torch.testing.assert_close(clone(x,g),m(x,g),rtol=0,atol=0)

def test_soft_splat_depth_window_and_gradient():
    v=torch.tensor([[[[1.,3.,99.]]]],requires_grad=True)
    grid=torch.tensor([[[[-2/3,0],[-2/3,0],[-2/3,0]]]])
    z=torch.tensor([[[[1.,1.01,2.]]]])
    logits=torch.zeros_like(z,requires_grad=True)
    out,support=soft_depth_splat(v,grid,z,torch.ones_like(z),logits)
    assert abs(float(out[0,0,0,0].detach())-(1+3*math.exp(-1))/(1+math.exp(-1)))<1e-5
    out.sum().backward()
    assert v.grad[0,0,0,2]==0 and logits.grad[0,0,0,1].abs()>0

@pytest.mark.parametrize('kind',['pa-v','pa-vw'])
def test_closed_route_is_native_eye_fallback(kind):
    m=build_server_model(kind,random_init=True)
    x,g=fixture(kind);g['stereo_safe_mask'].zero_()
    with torch.no_grad():
        y=m(x,g);expected=m.network.mono(x.flatten(0,1)).reshape_as(y)
        torch.testing.assert_close(y,expected,atol=2e-6,rtol=2e-5)
        x[:,1]=torch.rand_like(x[:,1])
        torch.testing.assert_close(m(x,g)[:,0],y[:,0],atol=0,rtol=0)

@pytest.mark.parametrize('kind',['wc','dc6'])
def test_expanded_layers_preserve_initial_function(kind):
    m=build_server_model(kind,random_init=True);mono=build_server_model('mono-ft',random_init=True)
    x,g=fixture(kind)
    with torch.no_grad():
        if kind=='wc':expected=mono(x)
        else:
            mean=x.mean(1);expected=mono.network(mean)[:,None].expand(-1,2,-1,-1,-1)
        torch.testing.assert_close(m(x,g),expected,atol=2e-6,rtol=2e-5)

@pytest.mark.parametrize('kind',MODEL_IDS)
def test_real_official_initialization(kind):
    path=os.environ.get('SERVER_OIDN_TEST_WEIGHTS')
    if not path:pytest.skip('Set SERVER_OIDN_TEST_WEIGHTS to test the actual official TZA')
    assert Path(path).is_file(), 'Requested official weight test must not silently skip'
    m=build_server_model(kind,weights=path)
    assert m.initialization['application']['matched_tensor_count']==32
    assert m.initialization['application']['stereo_state_preserved_bitwise']
    assert all(p.requires_grad for p in m.parameters())
    mono=build_server_model('mono-ft',weights=path).network.state_dict()
    if kind not in ('wc','dc6'):
        backbone=m.network if kind=='mono-ft' else m.network.mono
        for k,v in backbone.state_dict().items(): assert torch.equal(v,mono[k])
    else:
        x,g=fixture(kind)
        ref=build_server_model('mono-ft',weights=path)
        with torch.no_grad():
            expected=ref(x) if kind=='wc' else ref.network(x.mean(1))[:,None].expand(-1,2,-1,-1,-1)
            torch.testing.assert_close(m(x,g),expected,atol=2e-5,rtol=2e-5)
