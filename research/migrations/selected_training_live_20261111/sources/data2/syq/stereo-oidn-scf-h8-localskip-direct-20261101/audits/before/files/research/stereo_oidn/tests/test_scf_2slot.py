"""CPU tests include real official archive; no platform/path skips."""
import torch
from unittest.mock import patch
from stereo_oidn.scf_2slot_model import two_slot_splat,TwoSlotStereoCenterFusionOIDN,build_official_two_slot
from stereo_oidn.models import OIDNBalancedUNet
from stereo_oidn.oidn_weights import apply_official_mono_weights
from stereo_oidn.scf_geometry import SCFGeometry,SCFLevel

WEIGHTS='/data2/syq/weights/oidn-2.5.1/rt_hdr_calb_cnrm.tza'

def example():
    torch.set_num_threads(2);torch.manual_seed(41)
    h,w=8,12
    y,x=torch.meshgrid(torch.arange(h),torch.arange(w),indexing='ij')
    grid=torch.stack(((x+.5)/w*2-1,(y+.5)/h*2-1),-1).float()[None,None].expand(1,2,h,w,2).clone()
    # Collapse adjacent source columns to force multi-source collisions.
    grid[:,:,:,:,0]=(((x//2)*2+.5)/w*2-1)[None,None]
    z=(1+x.float()/2)[None,None,None].expand(1,2,1,h,w).clone()
    valid=torch.ones_like(z)
    g=SCFGeometry({4:SCFLevel(grid,valid,z,valid)},(32,48))
    return torch.rand(1,2,9,32,48),g

def test_weighted_slots_and_identical_constant_allocation():
    f=torch.tensor([[[[2.,10.]]]],requires_grad=True)
    grid=torch.tensor([[[[0.,0.],[0.,0.]]]])
    v=torch.ones(1,1,1,2);s=torch.zeros_like(v)
    a=torch.tensor([[[[.9,.1]],[[.1,.9]]]],requires_grad=True)
    r,support,cov=two_slot_splat(f,grid,v,s,a,(1,1))
    torch.testing.assert_close(r.flatten(),torch.tensor([2.8,9.2]))
    assert cov.item()==1 and torch.isfinite(support).all()
    r[:,0].sum().backward();assert a.grad.abs().sum()>0 and f.grad.abs().sum()>0
    fixed=torch.tensor([[[[.8,.8]],[[.2,.2]]]])
    r,_,_=two_slot_splat(f,grid,v,s,fixed,(1,1))
    torch.testing.assert_close(r.flatten(),torch.tensor([6.,6.]))
    # Empty slot and invalid NaN feature cannot contaminate a valid source.
    r,sp,_=two_slot_splat(torch.tensor([[[[2.,float('nan')]]]]),grid,torch.tensor([[[[1.,0.]]]]),s,
        torch.tensor([[[[1.,1.]],[[0.,0.]]]]),(1,1))
    torch.testing.assert_close(r.flatten(),torch.tensor([2.,0.]));assert sp[0,1].item()==0

def test_official_widening_preserves_duplicate_slot_function():
    torch.set_num_threads(2);torch.manual_seed(42)
    net,info=build_official_two_slot(WEIGHTS);mono=OIDNBalancedUNet();apply_official_mono_weights(mono,WEIGHTS)
    assert info['official']['application']['matched_tensor_count']==32
    assert info['adaptation']['bitwise_unchanged_tensors']==30
    x=torch.rand(1,48,8,12)
    with torch.no_grad():
        a=mono.run_pool2_to_h4_compact(x)
        b=net.mono.run_pool2_to_h4_compact(torch.cat((x,x),1))
    torch.testing.assert_close(a,b,atol=2e-5,rtol=2e-5)

def test_single_trunk_eye_symmetry_gradients_updates():
    x,g=example();net,info=build_official_two_slot(WEIGHTS);net.eval()
    with patch.object(net.mono,'run_pool2_to_h4_compact',wraps=net.mono.run_pool2_to_h4_compact) as trunk:
        y,d=net(x,g,return_debug=True)
        assert trunk.call_count==1 and trunk.call_args.args[0].shape==(1,96,8,12)
    assert d['slot_feature_mean_abs_difference']>0
    torch.testing.assert_close(net(x.flip(1),g.swapped()).flip(1),y,atol=3e-5,rtol=3e-5)
    net.train();opt=torch.optim.Adam(net.parameters(),lr=1e-4)
    before={k:v.clone() for k,v in net.state_dict().items()}
    for _ in range(3):
        opt.zero_grad();net(x,g).square().mean().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
        opt.step()
    for prefix in ('mono.','center_fusion.','source_importance.','slot_assignment.'):
        assert any(k.startswith(prefix) and not torch.equal(v,before[k]) for k,v in net.state_dict().items()),prefix

def test_checkpointing_and_invalid_support():
    x,g=example();a=TwoSlotStereoCenterFusionOIDN();b=TwoSlotStereoCenterFusionOIDN(activation_checkpointing=False)
    b.load_state_dict(a.state_dict());ya=a(x,g);yb=b(x,g)
    torch.testing.assert_close(ya,yb);ya.square().mean().backward();yb.square().mean().backward()
    for p,q in zip(a.parameters(),b.parameters()):torch.testing.assert_close(p.grad,q.grad)
    s=g.levels[4];bad=SCFGeometry({4:SCFLevel(s.grid,s.valid*0,s.center_depth,s.visibility)},g.image_size)
    with torch.no_grad():
        y,d=a(x,bad,return_debug=True)
    assert torch.isfinite(y).all() and not d['returned_support'].any()

def test_server_registration():
    from stereo_oidn.server_models import build_server_model
    x,g=example();m=build_server_model('scf-2slot',weights=WEIGHTS)
    assert m.model_id=='centered-trunk-h4-h4-scf-2slot-wide-splat'
    assert m(x,g).shape==(1,2,3,32,48)
