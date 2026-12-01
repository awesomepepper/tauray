"""Real Linux weights, native coordinates, baseline regression and learning."""
import importlib.util
from pathlib import Path
from unittest.mock import patch
import torch
from stereo_oidn.scf_h16_localskip_model import H16LocalSkipDirectOIDN, MODEL_ID
from stereo_oidn.scf_h16_model import H16StereoCenterFusionOIDN
from stereo_oidn.scf_geometry import build_scf_geometry, midpoint_camera, SCFGeometry, SCFLevel
from stereo_oidn.oidn_weights import apply_official_mono_weights, validate_official_initialization_record
from stereo_oidn.train import build_model, training_geometry_fields
from stereo_oidn import centered_trunk_geometry_scales

WEIGHTS='/ssd7/syq/stereo-oidn-migration/repo/research/deployments/rtx4090/data2/syq/weights/oidn-2.5.1/rt_hdr_calb_cnrm.tza'

def example(h=64,w=96):
    torch.set_num_threads(2);torch.manual_seed(42)
    p=torch.tensor([[1.,0,0,0],[0,1.,0,0],[0,0,-100/99.99,-1/99.99],[0,0,-1.,0]]).expand(1,2,4,4).clone()
    v=torch.eye(4).expand(1,2,4,4).clone();cp,cv=midpoint_camera(p,v)
    g=build_scf_geometry(torch.full((1,2,1,h,w),2.),torch.linalg.inv(p),v,cp,cv,scales=(16,),canvas_padding=(16,16))
    return torch.rand(1,2,9,h,w),g

def test_official_identity_registry_and_frozen_baseline():
    x,g=example();net,cfg=build_model(MODEL_ID)
    record=apply_official_mono_weights(net,WEIGHTS)
    validate_official_initialization_record(record,model_id=MODEL_ID)
    assert record['application']['matched_tensor_count']==32
    assert cfg['fusion']=='176-96-96' and not cfg['residual']
    assert centered_trunk_geometry_scales(MODEL_ID)==(16,)
    assert all(p.requires_grad for p in net.parameters())
    baseline=H16StereoCenterFusionOIDN()
    baseline.load_state_dict({k:v for k,v in net.state_dict().items() if not k.startswith('local_fusion.')},strict=True)
    path=Path('/ssd7/syq/stereo-oidn-migration/repo/research/deployments/rtx4090/data2/syq/stereo-oidn-scf-h16-20261102/code/stereo_oidn/scf_h16_model.py')
    spec=importlib.util.spec_from_file_location('stereo_oidn._frozen_h16_baseline',path)
    old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
    frozen=old.H16StereoCenterFusionOIDN();frozen.load_state_dict(baseline.state_dict(),strict=True)
    with torch.no_grad():
        torch.testing.assert_close(net(x,g),baseline(x,g),atol=1e-6,rtol=1e-6)
        torch.testing.assert_close(baseline(x,g),frozen(x,g),atol=0,rtol=0)
    assert sum(p.numel() for p in net.parameters())-sum(p.numel() for p in baseline.parameters())==235200
    try:training_geometry_fields(MODEL_ID)
    except Exception as e:assert 'depth/camera' in str(e)
    else:raise AssertionError('legacy geometry accepted')

def test_native_cut_single_center_and_symmetry():
    x,g=example();net=H16LocalSkipDirectOIDN().eval()
    with patch.object(net,'_trunk',wraps=net._trunk) as trunk, \
         patch.object(net.local_fusion,'forward',wraps=net.local_fusion.forward) as fusion, \
         patch.object(net.mono.dec_conv4a,'forward',wraps=net.mono.dec_conv4a.forward) as tail:
        y,d=net(x,g,return_debug=True)
        assert trunk.call_count==1 and trunk.call_args.args[0].shape==(1,80,6,8)
        assert fusion.call_count==2 and all(c.args[0].shape==(1,176,4,6) for c in fusion.call_args_list)
        assert tail.call_count==2 and tail.call_args.args[0].shape==(1,160,8,12)
        assert d['private_deep_trunks']==0 and not d['local_fusion_residual']
    torch.testing.assert_close(net(x.flip(1),g.swapped()).flip(1),y,atol=3e-5,rtol=3e-5)

def test_gradients_update_local_dependency_and_signed_output():
    x,g=example();net=H16LocalSkipDirectOIDN();opt=torch.optim.Adam(net.parameters(),lr=1e-4)
    before={k:v.clone() for k,v in net.state_dict().items()}
    for _ in range(4):
        opt.zero_grad();pred=net(x,g);assert torch.isfinite(pred).all()
        (pred-x[:,:,:3]).square().mean().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
        opt.step()
    for prefix in ('mono.','center_fusion.','source_importance.','local_fusion.'):
        assert any(k.startswith(prefix) and not torch.equal(v,before[k]) for k,v in net.state_dict().items()),prefix
    assert net.local_fusion[0].weight[:,96:].abs().sum()>0
    r=torch.rand(1,96,4,6);local=torch.rand(1,80,4,6)
    assert not torch.equal(net._fuse_native_h16(r,local),net._fuse_native_h16(r,local*0))
    with torch.no_grad():
        net.local_fusion[2].weight.zero_();net.local_fusion[2].bias.fill_(-1)
        assert (net._fuse_native_h16(r,local)==-1).all()

def test_checkpoint_recomputation_and_empty_coverage():
    x,g=example();a=H16LocalSkipDirectOIDN();b=H16LocalSkipDirectOIDN(activation_checkpointing=False)
    b.load_state_dict(a.state_dict());ya=a(x,g);yb=b(x,g)
    torch.testing.assert_close(ya,yb);ya.square().mean().backward();yb.square().mean().backward()
    for p,q in zip(a.parameters(),b.parameters()):torch.testing.assert_close(p.grad,q.grad)
    s=g.levels[16]
    empty=SCFGeometry({16:SCFLevel(s.grid,s.valid*0,s.center_depth*0,s.visibility)},g.image_size,schema=g.schema,center_size=g.center_size)
    with torch.no_grad():y,d=a(x,empty,return_debug=True)
    assert torch.isfinite(y).all() and not d['returned_support'].any()

def test_odd_native_and_center_grids():
    x,g=example(80,112);net=H16LocalSkipDirectOIDN().eval()
    with torch.no_grad():y,d=net(x,g,return_debug=True)
    assert y.shape==(1,2,3,80,112) and torch.isfinite(y).all()
    assert d['center_feature'].shape==(1,80,7,9)
    assert d['returned_support'].shape==(1,2,1,5,7)
