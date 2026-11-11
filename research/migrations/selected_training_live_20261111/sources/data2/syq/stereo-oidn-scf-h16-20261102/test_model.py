from unittest.mock import patch
import torch
from stereo_oidn.scf_h16_model import H16StereoCenterFusionOIDN,MODEL_ID
from stereo_oidn.scf_geometry import build_scf_geometry,midpoint_camera,SCFGeometry,SCFLevel
from stereo_oidn.oidn_weights import apply_official_mono_weights,validate_official_initialization_record
from stereo_oidn.train import build_model,training_geometry_fields
from stereo_oidn import centered_trunk_geometry_scales

WEIGHTS='/data2/syq/weights/oidn-2.5.1/rt_hdr_calb_cnrm.tza'

def example(wide=False,h=64,w=96):
    torch.set_num_threads(2);torch.manual_seed(42)
    p=torch.tensor([[1.,0,0,0],[0,1.,0,0],[0,0,-100/99.99,-1/99.99],[0,0,-1.,0]]).expand(1,2,4,4).clone()
    v=torch.eye(4).expand(1,2,4,4).clone();cp,cv=midpoint_camera(p,v)
    kw={'canvas_padding':(16,16)} if wide else {}
    g=build_scf_geometry(torch.full((1,2,1,h,w),2.),torch.linalg.inv(p),v,cp,cv,scales=(16,),**kw)
    return torch.rand(1,2,9,h,w),g

def test_official_init_identity_and_registry():
    x,g=example();x[:,1]=x[:,0];net,cfg=build_model(MODEL_ID)
    r=apply_official_mono_weights(net,WEIGHTS);validate_official_initialization_record(r,model_id=MODEL_ID)
    assert r['application']['matched_tensor_count']==32
    assert centered_trunk_geometry_scales(MODEL_ID)==(16,)
    assert cfg['centering_scale']==cfg['branching_scale']==16
    with torch.no_grad():
        y,d=net(x,g,return_debug=True)
        torch.testing.assert_close(y,net.mono(x.flatten(0,1)).reshape_as(y),atol=4e-5,rtol=4e-5)
    assert d['source_channels']==80 and d['return_channels']==96
    assert d['returned_support'].shape==(1,2,1,4,6)
    try:training_geometry_fields(MODEL_ID)
    except Exception as e:assert 'depth/camera' in str(e)
    else:raise AssertionError('legacy geometry accepted')

def test_center_once_correct_cut_skip_and_eye_symmetry():
    x,g=example();net=H16StereoCenterFusionOIDN().eval()
    with patch.object(net,'_trunk',wraps=net._trunk) as trunk:
        with patch.object(net.mono.dec_conv4a,'forward',wraps=net.mono.dec_conv4a.forward) as tail:
            y=net(x,g)
            assert trunk.call_count==1 and trunk.call_args.args[0].shape==(1,80,4,6)
            assert tail.call_count==2 and tail.call_args.args[0].shape==(1,160,8,12)
    torch.testing.assert_close(net(x.flip(1),g.swapped()).flip(1),y,atol=3e-5,rtol=3e-5)

def test_gradients_optimizer_and_wide_canvas():
    x,g=example(wide=True);net=H16StereoCenterFusionOIDN();opt=torch.optim.Adam(net.parameters(),lr=1e-4)
    before={k:v.clone() for k,v in net.state_dict().items()}
    for _ in range(3):
        opt.zero_grad();y,d=net(x,g,return_debug=True)
        assert d['center_feature'].shape==(1,80,6,8)
        y.square().mean().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
        opt.step()
    for prefix in ('mono.','center_fusion.','source_importance.'):
        assert any(k.startswith(prefix) and not torch.equal(v,before[k]) for k,v in net.state_dict().items()),prefix

def test_recomputation_and_invalid_support():
    x,g=example();a=H16StereoCenterFusionOIDN();b=H16StereoCenterFusionOIDN(activation_checkpointing=False);b.load_state_dict(a.state_dict())
    ya=a(x,g);yb=b(x,g);torch.testing.assert_close(ya,yb)
    ya.square().mean().backward();yb.square().mean().backward()
    for p,q in zip(a.parameters(),b.parameters()):torch.testing.assert_close(p.grad,q.grad)
    s=g.levels[16];bad=SCFGeometry({16:SCFLevel(s.grid,s.valid*0,s.center_depth*0,s.visibility)},g.image_size,schema=g.schema)
    with torch.no_grad():y,d=a(x,bad,return_debug=True)
    assert torch.isfinite(y).all() and not d['returned_support'].any()

def test_real_h16_ray_centers():
    x,g=example();h,w=g.levels[16].grid.shape[2:4]
    y,z=torch.meshgrid(torch.arange(h),torch.arange(w),indexing='ij')
    expected=torch.stack(((z+.5)*2/w-1,(y+.5)*2/h-1),-1).float()
    torch.testing.assert_close(g.levels[16].grid[0,0],expected,atol=2e-6,rtol=2e-6)

def test_odd_h16_and_wide_canvas():
    x,g=example(wide=True,h=80,w=112);net=H16StereoCenterFusionOIDN().eval()
    with torch.no_grad():y,d=net(x,g,return_debug=True)
    assert y.shape==(1,2,3,80,112) and torch.isfinite(y).all()
    assert d['center_feature'].shape==(1,80,7,9)
    assert d['returned_support'].shape==(1,2,1,5,7)
