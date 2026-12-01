from common import *
from unittest.mock import patch
from stereo_oidn.scf_h1_model import H1StereoCenterFusionOIDN
from stereo_oidn.scf_geometry import build_scf_geometry,midpoint_camera,SCFGeometry,SCFLevel
from stereo_oidn.train import build_model,training_geometry_fields
from stereo_oidn import centered_trunk_geometry_scales

def main():
    torch.set_num_threads(4);torch.manual_seed(42)
    p=torch.tensor([[1.,0,0,0],[0,1.,0,0],[0,0,-100/99.99,-1/99.99],[0,0,-1.,0]]).expand(1,2,4,4).clone()
    v=torch.eye(4).expand(1,2,4,4).clone();cp,cv=midpoint_camera(p,v)
    g=build_scf_geometry(torch.full((1,2,1,32,48),2.),torch.linalg.inv(p),v,cp,cv,scales=(1,),canvas_padding=(16,16))
    x=torch.rand(1,2,9,32,48)
    net,cfg=build_model(MODEL_ID);info=apply_official_mono_weights(net,parent.WEIGHT);validate_official_initialization_record(info,model_id=MODEL_ID)
    assert info['application']['matched_tensor_count']==32 and info['application']['stereo_tensor_count']==12
    assert cfg['fusion']=='96-64-64' and not cfg['residual'] and centered_trunk_geometry_scales(MODEL_ID)==(1,)
    try:training_geometry_fields(MODEL_ID)
    except Exception as e:assert 'depth/camera' in str(e)
    else:raise AssertionError('legacy geometry accepted')
    baseline=H1StereoCenterFusionOIDN();baseline.load_state_dict({k:v for k,v in net.state_dict().items() if not k.startswith('local_fusion.')},strict=True)
    path=PARENT.parent/'code/stereo_oidn/scf_h1_model.py'
    spec=importlib.util.spec_from_file_location('stereo_oidn._frozen_h1',path);old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
    frozen=old.H1StereoCenterFusionOIDN();frozen.load_state_dict(baseline.state_dict(),strict=True)
    with torch.no_grad():
        a=net(x,g);b=baseline(x,g);c=frozen(x,g)
        torch.testing.assert_close(a,b,atol=1e-6,rtol=1e-6);torch.testing.assert_close(b,c,atol=0,rtol=0)
    added=sum(p.numel() for p in net.parameters())-sum(p.numel() for p in baseline.parameters());assert added==92288
    with patch.object(net,'_trunk',wraps=net._trunk) as trunk,patch.object(net.local_fusion,'forward',wraps=net.local_fusion.forward) as fusion,patch.object(net.mono.dec_conv1a,'forward',wraps=net.mono.dec_conv1a.forward) as tail:
        y,d=net(x,g,return_debug=True)
        assert trunk.call_count==1 and trunk.call_args.args[0].shape==(1,32,64,80)
        assert fusion.call_count==2 and all(c.args[0].shape==(1,96,32,48) for c in fusion.call_args_list)
        assert tail.call_count==2 and tail.call_args.args[0].shape==(1,73,32,48)
        assert not d['local_fusion_residual'] and d['private_deep_trunks']==0
    torch.testing.assert_close(net(x.flip(1),g.swapped()).flip(1),y,atol=3e-5,rtol=3e-5)
    recompute=H1LocalSkipDirectOIDN(activation_checkpointing=False);recompute.load_state_dict(net.state_dict())
    ya=net(x,g);yb=recompute(x,g);torch.testing.assert_close(ya,yb)
    ya.square().mean().backward();yb.square().mean().backward()
    for p,q in zip(net.parameters(),recompute.parameters()):torch.testing.assert_close(p.grad,q.grad)
    opt=torch.optim.Adam(net.parameters(),lr=1e-4);before={k:v.clone() for k,v in net.state_dict().items()}
    for _ in range(4):
        opt.zero_grad();pred=net(x,g);(pred-x[:,:,:3]).square().mean().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters());opt.step()
    for prefix in ('mono.','center_fusion.','source_importance.','local_fusion.'):
        assert any(k.startswith(prefix) and not torch.equal(v,before[k]) for k,v in net.state_dict().items()),prefix
    assert net.local_fusion[0].weight[:,64:].abs().sum()>0
    r=torch.rand(1,64,8,12);local=torch.rand(1,32,8,12)
    assert not torch.equal(net._fuse_native_h1(r,local),net._fuse_native_h1(r,local*0))
    with torch.no_grad():
        net.local_fusion[2].weight.zero_();net.local_fusion[2].bias.fill_(-1)
        assert (net._fuse_native_h1(r,local)==-1).all()
    s=g.levels[1];empty=SCFGeometry({1:SCFLevel(s.grid,s.valid*0,s.center_depth*0,s.visibility)},g.image_size,schema=g.schema,center_size=g.center_size)
    with torch.no_grad():
        z,debug=recompute(x,empty,return_debug=True);assert torch.isfinite(z).all() and not debug['returned_support'].any()
    write(RUN/'audits/model-tests.json',dict(complete=True,official=info,added_parameters=added,initial_base_identity_max_abs=float((a-b).abs().max()),pre_hook_frozen_regression_exact=True,eye_swap=True,checkpoint_recomputation_forward_backward=True,local_dependency_learns=True,signed_output=True,empty_support_finite=True,all_parameter_groups_updated=True,shared_eye_fusion=True))
    print('H1 LS-D MODEL TESTS PASSED',flush=True)
if __name__=='__main__':main()
