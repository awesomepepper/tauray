from common import *
from stereo_oidn.scf_geometry import build_scf_geometry, midpoint_camera
def example(h=64,w=96):
    torch.set_num_threads(2);torch.manual_seed(42)
    p=torch.tensor([[1.,0,0,0],[0,1.,0,0],[0,0,-100/99.99,-1/99.99],[0,0,-1.,0]]).expand(1,2,4,4).clone()
    v=torch.eye(4).expand(1,2,4,4).clone();cp,cv=midpoint_camera(p,v)
    g=build_scf_geometry(torch.full((1,2,1,h,w),2.),torch.linalg.inv(p),v,cp,cv,scales=(4,),canvas_padding=(16,16))
    return torch.rand(1,2,9,h,w),g




def main():
    x,g=example()
    net=Pair().network
    info=apply_official_mono_weights(net,parent.WEIGHT)
    validate_official_initialization_record(info,model_id=MODEL_ID)
    assert info['application']['matched_tensor_count']==32 and info['application']['stereo_tensor_count']==8
    assert not hasattr(net,'local_fusion')
    path=ROOT/'repo/research/deployments/rtx4090/data2/syq/stereo-oidn-scf-h4-off-20261022/code/stereo_oidn/scf_h4_model.py'
    spec=importlib.util.spec_from_file_location('stereo_oidn._original_h4',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    original=module.H4ReturnStereoCenterFusionOIDN();original.load_state_dict(net.state_dict(),strict=True)
    with torch.no_grad():
        y,dbg=net(x,g,return_debug=True);torch.testing.assert_close(y,original(x,g),atol=0,rtol=0)
        torch.testing.assert_close(net(x.flip(1),g.swapped()).flip(1),y,atol=3e-5,rtol=3e-5)
    assert dbg['private_deep_trunks']==0 and dbg['source_scale']==dbg['return_scale']==4
    a=net(x,g);b=original(x,g);a.square().mean().backward();b.square().mean().backward()
    for p,q in zip(net.parameters(),original.parameters()):torch.testing.assert_close(p.grad,q.grad)
    opt=torch.optim.Adam(net.parameters(),lr=1e-4);before={k:v.clone() for k,v in net.state_dict().items()}
    for _ in range(4):
        opt.zero_grad();(net(x,g)-x[:,:,:3]).square().mean().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters());opt.step()
    for prefix in ('mono.','center_fusion.','source_importance.'):
        assert any(k.startswith(prefix) and not torch.equal(v,before[k]) for k,v in net.state_dict().items())
    passed=['official_initialization','exact_frozen_base_regression','eye_swap','baseline_backward_equivalence','all_parameter_groups_learn']
    fresh=Pair();validate_official_initialization_record(fresh.initialization,model_id=MODEL_ID)
    write(RUN/'audits/model-tests.json',dict(complete=True,tests=passed,model_id=MODEL_ID,
          initial_sha256=state_hash(fresh),official=fresh.initialization,parameters=sum(p.numel() for p in fresh.parameters())))
    print('MODEL TESTS PASSED',RUN.name,flush=True)


if __name__=='__main__':main()
