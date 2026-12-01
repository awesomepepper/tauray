from common import *
import runpy


def main():
    tests=runpy.run_path(str(RUN/'reference_model_tests.py'));passed=[]
    if CONFIG['local_fusion']:
        for name,fn in tests.items():
            if name.startswith('test_'):
                fn();passed.append(name);print('PASS',name,flush=True)
    else:
        x,g=tests['example']()
        net=Pair().network
        info=apply_official_mono_weights(net,parent.WEIGHT)
        validate_official_initialization_record(info,model_id=MODEL_ID)
        assert info['application']['matched_tensor_count']==32 and info['application']['stereo_tensor_count']==8
        assert not hasattr(net,'local_fusion')
        path=ROOT/'repo/research/deployments/rtx4090/data2/syq/stereo-oidn-scf-h16-20261102/code/stereo_oidn/scf_h16_model.py'
        spec=importlib.util.spec_from_file_location('stereo_oidn._original_h16',path)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        original=module.H16StereoCenterFusionOIDN();original.load_state_dict(net.state_dict(),strict=True)
        with torch.no_grad():
            y,dbg=net(x,g,return_debug=True);torch.testing.assert_close(y,original(x,g),atol=0,rtol=0)
            torch.testing.assert_close(net(x.flip(1),g.swapped()).flip(1),y,atol=3e-5,rtol=3e-5)
        assert dbg['private_deep_trunks']==0 and dbg['source_scale']==dbg['return_scale']==16
        original.activation_checkpointing=False
        a=net(x,g);b=original(x,g);a.square().mean().backward();b.square().mean().backward()
        for p,q in zip(net.parameters(),original.parameters()):torch.testing.assert_close(p.grad,q.grad)
        opt=torch.optim.Adam(net.parameters(),lr=1e-4);before={k:v.clone() for k,v in net.state_dict().items()}
        for _ in range(4):
            opt.zero_grad();(net(x,g)-x[:,:,:3]).square().mean().backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters());opt.step()
        for prefix in ('mono.','center_fusion.','source_importance.'):
            assert any(k.startswith(prefix) and not torch.equal(v,before[k]) for k,v in net.state_dict().items())
        passed=['official_initialization','exact_frozen_base_regression','eye_swap','checkpoint_backward_equivalence','all_parameter_groups_learn']
    fresh=Pair();validate_official_initialization_record(fresh.initialization,model_id=MODEL_ID)
    write(RUN/'audits/model-tests.json',dict(complete=True,tests=passed,model_id=MODEL_ID,
          initial_sha256=state_hash(fresh),official=fresh.initialization,parameters=sum(p.numel() for p in fresh.parameters())))
    print('MODEL TESTS PASSED',RUN.name,flush=True)


if __name__=='__main__':main()
