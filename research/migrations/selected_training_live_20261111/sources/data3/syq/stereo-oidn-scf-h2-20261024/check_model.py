"""CPU actual official init, geometry, independent gradients, and registry checks."""
from pathlib import Path
import sys,json,time
from unittest.mock import patch
P=Path(__file__).resolve().parent
repo='--repo' in sys.argv
pkg=Path('/data2/syq/code/tauray-stereo-oidn-rig-replay-data/research/stereo_oidn') if repo else P/'code'
sys.path.insert(0,str(pkg))
import torch
from stereo_oidn.scf_h2_model import H2StereoCenterFusionOIDN,MODEL_ID
from stereo_oidn.scf_geometry import SCFGeometry,SCFLevel,build_scf_geometry,midpoint_camera
from stereo_oidn.oidn_weights import apply_official_mono_weights,validate_official_initialization_record
from stereo_oidn import centered_trunk_split_scale,centered_trunk_geometry_scales
torch.set_num_threads(2);torch.manual_seed(55)
assert centered_trunk_split_scale(MODEL_ID)==2 and centered_trunk_geometry_scales(MODEL_ID)==(2,)
tests=[]
proj=torch.tensor([[1.,0,0,0],[0,1.,0,0],[0,0,-100/99.99,-1/99.99],[0,0,-1.,0]]).expand(1,2,4,4).clone()
iv=torch.eye(4).expand(1,2,4,4).clone();depth=torch.full((1,2,1,32,48),2.)
cp,cv=midpoint_camera(proj,iv)
identity=build_scf_geometry(depth,torch.linalg.inv(proj),iv,cp,cv)
net=H2StereoCenterFusionOIDN()
record=apply_official_mono_weights(net,Path('/data2/syq/weights/oidn-2.5.1/rt_hdr_calb_cnrm.tza'))
validate_official_initialization_record(record,model_id=MODEL_ID)
assert record['application']['matched_tensor_count']==32
assert all(p.requires_grad for p in net.parameters())
assert net.centering_scale==net.branching_scale==2 and net.local_skip_scales==(1,)
from stereo_oidn.train import build_model
registered,cfg=build_model(MODEL_ID)
assert isinstance(registered,H2StereoCenterFusionOIDN) and cfg['centering_scale']==2
tests.append('official_balanced_32_tensors_loaded_and_identity_validated_no_skip')
if repo:
    from stereo_oidn.train import build_model,training_geometry_fields
    from stereo_oidn.server_models import build_server_model
    registered,cfg=build_model(MODEL_ID)
    assert isinstance(registered,H2StereoCenterFusionOIDN) and cfg['centering_scale']==2
    pair=build_server_model('scf-h2',weights=Path('/data2/syq/weights/oidn-2.5.1/rt_hdr_calb_cnrm.tza'))
    assert isinstance(pair.network,H2StereoCenterFusionOIDN)
    try:training_geometry_fields(MODEL_ID)
    except Exception as e:assert 'depth/camera' in str(e)
    else:raise AssertionError('legacy loader accepted')
    tests.append('repository_cli_and_server_registry_reject_legacy_geometry')
x=torch.rand(1,1,9,32,48).expand(-1,2,-1,-1,-1).clone()
with torch.no_grad():
    y=net(x,identity);mono=net.mono(x.flatten(0,1)).reshape(1,2,3,32,48)
    torch.testing.assert_close(y,mono,atol=3e-5,rtol=3e-5)
tests.append('identical_eyes_identity_projection_matches_official_mono')
proj[0,0,0,2]=-.18;proj[0,1,0,2]=.18;iv[0,0,0,3]=-.0315;iv[0,1,0,3]=.0315
cp,cv=midpoint_camera(proj,iv)
kwargs={} if repo else {'canvas_padding':(16,16)}
geo=build_scf_geometry(depth,torch.linalg.inv(proj),iv,cp,cv,**kwargs)
x=torch.rand(1,2,9,32,48)
with patch.object(net.mono.enc_conv2,'forward',wraps=net.mono.enc_conv2.forward) as enc:
    with patch.object(net.mono,'run_pool1_to_h2_compact',wraps=net.mono.run_pool1_to_h2_compact) as trunk:
        y,d=net(x,geo,return_debug=True)
        assert enc.call_count==trunk.call_count==1
        assert enc.call_args.args[0].shape[0:2]==(1,32)
        assert trunk.call_args.args[0].shape[0:2]==(1,32)
assert y.shape==(1,2,3,32,48) and d['returned_support'].shape==(1,2,1,16,24)
assert d['source_scale']==d['return_scale']==2 and d['return_channels']==64
tests.append('true_H2_32ch_splat_single_center_trunk_64ch_return')
with patch.object(net.mono.dec_conv2b,'forward',wraps=net.mono.dec_conv2b.forward) as dec2:
    with patch.object(net.mono,'decode_h2_to_output_compact',wraps=net.mono.decode_h2_to_output_compact) as tail:
        with patch.object(net.mono,'_upsample',wraps=net.mono._upsample) as up:
            net(x,geo)
            assert dec2.call_count==1 and dec2.call_args.args[0].shape[0]==1
            assert tail.call_args.args[0].shape==(2,64,16,24)
            assert tail.call_args.args[1].shape==(2,9,32,48)
            assert up.call_args_list[-1].args[0].shape==(2,64,16,24)
assert d['h2_decoder_space']=='center' and d['gather_after']=='dec_conv2b_relu'
tests.append('central_H2_decoder_then_gather_before_native_H_upsample_and_raw_skip')
geo2=SCFGeometry({2:geo.levels[2]},geo.image_size,geo.schema,geo.center_size) if not repo else SCFGeometry({2:geo.levels[2]},geo.image_size,geo.schema)
with torch.no_grad():
    torch.testing.assert_close(net(x,geo2),y,atol=0,rtol=0)
    torch.testing.assert_close(net(x.flip(1),geo.swapped()).flip(1),y,atol=3e-5,rtol=3e-5)
tests.append('H4_geometry_unused_and_eye_swap_equivariant')
before={k:v.clone() for k,v in net.state_dict().items()};opt=torch.optim.Adam(net.parameters(),lr=1e-5)
for _ in range(3):
    opt.zero_grad();loss=net(x,geo).square().mean();loss.backward()
    assert torch.isfinite(loss) and all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
    opt.step()
changed=[k for k,v in net.state_dict().items() if not torch.equal(v,before[k])]
assert all(any(k.startswith(pre) for k in changed) for pre in ['source_importance.','center_fusion.','mono.enc_conv2.','mono.dec_conv2a.'])
tests.append('finite_backward_and_optimizer_updates_each_branch')
bad=build_scf_geometry(depth*float('nan'),torch.linalg.inv(proj),iv,cp,cv,**kwargs)
with torch.no_grad():
    y,d=net(x,bad,return_debug=True);assert torch.isfinite(y).all() and not d['returned_support'].any()
    with torch.autocast('cpu',dtype=torch.bfloat16):assert torch.isfinite(net(x,geo)).all()
tests.append('invalid_depth_empty_support_and_bfloat16_finite')
result=dict(complete=True,skipped=0,tests=tests,official=record,parameters=sum(p.numel() for p in net.parameters()),
    package=str(pkg),python=sys.executable,unix=time.time())
(P/'audits'/('repo-model-tests.json' if repo else 'model-tests.json')).write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
