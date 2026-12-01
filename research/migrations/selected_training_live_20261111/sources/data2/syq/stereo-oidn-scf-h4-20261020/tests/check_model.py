import sys, json, time
from pathlib import Path
from unittest.mock import patch
P = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P / "code"))
import torch
from stereo_oidn.scf_geometry import build_scf_geometry, SCFGeometry, midpoint_camera
from stereo_oidn.scf_model import StereoCenterFusionOIDN as Baseline
from stereo_oidn.scf_h4_model import H4ReturnStereoCenterFusionOIDN, MODEL_ID
from stereo_oidn.oidn_weights import apply_official_mono_weights, validate_official_initialization_record
from stereo_oidn.train import build_model

torch.set_num_threads(2)
torch.manual_seed(55)
tests = []
p = torch.tensor([[1.,0,0,0],[0,1.,0,0],[0,0,-100/99.99,-1/99.99],
                  [0,0,-1.,0]]).expand(1,2,4,4).clone()
iv = torch.eye(4).expand(1,2,4,4).clone()
depth = torch.full((1,2,1,32,48),2.)
cp, cv = midpoint_camera(p, iv)
identity = build_scf_geometry(depth, torch.linalg.inv(p), iv, cp, cv)
p[0,0,0,2] = -.18
p[0,1,0,2] = .18
iv[0,0,0,3] = -.0315
iv[0,1,0,3] = .0315
cp, cv = midpoint_camera(p, iv)
geo = build_scf_geometry(depth, torch.linalg.inv(p), iv, cp, cv, canvas_padding=(16,16))
net = H4ReturnStereoCenterFusionOIDN()
registered, registered_cfg = build_model(MODEL_ID)
assert isinstance(registered, H4ReturnStereoCenterFusionOIDN)
assert registered_cfg["geometry_contract"] == "scf-wide-canvas-v2"
assert registered_cfg["branching_scale"] == 4
del registered
tests.append("isolated_registry_builds_H4_return_with_wide_geometry")
record = apply_official_mono_weights(net, Path("/data2/syq/weights/oidn-2.5.1/rt_hdr_calb_cnrm.tza"))
validate_official_initialization_record(record, model_id=MODEL_ID)
assert record["application"]["matched_tensor_count"] == 32
tests.append("official_32_tensors_applied_and_new_identity_validated_no_skip")
baseline = Baseline()
baseline.load_state_dict(net.state_dict(), strict=True)
assert net.state_dict().keys() == baseline.state_dict().keys()
assert all(a.shape == b.shape for a,b in zip(net.parameters(), baseline.parameters()))
tests.append("same_parameter_names_shapes_and_values_as_WideCanvas")
x = torch.rand(1,2,9,32,48)
with torch.no_grad():
    torch.testing.assert_close(net(x,identity), baseline(x,identity), atol=2e-5, rtol=2e-5)
tests.append("identity_warp_operator_reordering_equivalence")
with patch.object(net.mono, "run_pool2_to_h4_compact",
                  wraps=net.mono.run_pool2_to_h4_compact) as trunk:
    with patch.object(net.mono, "_upsample", wraps=net.mono._upsample) as up:
        out, dbg = net(x,geo,return_debug=True)
        assert trunk.call_count == 1
        assert trunk.call_args.args[0].shape == (1,48,16,20)
        # Last upsample is decoder H2->H; find native H4->H2, not center H4->H2.
        assert any(tuple(c.args[0].shape) == (2,96,8,12) for c in up.call_args_list)
assert out.shape == (1,2,3,32,48) and torch.isfinite(out).all()
assert dbg["returned_support"].shape == (1,2,1,8,12)
assert dbg["return_scale"] == 4 and dbg["private_deep_trunks"] == 0
tests.append("single_center_trunk_and_native_H4_gather_then_upsample")
with torch.no_grad():
    old, olddebug = baseline(x,geo,return_debug=True)
    torch.testing.assert_close(dbg["center_feature"],olddebug["center_feature"],atol=0,rtol=0)
    torch.testing.assert_close(net(x.flip(1),geo.swapped()).flip(1),out,atol=2e-5,rtol=2e-5)
    no_h2 = SCFGeometry({4:geo.levels[4]},geo.image_size,geo.schema,geo.center_size)
    torch.testing.assert_close(net(x,no_h2),out,atol=0,rtol=0)
tests.append("center_features_unchanged_eye_swap_symmetric_H2_geometry_not_consumed")
optimizer = torch.optim.Adam(net.parameters(),lr=1e-5)
before = {k:v.clone() for k,v in net.state_dict().items()}
for _ in range(3):
    optimizer.zero_grad()
    loss = net(x,geo).square().mean()
    loss.backward()
    assert torch.isfinite(loss)
    assert all(v.grad is not None and torch.isfinite(v.grad).all() for v in net.parameters())
    optimizer.step()
changed = [k for k,v in net.state_dict().items() if not torch.equal(v,before[k])]
assert all(any(k.startswith(prefix) for k in changed) for prefix in
           ("source_importance.","center_fusion.","mono.enc_conv3.","mono.dec_conv2a."))
tests.append("finite_backward_optimizer_updates_all_architecture_branches")
bad = build_scf_geometry(depth*float("nan"),torch.linalg.inv(p),iv,cp,cv,canvas_padding=(16,16))
with torch.no_grad():
    y,d = net(x,bad,return_debug=True)
    assert torch.isfinite(y).all() and not d["returned_support"].any()
    with torch.autocast("cpu",dtype=torch.bfloat16):
        assert torch.isfinite(net(x,geo)).all()
tests.append("invalid_depth_zero_support_and_BF16_finite")
result = dict(complete=True, tests=tests, skipped=0, official=record,
              changed=changed, parameters=sum(p.numel() for p in net.parameters()),
              python=sys.executable, unix=time.time())
(P/"audits/model-tests.json").write_text(json.dumps(result,indent=2)+"\n")
print(json.dumps(result,indent=2))
