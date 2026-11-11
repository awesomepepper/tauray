"""H4-return ablation: unchanged modules, independent model/checkpoint identity."""
from pathlib import Path
import os
import pytest
import torch
from test_scf_oidn import inputs
from stereo_oidn.scf_h4_model import MODEL_ID, H4ReturnStereoCenterFusionOIDN
from stereo_oidn.scf_geometry import SCFGeometry
from stereo_oidn.train import (
    build_model, forward_model, decode_model_output, training_geometry_fields, validate_checkpoint_model_config,
)
from stereo_oidn.io import PipelineError, sha256_json
from stereo_oidn.oidn_weights import (
    apply_official_mono_weights, validate_official_initialization_record,
)


def test_registered_h4_model_uses_only_h4_geometry_and_preserves_parameters():
    m, cfg = build_model(MODEL_ID)
    assert isinstance(m, H4ReturnStereoCenterFusionOIDN)
    baseline, oldcfg = build_model("centered-trunk-h4-h2-scf-splat")
    baseline.load_state_dict(m.state_dict(), strict=True)
    x, g = inputs()
    only_h4 = SCFGeometry({4:g.levels[4]}, g.image_size)
    y, debug = m(x, only_h4, return_debug=True)
    assert y.shape == (1,2,3,32,48) and torch.isfinite(y).all()
    assert debug["returned_support"].shape == (1,2,1,8,12)
    torch.testing.assert_close(forward_model(m, MODEL_ID, x, only_h4), decode_model_output(y))
    with pytest.raises(PipelineError, match="depth/camera-aware"):
        training_geometry_fields(MODEL_ID)
    with pytest.raises(PipelineError):
        validate_checkpoint_model_config(
            MODEL_ID, {"model_config":oldcfg,"model_config_sha256":sha256_json(oldcfg)},
            cfg, operation="test",
        )


def test_h4_identity_same_weights_matches_h2_baseline():
    m, _ = build_model(MODEL_ID)
    baseline, _ = build_model("centered-trunk-h4-h2-scf-splat")
    baseline.load_state_dict(m.state_dict(), strict=True)
    x, g = inputs(baseline=0)
    with torch.no_grad():
        torch.testing.assert_close(m(x,g), baseline(x,g), atol=2e-5, rtol=2e-5)
        _, d = m(x,g,return_debug=True)
        _, old = baseline(x,g,return_debug=True)
        torch.testing.assert_close(d["center_feature"],old["center_feature"],atol=0,rtol=0)


def test_h4_actual_official_initialization_and_update():
    path = Path(os.environ.get("TAURAY_STEREO_OIDN_WEIGHTS",
                               "/data2/syq/weights/oidn-2.5.1/rt_hdr_calb_cnrm.tza"))
    assert path.is_file(), "Official initialization must not be skipped"
    m, _ = build_model(MODEL_ID)
    r = apply_official_mono_weights(m,path)
    validate_official_initialization_record(r,model_id=MODEL_ID)
    assert r["application"]["matched_tensor_count"] == 32
    x,g = inputs(baseline=.3,angle=.07)
    opt = torch.optim.Adam(m.parameters(),lr=1e-5)
    before = {k:v.clone() for k,v in m.state_dict().items()}
    for _ in range(3):
        opt.zero_grad()
        m(x,g).square().mean().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
        opt.step()
    for prefix in ("source_importance.","center_fusion.","mono.enc_conv3.","mono.dec_conv2a."):
        assert any(k.startswith(prefix) and not torch.equal(v,before[k])
                   for k,v in m.state_dict().items())
