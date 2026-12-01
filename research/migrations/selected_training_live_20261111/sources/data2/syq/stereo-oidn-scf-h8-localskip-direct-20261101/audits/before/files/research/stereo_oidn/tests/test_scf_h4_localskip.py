from pathlib import Path
from unittest.mock import patch
import importlib.util
import unittest
import torch
from stereo_oidn.scf_h4_localskip_model import H4LocalSkipDirectOIDN,H4LocalSkipResidualOIDN,DIRECT_ID,RESIDUAL_ID
from stereo_oidn.scf_h4_model import H4ReturnStereoCenterFusionOIDN
from stereo_oidn.scf_geometry import SCFGeometry,SCFLevel
from stereo_oidn.oidn_weights import apply_official_mono_weights,validate_official_initialization_record
from stereo_oidn.train import build_model,training_geometry_fields
from stereo_oidn import centered_trunk_geometry_scales

WEIGHTS='/data2/syq/weights/oidn-2.5.1/rt_hdr_calb_cnrm.tza'
CASES=[(H4LocalSkipDirectOIDN,DIRECT_ID),(H4LocalSkipResidualOIDN,RESIDUAL_ID)]
def example(wide=False):
    torch.set_num_threads(2);torch.manual_seed(42)
    h,w=64,96;ch,cw=(96,128) if wide else (h,w)
    y,x=torch.meshgrid(torch.arange(h//4),torch.arange(w//4),indexing='ij')
    g=torch.stack(((x+.5)*8/cw-1+(cw-w)/cw,(y+.5)*8/ch-1+(ch-h)/ch),-1).float()
    g=g[None,None].expand(1,2,-1,-1,-1).clone();g[:,1,...,0]+=.01
    one=torch.ones(1,2,1,h//4,w//4)
    kw=dict(center_size=(ch,cw),schema='scf-wide-canvas-v2') if wide else {}
    return torch.rand(1,2,9,h,w),SCFGeometry({4:SCFLevel(g,one,one*2,one)},(h,w),**kw)

def check_registry_actual_official_and_initial_h4_equivalence(cls,model_id):
    x,g=example(True);net,cfg=build_model(model_id)
    r=apply_official_mono_weights(net,WEIGHTS);validate_official_initialization_record(r,model_id=model_id)
    assert r['application']['matched_tensor_count']==32
    assert centered_trunk_geometry_scales(model_id)==(4,) and cfg['branching_scale']==4
    base=H4ReturnStereoCenterFusionOIDN();base.load_state_dict({k:v for k,v in net.state_dict().items() if not k.startswith('local_fusion.')})
    with torch.no_grad():torch.testing.assert_close(net(x,g),base(x,g),atol=1e-6,rtol=1e-6)
    try:training_geometry_fields(model_id)
    except Exception as e:assert 'depth/camera' in str(e)
    else:raise AssertionError('Legacy geometry accepted')
    assert sum(p.numel() for p in net.parameters())==1190628

def check_cuts_symmetry_and_missing_coverage(cls,model_id):
    x,g=example(True);net=cls()
    with patch.object(net.mono,'run_pool2_to_h4_compact',wraps=net.mono.run_pool2_to_h4_compact) as trunk:
        with patch.object(net.local_fusion,'forward',wraps=net.local_fusion.forward) as fusion:
            with patch.object(net.mono.dec_conv2a,'forward',wraps=net.mono.dec_conv2a.forward) as decoder:
                y,d=net(x,g,return_debug=True)
                assert trunk.call_count==1 and trunk.call_args.args[0].shape[0]==1
                assert fusion.call_args.args[0].shape==(2,144,16,24)
                assert decoder.call_args.args[0].shape==(2,128,32,48)
    torch.testing.assert_close(net(x.flip(1),g.swapped()).flip(1),y,atol=3e-5,rtol=3e-5)
    s=g.levels[4];bad=SCFGeometry({4:SCFLevel(s.grid,s.valid*0,s.center_depth,s.visibility)},g.image_size,center_size=g.center_size,schema=g.schema)
    z,debug=net(x,bad,return_debug=True)
    assert torch.isfinite(z).all() and not debug['returned_support'].any()
    assert d['native_h4_skip'] and d['private_deep_trunks']==0

def check_optimizer_and_native_skip_learn(cls,model_id):
    x,g=example();net=cls();apply_official_mono_weights(net,WEIGHTS)
    opt=torch.optim.Adam(net.parameters(),lr=1e-4);before={k:v.clone() for k,v in net.state_dict().items()}
    target=torch.rand(1,2,3,64,96)
    for _ in range(4):
        opt.zero_grad();y=net(x,g);(y-target).square().mean().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
        opt.step()
    for prefix in ('mono.','source_importance.','center_fusion.','local_fusion.0.','local_fusion.2.'):
        assert any(k.startswith(prefix) and not torch.equal(v,before[k]) for k,v in net.state_dict().items()),prefix
    assert net.local_fusion[0].weight[:,96:].abs().sum()>0
    a=torch.rand(1,2,96,16,24);b=torch.rand(1,2,48,16,24)
    assert not torch.equal(net._fuse_native_h4(a,b),net._fuse_native_h4(a,b*0))

def test_residual_signed_correction_and_baseline_unchanged():
    net=H4LocalSkipResidualOIDN()
    with torch.no_grad():net.local_fusion[2].bias.fill_(-1)
    a=torch.zeros(1,2,96,8,8);b=torch.ones(1,2,48,8,8)
    assert (net._fuse_native_h4(a,b)==-1).all()
    path=Path('/data2/syq/stereo-oidn-scf-h4-20261020/code/stereo_oidn/scf_h4_model.py')
    spec=importlib.util.spec_from_file_location('stereo_oidn.frozen_h4_baseline',path)
    old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
    x,g=example(True);base=H4ReturnStereoCenterFusionOIDN();frozen=old.H4ReturnStereoCenterFusionOIDN();frozen.load_state_dict(base.state_dict())
    with torch.no_grad():torch.testing.assert_close(base(x,g),frozen(x,g),atol=0,rtol=0)

class TestLocalSkip(unittest.TestCase):
    def test_official_and_initialization(self):
        for cls,mid in CASES:
            with self.subTest(model=mid):check_registry_actual_official_and_initial_h4_equivalence(cls,mid)
    def test_cuts_symmetry_and_missing(self):
        for cls,mid in CASES:
            with self.subTest(model=mid):check_cuts_symmetry_and_missing_coverage(cls,mid)
    def test_optimizer(self):
        for cls,mid in CASES:
            with self.subTest(model=mid):check_optimizer_and_native_skip_learn(cls,mid)
    def test_legacy_and_signed(self):test_residual_signed_correction_and_baseline_unchanged()
