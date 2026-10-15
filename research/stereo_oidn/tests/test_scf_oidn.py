"""SCF contracts: no legacy masks, one trunk, official weights, finite updates."""
import os
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from stereo_oidn.geometry import GeometryBundle
from stereo_oidn.io import PipelineError, sha256_json
from stereo_oidn.scf_geometry import (build_scf_geometry, midpoint_camera, SCFGeometry,
                                     SCFLevel, geometry_from_ndc_capture)
from stereo_oidn.scf_model import MODEL_ID, importance_splat
from stereo_oidn.train import build_model, forward_model, validate_checkpoint_model_config
from stereo_oidn.oidn_weights import (apply_official_mono_weights,
    validate_official_initialization_record)

torch.set_num_threads(2)


def cameras(baseline=.063, angle=0.):
    near, far = .01, 100.
    p = torch.tensor([[1., 0, 0, 0], [0, 1., 0, 0],
                      [0, 0, -far/(far-near), -far*near/(far-near)], [0, 0, -1., 0]])
    p = p.expand(1, 2, 4, 4).clone()
    pose = torch.eye(4).expand(1, 2, 4, 4).clone()
    pose[0, 0, 0, 3], pose[0, 1, 0, 3] = -baseline/2, baseline/2
    if angle:
        a = torch.tensor(angle)
        pose[0, 1, :3, :3] = torch.tensor([[a.cos(), 0, a.sin()], [0, 1, 0], [-a.sin(), 0, a.cos()]])
        p[0, 1, 0, 2] = .05
    return p, pose


def inputs(baseline=.063, angle=0., visibility=0.):
    p, pose = cameras(baseline, angle)
    cp, cv = midpoint_camera(p, pose)
    depth = torch.full((1, 2, 1, 32, 48), 2.)
    depth[:, :, :, :, 24:] = 4.
    g = build_scf_geometry(depth, torch.linalg.inv(p), pose, cp, cv,
                           visibility=torch.full_like(depth, visibility))
    return torch.rand(1, 2, 9, 32, 48), g


def test_identity_geometry_and_mono_equivalence():
    x, g = inputs(baseline=0)
    x[:, 1] = x[:, 0]
    m, _ = build_model(MODEL_ID)
    for scale, level in g.levels.items():
        h, w = level.grid.shape[2:4]
        y, z = torch.meshgrid(torch.arange(h), torch.arange(w), indexing='ij')
        expected = torch.stack(((z+.5)*2/w-1, (y+.5)*2/h-1), -1)
        torch.testing.assert_close(level.grid[0, 0], expected, atol=2e-6, rtol=1e-5)
        assert level.valid.min() == 1
    with torch.no_grad():
        out = m(x, g)
        mono = m.mono(x[:, 0])
    torch.testing.assert_close(out[:, 0], mono, atol=2e-6, rtol=1e-4)


def test_monocular_visibility_does_not_veto_projection():
    _, g0 = inputs(visibility=0)
    _, g1 = inputs(visibility=1)
    for scale in (2, 4):
        assert g0.levels[scale].valid.mean() > .8
        assert torch.equal(g0.levels[scale].valid, g1.levels[scale].valid)
        assert torch.equal(g0.levels[scale].grid, g1.levels[scale].grid)


def test_bad_depth_is_excluded_without_nan():
    p, pose = cameras()
    cp, cv = midpoint_camera(p, pose)
    d = torch.full((1, 2, 1, 32, 32), float('nan'))
    g = build_scf_geometry(d, torch.linalg.inv(p), pose, cp, cv)
    for v in g.levels.values():
        assert not v.valid.any()
        assert torch.isfinite(v.grid).all() and torch.isfinite(v.center_depth).all()
    model, _ = build_model(MODEL_ID)
    out = model(torch.rand(1, 2, 9, 32, 32), g)
    assert torch.isfinite(out).all()


def test_collision_importance_and_gradient():
    # Both source pixels land at output pixel zero. exp(0):exp(log3)=1:3.
    f = torch.tensor([[[[2., 6.]]]], requires_grad=True)
    g = torch.tensor([[[[-.5, 0.], [-.5, 0.]]]])
    w = torch.tensor([[[[0., 1.0986122886681098]]]], requires_grad=True)
    out, support = importance_splat(f, g, torch.ones_like(w), w)
    torch.testing.assert_close(out[0, 0, 0, 0], torch.tensor(5.))
    assert support[0, 0, 0, 0] == 1 and out[0, 0, 0, 1] == 0
    out.sum().backward()
    assert torch.isfinite(w.grad).all() and (w.grad.abs() > 0).all()
    assert (f.grad > 0).all()


def test_invalid_source_nan_does_not_contaminate():
    f = torch.tensor([[[[2., float('nan')]]]], requires_grad=True)
    g = torch.tensor([[[[-.5, 0.], [float('nan'), 0.]]]])
    out, _ = importance_splat(f, g, torch.tensor([[[[1., 0.]]]]), torch.zeros_like(f))
    assert torch.isfinite(out).all()
    out.sum().backward()
    assert torch.isfinite(f.grad).all()


def test_eye_swap_and_single_center_trunk_nonparallel():
    torch.manual_seed(56)
    x, g = inputs(angle=.07)
    m, _ = build_model(MODEL_ID)
    with patch.object(m.mono, 'run_pool2_to_h4_compact', wraps=m.mono.run_pool2_to_h4_compact) as trunk:
        out, debug = m(x, g, return_debug=True)
        assert trunk.call_count == 1
        assert trunk.call_args.args[0].shape[0] == x.shape[0]
    swapped = m(x.flip(1), g.swapped()).flip(1)
    torch.testing.assert_close(out, swapped, atol=2e-6, rtol=1e-5)
    assert debug['private_deep_trunks'] == 0


def test_official_init_and_optimizer_update():
    # Explicit requests must fail if broken; portable CPU runs without the
    # external archive report this acceptance check as unverified, not passed.
    configured = os.environ.get('TAURAY_STEREO_OIDN_WEIGHTS')
    if not configured:
        pytest.skip('Set TAURAY_STEREO_OIDN_WEIGHTS for real official-weight acceptance')
    archive = Path(configured)
    assert archive.is_file(), 'Explicit official archive path must exist'
    torch.manual_seed(55)
    m, _ = build_model(MODEL_ID)
    r = apply_official_mono_weights(m, archive)
    validate_official_initialization_record(r, model_id=MODEL_ID)
    assert r['application']['matched_tensor_count'] == 32
    reference, _ = build_model('mono')
    apply_official_mono_weights(reference, archive)
    for name, value in reference.state_dict().items():
        assert torch.equal(value, m.mono.state_dict()[name])
    x, g = inputs(baseline=.3, angle=.07)
    optimizer = torch.optim.Adam(m.parameters(), lr=1e-4)
    before = {k: v.clone() for k, v in m.state_dict().items()}
    for _ in range(3):
        optimizer.zero_grad()
        loss = (m(x, g) - x[:, :, :3]).square().mean()
        assert torch.isfinite(loss)
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
        optimizer.step()
    changed = {k for k, v in m.state_dict().items() if not torch.equal(v, before[k])}
    assert any(k.startswith('source_importance.') for k in changed)
    assert any(k.startswith('center_fusion.') for k in changed)
    assert 'mono.dec_conv2a.weight' in changed
    assert 'mono.enc_conv3.weight' in changed


def test_scf_does_not_change_legacy_cli_or_npz_contract():
    from stereo_oidn import MODEL_IDS, ALL_MODEL_IDS
    from stereo_oidn.cli import make_parser
    from stereo_oidn.train import training_geometry_fields
    assert MODEL_ID in ALL_MODEL_IDS and MODEL_ID not in MODEL_IDS
    assert MODEL_IDS[0] == 'mono'
    with pytest.raises(PipelineError, match='SCFGeometry'):
        training_geometry_fields(MODEL_ID)
    with pytest.raises(SystemExit):
        make_parser().parse_args(['train', '--config', 'unused.json', '--model-id', MODEL_ID])


def test_checkpoint_roundtrip_and_legacy_geometry_rejection(tmp_path):
    m, c = build_model(MODEL_ID)
    x, g = inputs()
    with pytest.raises(ValueError, match='rebuilt from depth/cameras'):
        m(x, GeometryBundle.identity(1, 32, 48))
    with pytest.raises(PipelineError):
        validate_checkpoint_model_config(MODEL_ID, {}, c, operation='test')
    validate_checkpoint_model_config(MODEL_ID, {'model_config': c, 'model_config_sha256': sha256_json(c)}, c, operation='test')
    pa, _ = build_model('centered-trunk-h4-h2-pa-splat')
    with pytest.raises(RuntimeError):
        m.load_state_dict(pa.state_dict(), strict=True)
    p = tmp_path / 'model.pth'
    torch.save(m.state_dict(), p)
    other, _ = build_model(MODEL_ID)
    other.load_state_dict(torch.load(p, weights_only=True), strict=True)
    torch.testing.assert_close(m(x, g), other(x, g), rtol=0, atol=0)
    assert torch.isfinite(forward_model(m, MODEL_ID, x, g)).all()


def test_camera_convention_and_alignment_rejected():
    p, pose = cameras()
    cp, cv = midpoint_camera(p, pose)
    with pytest.raises(ValueError, match='divisible by 16'):
        build_scf_geometry(torch.ones(1, 2, 1, 31, 32), torch.linalg.inv(p), pose, cp, cv)
    with pytest.raises(ValueError, match='perspective'):
        build_scf_geometry(torch.ones(1, 2, 1, 32, 32), torch.eye(4).expand(1, 2, 4, 4), pose, cp, cv)


def test_cpu_mixed_precision_and_half_empty_support():
    x, g = inputs()
    m, _ = build_model(MODEL_ID)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        out = m(x, g)
        loss = out.float().square().mean()
    loss.backward()
    assert torch.isfinite(out).all()
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
    empty = SCFGeometry({s: SCFLevel(v.grid, v.valid * 0, v.center_depth, v.visibility)
                         for s, v in g.levels.items()}, g.image_size)
    with torch.no_grad():
        out = m.half()(x.half(), empty)
    assert torch.isfinite(out).all()


def test_raw_camera_adapter_excludes_sky_without_cross_eye_mask():
    p, pose = cameras(baseline=0)
    cameras_record = {eye: {'projection': p[0, i].T.flatten().tolist(),
                            'inverse_projection': torch.linalg.inv(p[0, i]).T.flatten().tolist(),
                            'inverse_view': pose[0, i].T.flatten().tolist()}
                      for i, eye in enumerate(('left', 'right'))}
    d = torch.full((1, 2, 1, 32, 32), .8)
    d[..., 16:] = 1.  # no surface
    g = geometry_from_ndc_capture(d, cameras_record, visibility=torch.zeros_like(d))
    for v in g.levels.values():
        half = v.valid.shape[-1]//2
        assert v.valid[..., :half].min() == 1
        assert not v.valid[..., half:].any()
