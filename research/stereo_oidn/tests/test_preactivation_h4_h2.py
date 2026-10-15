"""Contracts for H4→H2-PA, independent of a trained quality claim."""
import pytest
import os
import importlib.util
from pathlib import Path
import torch
import torch.nn.functional as F

from stereo_oidn.geometry import GeometryBundle, materialize_geometry_pyramid
from stereo_oidn.io import PipelineError, sha256_json
from stereo_oidn.models import PreActivationH4H2CenteredTrunkStereoOIDN
from stereo_oidn.train import build_model, forward_model, validate_checkpoint_model_config
from stereo_oidn.native_inference import prepare_native_inference, cudnn_fused_inference_available
from stereo_oidn.oidn_weights import apply_official_mono_weights, validate_official_initialization_record

MODEL_ID = "centered-trunk-h4-h2-pa-splat"
torch.set_num_threads(1)


def test_pinned_official_weights_and_training_smoke():
    configured = os.environ.get('TAURAY_STEREO_OIDN_WEIGHTS')
    archive = Path(configured) if configured else Path(r"F:\stereo-oidn-formal\official\oidn-2.5.1\rt_hdr_calb_cnrm.tza")
    if configured:
        assert archive.is_file(), 'Explicit official archive path must exist'
    if not archive.is_file():
        pytest.skip("local pinned official archive unavailable")
    model, _ = build_model(MODEL_ID)
    record = apply_official_mono_weights(model, archive)
    validate_official_initialization_record(record, model_id=MODEL_ID)
    assert record["application"]["matched_tensor_count"] == 32
    assert record["application"]["stereo_tensor_count"] == 13
    value, geometry = inputs()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-5)
    before = model.mono.dec_conv2a.weight.detach().clone()
    for _ in range(3):
        optimizer.zero_grad()
        output = model(value, geometry)
        loss = (output - value[:, :, :3]).square().mean()
        assert torch.isfinite(loss)
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        optimizer.step()
    assert not torch.equal(before[:, :96], model.mono.dec_conv2a.weight[:, :96])
    assert not torch.equal(before[:, 96:], model.mono.dec_conv2a.weight[:, 96:])


def test_canonical_initialization_preserves_mono_and_is_repeatable():
    path = Path(__file__).resolve().parents[3] / "tools/train_stereo_oidn_canonical_warmstart.py"
    spec = importlib.util.spec_from_file_location("pa_canonical_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model, _ = build_model(MODEL_ID)
    before = {k: v.clone() for k, v in model.mono.state_dict().items()}
    kwargs = dict(base_seed=902, stereo_strength=0.1, build_model=build_model)
    first = module.canonicalize_model_components(model, MODEL_ID, **kwargs)
    second = module.canonicalize_model_components(model, MODEL_ID, **kwargs)
    assert first == second
    assert first["h4-h2-pa"]["tensor_count"] == 13
    for key, tensor in model.mono.state_dict().items():
        assert torch.equal(tensor, before[key])


def inputs(device="cpu", height=32, width=48):
    torch.manual_seed(903)
    value = torch.rand(1, 2, 9, height, width, device=device)
    geometry = materialize_geometry_pyramid(
        GeometryBundle.identity(1, height, width, device=value.device), scales=(2, 4)
    )
    return value, geometry


def test_registry_and_checkpoint_isolation():
    model, config = build_model(MODEL_ID)
    assert isinstance(model, PreActivationH4H2CenteredTrunkStereoOIDN)
    assert not hasattr(model, "eye_fusion")
    state = {k: v for k, v in model.state_dict().items() if not k.startswith("mono.")}
    assert len(state) == 13
    assert sum(v.numel() for v in state.values()) == 80459
    assert config["transfer"] == "signed-preactivation-without-bias"
    metadata = {"model_config": config, "model_config_sha256": sha256_json(config)}
    validate_checkpoint_model_config(MODEL_ID, metadata, config, operation="test")
    with pytest.raises(PipelineError):
        validate_checkpoint_model_config(MODEL_ID, {}, config, operation="test")
    for old_id in ("centered-trunk-h4-h2-splat", "centered-trunk-h4-h2-compact-splat"):
        old, _ = build_model(old_id)
        with pytest.raises(RuntimeError):
            model.load_state_dict(old.state_dict(), strict=True)


def test_same_coordinate_h2_block_matches_oidn_and_both_weight_slices_train():
    torch.manual_seed(904)
    model, _ = build_model(MODEL_ID)
    h4 = torch.randn(2, 96, 8, 12, requires_grad=True)
    pool1 = torch.randn(2, 32, 16, 24, requires_grad=True)
    signed = F.conv2d(F.interpolate(h4, scale_factor=2, mode="nearest"),
                      model.mono.dec_conv2a.weight[:, :96], padding=1)
    actual = model._fuse_eye_h2(pool1, signed, torch.ones(2, 1, 16, 24))
    expected = model.mono.decode_h4_to_h2(h4, pool1)
    # The public helper returns its debug dictionary as a second item.
    if isinstance(expected, tuple):
        expected = expected[0]
    torch.testing.assert_close(actual, expected, atol=4e-7, rtol=3e-5)
    actual.square().mean().backward()
    grad = model.mono.dec_conv2a.weight.grad
    assert grad[:, :96].abs().sum() > 0
    assert grad[:, 96:].abs().sum() > 0
    assert torch.isfinite(grad).all()


def test_transfer_is_signed_unbiased_and_skips_second_convolution():
    model, _ = build_model(MODEL_ID)
    with torch.no_grad():
        model.mono.dec_conv2a.weight[:, :96].fill_(-1)
        model.mono.dec_conv2a.bias.fill_(100)
    calls = []
    handle = model.mono.dec_conv2b.register_forward_hook(lambda *args: calls.append(1))
    h4, signed, transfer = model._run_center_to_h2(torch.rand(1, 48, 8, 12))
    handle.remove()
    assert not calls
    assert (signed < 0).any()
    torch.testing.assert_close(signed, F.conv2d(
        F.interpolate(h4, scale_factor=2, mode="nearest"),
        model.mono.dec_conv2a.weight[:, :96], padding=1))
    assert transfer is signed


def test_swap_veto_target_only_and_optimizer_step():
    model, _ = build_model(MODEL_ID)
    value, geometry = inputs()
    output, debug = model(value, geometry, return_debug=True)
    assert debug["path"] == "centered-trunk-h4-h2-pa"
    torch.testing.assert_close(model(value.flip(1), geometry.swapped()), output.flip(1), atol=2e-6, rtol=2e-6)
    invalid = materialize_geometry_pyramid(GeometryBundle.invalid(1, 32, 48), scales=(2, 4))
    closed, closed_debug = model(value, invalid, gate_override=1, return_debug=True)
    assert torch.count_nonzero(closed_debug["gate"]) == 0
    torch.testing.assert_close(closed, closed_debug["local"], atol=0, rtol=0)
    altered = value.clone()
    altered[:, 1] += 10
    kwargs = {"cross_eye_modes": {"centered": "target-only"}}
    torch.testing.assert_close(model(value, geometry, **kwargs)[:, 0],
                               model(altered, geometry, **kwargs)[:, 0])
    before = model.mono.dec_conv2a.weight.detach().clone()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    loss = (output - value[:, :, :3]).square().mean() + debug["local"].square().mean()
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    optimizer.step()
    assert not torch.equal(before, model.mono.dec_conv2a.weight)


def test_public_forward_odd_dimensions():
    model, _ = build_model(MODEL_ID)
    value, _ = inputs(height=31, width=45)
    geometry = GeometryBundle.identity(1, 31, 45)
    result = forward_model(model, MODEL_ID, value, geometry)
    assert result.shape == (1, 2, 3, 31, 45)
    assert torch.isfinite(result).all()


@pytest.mark.skipif(not cudnn_fused_inference_available(), reason="CUDA required")
@pytest.mark.parametrize("precision,kernels", [("fp32", "disabled"), ("fp16", "disabled"), ("fp32", "required"), ("fp16", "required")])
def test_native_matches_eager(precision, kernels):
    model, _ = build_model(MODEL_ID)
    model = model.cuda().eval()
    value, geometry = inputs("cuda")
    native = prepare_native_inference(model, MODEL_ID, precision=precision, stereo_kernels=kernels)
    with torch.inference_mode():
        expected = model(value, geometry)
        actual = native(value, geometry)
    assert actual.dtype == expected.dtype
    torch.testing.assert_close(actual, expected, atol=2e-3 if precision == "fp16" else 8e-5, rtol=8e-3 if precision == "fp16" else 3e-4)
    if kernels == "required":
        assert native.custom_stereo_active
    with pytest.raises(TypeError):
        prepare_native_inference(model, "centered-trunk-h4-h2-splat")
