from __future__ import annotations

import pytest
import torch

from stereo_oidn.geometry import GeometryBundle, materialize_geometry_pyramid
from stereo_oidn.models import (
    CenteredTrunkStereoOIDN,
    CompactH4H2CenteredTrunkStereoOIDN,
    H4H2CenteredTrunkStereoOIDN,
    OIDNBalancedUNet,
)
from stereo_oidn.native_inference import (
    NativeCenteredH4OIDN,
    NativeCompactH4H2OIDN,
    NativeExecutionConfig,
    NativeH4H2OIDN,
    NativeMonoOIDN,
    cudnn_fused_inference_available,
    prepare_native_inference,
)


pytestmark = pytest.mark.skipif(
    not cudnn_fused_inference_available(),
    reason="native OIDN inference requires CUDA and cuDNN",
)


def _model_and_input() -> tuple[OIDNBalancedUNet, torch.Tensor]:
    torch.manual_seed(1901)
    model = OIDNBalancedUNet().eval().cuda()
    value = torch.randn(2, 9, 32, 48, device="cuda")
    return model, value


def test_native_fp32_mono_preserves_shape_dtype_and_numerics() -> None:
    model, value = _model_and_input()
    before = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
    native = NativeMonoOIDN(
        model,
        config=NativeExecutionConfig(precision="fp32"),
    )
    with torch.inference_mode():
        expected = model(value)
        actual = native(value)
    assert actual.shape == expected.shape
    assert actual.dtype == value.dtype
    torch.testing.assert_close(actual, expected, atol=8.0e-5, rtol=2.0e-4)
    for name, tensor in model.state_dict().items():
        assert torch.equal(tensor, before[name]), name


def test_native_fp16_mono_returns_requested_public_dtype() -> None:
    model, value = _model_and_input()
    native = prepare_native_inference(
        model,
        "mono",
        precision="fp16",
        preserve_output_dtype=True,
    )
    with torch.inference_mode():
        expected = model(value)
        actual = native(value)
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, expected, atol=2.0e-3, rtol=8.0e-3)


def test_native_rejects_debug_and_misaligned_input() -> None:
    model, value = _model_and_input()
    native = NativeMonoOIDN(model)
    with torch.inference_mode():
        with pytest.raises(ValueError, match="debug activations"):
            native(value, return_debug=True)
        with pytest.raises(ValueError, match="multiples of 16"):
            native(value[..., :-1])


def test_native_executor_is_immutable_and_inference_only() -> None:
    model, value = _model_and_input()
    native = NativeMonoOIDN(model)
    with pytest.raises(RuntimeError, match="no_grad"):
        native(value)
    with pytest.raises(RuntimeError, match="train mode"):
        native.train()
    with pytest.raises(RuntimeError, match="cannot change device or dtype"):
        native.half()
    with pytest.raises(RuntimeError, match="weights are immutable"):
        native.load_state_dict(native.state_dict())
    with torch.inference_mode():
        with pytest.raises(TypeError, match="floating dtype"):
            native(torch.ones_like(value, dtype=torch.int32))


def test_native_factory_rejects_unsupported_model() -> None:
    model, _ = _model_and_input()
    with pytest.raises(TypeError, match="CenteredTrunkStereoOIDN"):
        prepare_native_inference(model, "centered-trunk-h4-fast-splat")
    with pytest.raises(ValueError, match="does not yet support"):
        prepare_native_inference(model, "centered-trunk-h4-splat")


def _centered_model_input_geometry() -> tuple[
    CenteredTrunkStereoOIDN, torch.Tensor, GeometryBundle
]:
    torch.manual_seed(1907)
    model = CenteredTrunkStereoOIDN(4, fast_fusion=True).eval().cuda()
    value = torch.randn(1, 2, 9, 32, 48, device="cuda")
    geometry = materialize_geometry_pyramid(
        GeometryBundle.identity(
            1,
            value.shape[-2],
            value.shape[-1],
            device=value.device,
            dtype=value.dtype,
        )
    )
    return model, value, geometry


def test_native_fp32_centered_h4_matches_eager_without_custom_kernels() -> None:
    model, value, geometry = _centered_model_input_geometry()
    native = NativeCenteredH4OIDN(
        model,
        config=NativeExecutionConfig(
            precision="fp32", stereo_kernels="disabled"
        ),
    )
    with torch.inference_mode():
        expected = model(value, geometry)
        actual = native(value, geometry)
    assert not native.custom_stereo_active
    assert actual.shape == expected.shape
    assert actual.dtype == value.dtype
    torch.testing.assert_close(actual, expected, atol=8.0e-5, rtol=3.0e-4)


def test_native_fp16_centered_h4_is_finite_and_preserves_public_dtype() -> None:
    model, value, geometry = _centered_model_input_geometry()
    native = NativeCenteredH4OIDN(
        model,
        config=NativeExecutionConfig(
            precision="fp16", stereo_kernels="disabled"
        ),
    )
    with torch.inference_mode():
        expected = model(value, geometry)
        actual = native(value, geometry)
    assert actual.dtype == value.dtype
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, atol=2.0e-3, rtol=8.0e-3)


def test_native_fp16_center_fusion_does_not_attenuate_tiny_support() -> None:
    model, _, _ = _centered_model_input_geometry()
    native = NativeCenteredH4OIDN(
        model,
        config=NativeExecutionConfig(
            precision="fp16", stereo_kernels="disabled"
        ),
    )
    feature = torch.full(
        (1, 1, 48, 2, 3), 0.75, device="cuda", dtype=torch.float16
    )
    routed = feature.expand(-1, 2, -1, -1, -1).clone()
    support = torch.full(
        (1, 2, 1, 2, 3),
        2.0**-14,
        device="cuda",
        dtype=torch.float16,
    )
    with torch.inference_mode():
        center, center_support = native._fuse_center(routed, support)
    torch.testing.assert_close(center, feature[:, 0], atol=5.0e-4, rtol=0.0)
    assert torch.all(center_support > 0)


def test_native_centered_h4_required_transfer_kernels_are_active() -> None:
    model, value, geometry = _centered_model_input_geometry()
    native = NativeCenteredH4OIDN(
        model,
        config=NativeExecutionConfig(
            precision="fp32", stereo_kernels="required"
        ),
    )
    with torch.inference_mode():
        expected = model(value, geometry)
        actual = native(value, geometry)
    assert native.custom_stereo_active
    torch.testing.assert_close(actual, expected, atol=8.0e-5, rtol=3.0e-4)


def test_selected_custom_kernel_execution_errors_do_not_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import stereo_oidn.native_kernels as native_kernels

    model, value, geometry = _centered_model_input_geometry()
    native = NativeCenteredH4OIDN(
        model,
        config=NativeExecutionConfig(precision="fp32", stereo_kernels="auto"),
    )
    monkeypatch.setattr(
        native_kernels,
        "native_depth_aware_splat_eligible",
        lambda *_args, **_kwargs: True,
    )

    def fail_selected_kernel(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("synthetic custom-kernel failure")

    monkeypatch.setattr(
        native_kernels, "depth_aware_splat", fail_selected_kernel
    )
    native._native_splat_active = True
    native._native_gather_active = True
    with torch.inference_mode():
        with pytest.raises(RuntimeError, match="synthetic custom-kernel failure"):
            native(value, geometry)
    assert not native.custom_stereo_active


def test_native_centered_rejects_non_fast_or_non_h4_models() -> None:
    with pytest.raises(ValueError, match="fast H/4"):
        NativeCenteredH4OIDN(CenteredTrunkStereoOIDN(4).eval().cuda())
    with pytest.raises(ValueError, match="fast H/4"):
        NativeCenteredH4OIDN(CenteredTrunkStereoOIDN(2).eval().cuda())


def _compact_model_input_geometry() -> tuple[
    CompactH4H2CenteredTrunkStereoOIDN, torch.Tensor, GeometryBundle
]:
    torch.manual_seed(1913)
    model = CompactH4H2CenteredTrunkStereoOIDN().eval().cuda()
    value = torch.randn(1, 2, 9, 32, 48, device="cuda")
    geometry = materialize_geometry_pyramid(
        GeometryBundle.identity(
            1,
            value.shape[-2],
            value.shape[-1],
            device=value.device,
            dtype=value.dtype,
        ),
        scales=(2, 4),
    )
    return model, value, geometry


def test_native_fp32_compact_h4_h2_matches_eager_without_custom_kernels() -> None:
    model, value, geometry = _compact_model_input_geometry()
    native = NativeCompactH4H2OIDN(
        model,
        config=NativeExecutionConfig(
            precision="fp32", stereo_kernels="disabled"
        ),
    )
    with torch.inference_mode():
        expected = model(value, geometry)
        actual = native(value, geometry)
    assert not native.custom_stereo_active
    assert actual.shape == expected.shape
    assert actual.dtype == value.dtype
    torch.testing.assert_close(actual, expected, atol=8.0e-5, rtol=3.0e-4)


def test_native_fp16_compact_h4_h2_preserves_public_dtype() -> None:
    model, value, geometry = _compact_model_input_geometry()
    native = prepare_native_inference(
        model,
        NativeCompactH4H2OIDN.model_id,
        precision="fp16",
        preserve_output_dtype=True,
        stereo_kernels="disabled",
    )
    assert isinstance(native, NativeCompactH4H2OIDN)
    with torch.inference_mode():
        expected = model(value, geometry)
        actual = native(value, geometry)
    assert actual.dtype == value.dtype
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, atol=2.0e-3, rtol=8.0e-3)


def test_native_compact_h4_h2_required_transfer_kernels_are_active() -> None:
    model, value, geometry = _compact_model_input_geometry()
    native = NativeCompactH4H2OIDN(
        model,
        config=NativeExecutionConfig(
            precision="fp32", stereo_kernels="required"
        ),
    )
    with torch.inference_mode():
        expected = model(value, geometry)
        actual = native(value, geometry)
    assert native.custom_stereo_active
    torch.testing.assert_close(actual, expected, atol=8.0e-5, rtol=3.0e-4)


def test_native_compact_factory_rejects_wrong_model_type() -> None:
    model, _ = _model_and_input()
    with pytest.raises(TypeError, match="CompactH4H2CenteredTrunkStereoOIDN"):
        prepare_native_inference(model, NativeCompactH4H2OIDN.model_id)


def test_native_fp32_uncompressed_h4_h2_matches_eager() -> None:
    torch.manual_seed(1917)
    model = H4H2CenteredTrunkStereoOIDN().eval().cuda()
    value = torch.randn(1, 2, 9, 32, 48, device="cuda")
    geometry = materialize_geometry_pyramid(
        GeometryBundle.identity(
            1,
            value.shape[-2],
            value.shape[-1],
            device=value.device,
            dtype=value.dtype,
        ),
        scales=(2, 4),
    )
    native = prepare_native_inference(
        model,
        NativeH4H2OIDN.model_id,
        precision="fp32",
        stereo_kernels="required",
    )
    assert isinstance(native, NativeH4H2OIDN)
    assert not isinstance(native, NativeCompactH4H2OIDN)
    with torch.inference_mode():
        expected = model(value, geometry)
        actual = native(value, geometry)
    assert native.custom_stereo_active
    assert actual.dtype == value.dtype
    torch.testing.assert_close(actual, expected, atol=8.0e-5, rtol=3.0e-4)


def test_native_uncompressed_identity_rejects_compressed_model() -> None:
    model, _, _ = _compact_model_input_geometry()
    with pytest.raises(TypeError, match="requires C_t=64"):
        prepare_native_inference(model, NativeH4H2OIDN.model_id)
