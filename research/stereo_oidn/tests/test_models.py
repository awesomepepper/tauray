from __future__ import annotations

import pytest
import torch

from stereo_oidn.geometry import (
    GeometryBundle,
    crop_stereo_tensor,
    crop_top_level_debug,
    get_geometry_field,
    grid_inside_mask,
    identity_grid,
    materialize_geometry_pyramid,
    pad_stereo_to_alignment,
)
from stereo_oidn.losses import (
    StereoObjective,
    pu_decode,
    pu_encode,
    pu_reconstruction_loss,
    residual_binocular_consistency_loss,
)
from stereo_oidn.models import (
    CenteredFeatureStereoOIDN,
    DecisionRoutingStereoOIDN,
    OIDNBalancedUNet,
    StereoAdapterOIDN,
    compose_target_only,
)
from stereo_oidn.transfers import depth_aware_splat, warp_other_to_target


torch.set_num_threads(1)


def stereo_input(batch: int = 1, height: int = 32, width: int = 32):
    generator = torch.Generator().manual_seed(7)
    return torch.rand(batch, 2, 9, height, width, generator=generator)


def exact_geometry(value: torch.Tensor) -> GeometryBundle:
    return GeometryBundle.identity(
        value.shape[0],
        value.shape[-2],
        value.shape[-1],
        device=value.device,
        dtype=value.dtype,
    )


def splat_geometry(value: torch.Tensor) -> GeometryBundle:
    geometry = exact_geometry(value)
    # Auto routing chooses splat when exact centered maps are absent.
    geometry.eye_to_center_grid = None
    geometry.eye_to_center_mask = None
    return geometry


@pytest.mark.parametrize(
    ("route_mode", "geometry_factory"),
    (("exact", exact_geometry), ("splat", splat_geometry)),
)
def test_centered_routes_reject_missing_return_map(
    route_mode, geometry_factory
):
    value = stereo_input(height=32, width=32)
    geometry = geometry_factory(value)
    geometry.center_to_eye_grid = None
    model = CenteredFeatureStereoOIDN().eval()
    with pytest.raises(KeyError, match="refusing a silent mono fallback"):
        model(value, geometry, route_mode=route_mode)


@pytest.mark.parametrize(("height", "width"), [(17, 19), (23, 31)])
def test_geometry_aware_pad_roundtrip_and_boundaries(height, width):
    value = stereo_input(height=height, width=width)
    geometry = exact_geometry(value)
    original_grid = geometry.target_to_source_grid.clone()
    original_mask = geometry.target_to_source_mask.clone()

    padded, padded_geometry, pad = pad_stereo_to_alignment(value, geometry)
    assert padded_geometry is not None
    assert pad.original_size == (height, width)
    assert pad.padded_size == (32, 32)
    assert padded.shape == (1, 2, 9, 32, 32)
    assert torch.equal(padded[..., :height, :width], value)
    assert torch.count_nonzero(padded[..., height:, :]) == 0
    assert torch.count_nonzero(padded[..., :, width:]) == 0

    # The operation is pure, even though every bundle tensor is transformed.
    assert torch.equal(geometry.target_to_source_grid, original_grid)
    assert torch.equal(geometry.target_to_source_mask, original_mask)
    assert padded_geometry.target_to_source_grid.data_ptr() != original_grid.data_ptr()

    mask = padded_geometry.target_to_source_mask
    safe = padded_geometry.stereo_safe_mask
    risk = padded_geometry.risk_mask
    depth = padded_geometry.depth
    assert torch.count_nonzero(mask[..., :height, :width] - 1.0) == 0
    assert torch.count_nonzero(mask[..., height:, :]) == 0
    assert torch.count_nonzero(mask[..., :, width:]) == 0
    assert torch.count_nonzero(safe[..., height:, :]) == 0
    assert torch.count_nonzero(safe[..., :, width:]) == 0
    assert torch.all(risk[..., height:, :] == 1)
    assert torch.all(risk[..., :, width:] == 1)
    assert torch.all(torch.isinf(depth[..., height:, :]))
    assert torch.all(torch.isinf(depth[..., :, width:]))

    warped, valid = warp_other_to_target(
        padded,
        padded_geometry.target_to_source_grid,
        padded_geometry.target_to_source_mask,
    )
    torch.testing.assert_close(
        crop_stereo_tensor(warped, pad), value.flip(1), atol=5.0e-6, rtol=5.0e-6
    )
    assert torch.equal(
        crop_stereo_tensor(valid, pad), torch.ones_like(original_mask)
    )

    debug = {
        "mono": warped[:, :, :3],
        "valid_mask": valid,
        "h4": torch.zeros(1, 2, 4, 8, 8),
        "nested": {"full": warped},
    }
    cropped_debug = crop_top_level_debug(debug, pad)
    assert cropped_debug["mono"].shape[-2:] == (height, width)
    assert cropped_debug["valid_mask"].shape[-2:] == (height, width)
    assert cropped_debug["h4"].shape[-2:] == (8, 8)
    assert cropped_debug["nested"]["full"].shape[-2:] == (32, 32)


def test_geometry_pad_preserves_invalid_coordinates_and_aligned_noop():
    value = stereo_input(height=17, width=19)
    geometry = exact_geometry(value)
    geometry.target_to_source_grid[:, :, 0, 0] = torch.tensor([1.5, 0.0])
    padded, padded_geometry, _ = pad_stereo_to_alignment(value, geometry)
    assert padded_geometry is not None
    invalid = padded_geometry.target_to_source_grid[:, 0, 0, 0]
    assert torch.equal(invalid, torch.tensor([[1.5, 0.0]]))
    inside = grid_inside_mask(padded_geometry.target_to_source_grid[:, 0])
    assert inside[0, 0, 0, 0] == 0
    assert torch.all(padded_geometry.target_to_source_grid[:, :, 17:, :, 0] > 1)
    assert torch.all(padded_geometry.target_to_source_grid[:, :, :, 19:, 0] > 1)

    aligned_value = torch.rand_like(padded)
    aligned_geometry = GeometryBundle.identity(1, 32, 32)
    aligned, aligned_clone, info = pad_stereo_to_alignment(
        aligned_value, aligned_geometry
    )
    assert info.is_aligned
    assert torch.equal(aligned, aligned_value)
    assert aligned.data_ptr() != aligned_value.data_ptr()
    assert aligned_clone is not None
    assert torch.equal(
        aligned_clone.target_to_source_grid,
        aligned_geometry.target_to_source_grid,
    )
    assert (
        aligned_clone.target_to_source_grid.data_ptr()
        != aligned_geometry.target_to_source_grid.data_ptr()
    )


def test_geometry_aware_pad_commutes_with_eye_swap():
    value = stereo_input(height=17, width=19)
    geometry = exact_geometry(value)
    padded, padded_geometry, _ = pad_stereo_to_alignment(value, geometry)
    swapped_value, swapped_geometry, _ = pad_stereo_to_alignment(
        value.flip(1), geometry.swapped()
    )
    assert padded_geometry is not None and swapped_geometry is not None
    assert torch.equal(swapped_value, padded.flip(1))
    for name in (
        "target_to_source_grid",
        "target_to_source_mask",
        "eye_to_center_grid",
        "eye_to_center_mask",
        "center_to_eye_grid",
        "center_to_eye_mask",
        "eye_to_center_splat",
        "eye_to_center_splat_mask",
        "depth",
        "stereo_safe_mask",
        "risk_mask",
    ):
        torch.testing.assert_close(
            getattr(swapped_geometry, name), getattr(padded_geometry, name).flip(1)
        )


def test_geometry_pyramid_uses_ceil_and_conservative_boundaries():
    height, width = 17, 19
    geometry = GeometryBundle.identity(1, height, width)
    geometry.target_to_source_mask[..., -1, -1] = 0
    geometry.stereo_safe_mask[..., 0, 0] = 0
    geometry.risk_mask[..., -1, -1] = 1
    geometry.gate_features = torch.rand(1, 2, 3, height, width)
    geometry.center_to_eye_grid[..., 0] = 0.25
    geometry.center_to_eye_grid[..., 1] = -0.5
    geometry.target_to_source_confidence = torch.rand(
        1, 2, 1, height, width
    )
    original_mask = geometry.target_to_source_mask.clone()

    pyramid = materialize_geometry_pyramid(geometry)
    expected_sizes = {1: (17, 19), 4: (5, 5), 8: (3, 3), 16: (2, 2)}
    for scale, size in expected_sizes.items():
        assert get_geometry_field(
            pyramid, "target_to_source_grid", scale=scale
        ).shape[2:4] == size
        centered_grid = get_geometry_field(
            pyramid, "center_to_eye_grid", scale=scale
        )
        torch.testing.assert_close(
            centered_grid[..., 0], torch.full_like(centered_grid[..., 0], 0.25)
        )
        torch.testing.assert_close(
            centered_grid[..., 1], torch.full_like(centered_grid[..., 1], -0.5)
        )
        assert get_geometry_field(
            pyramid, "target_to_source_mask", scale=scale
        ).shape[-2:] == size
        assert get_geometry_field(pyramid, "depth", scale=scale).shape[-2:] == size
        assert get_geometry_field(
            pyramid, "gate_features", scale=scale
        ).shape[-2:] == size
        assert get_geometry_field(
            pyramid, "target_to_source_confidence", scale=scale
        ).shape[-2:] == size
        assert get_geometry_field(
            pyramid, "target_to_source_mask", scale=scale
        )[..., -1, -1].eq(0).all()
        assert get_geometry_field(
            pyramid, "stereo_safe_mask", scale=scale
        )[..., 0, 0].eq(0).all()
        assert get_geometry_field(
            pyramid, "risk_mask", scale=scale
        )[..., -1, -1].eq(1).all()

    # scale=None prefers the materialized full-resolution entry.
    assert torch.equal(
        get_geometry_field(pyramid, "target_to_source_mask"),
        get_geometry_field(pyramid, "target_to_source_mask", scale=1),
    )
    assert torch.equal(geometry.target_to_source_mask, original_mask)

    # A materialized odd pyramid remains coherent when padded for the core.
    value = stereo_input(height=height, width=width)
    _, padded_pyramid, _ = pad_stereo_to_alignment(value, pyramid)
    assert padded_pyramid is not None
    assert get_geometry_field(
        padded_pyramid, "target_to_source_grid", scale=4
    ).shape[2:4] == (8, 8)
    padded_scale4_mask = get_geometry_field(
        padded_pyramid, "target_to_source_mask", scale=4
    )
    assert padded_scale4_mask.shape[-2:] == (8, 8)
    assert torch.count_nonzero(padded_scale4_mask[..., 5:, :]) == 0
    assert torch.count_nonzero(padded_scale4_mask[..., :, 5:]) == 0


@pytest.mark.parametrize(
    ("factory", "route_mode"),
    [
        (DecisionRoutingStereoOIDN, None),
        (StereoAdapterOIDN, None),
        (CenteredFeatureStereoOIDN, "exact"),
        (CenteredFeatureStereoOIDN, "splat"),
    ],
)
def test_odd_input_pad_pyramid_model_crop(factory, route_mode):
    value = stereo_input(height=17, width=19)
    padded, geometry, pad = pad_stereo_to_alignment(value, exact_geometry(value))
    assert geometry is not None
    geometry = materialize_geometry_pyramid(geometry)
    kwargs = {"return_debug": True}
    if route_mode is not None:
        kwargs["route_mode"] = route_mode
    output, debug = factory().eval()(padded, geometry, **kwargs)
    cropped = crop_stereo_tensor(output, pad)
    cropped_debug = crop_top_level_debug(debug, pad)
    assert cropped.shape == (1, 2, 3, 17, 19)
    assert cropped_debug["mono"].shape == cropped.shape


def test_balanced_mono_contract_and_h4_channels():
    model = OIDNBalancedUNet()
    value = stereo_input()[:, 0]
    output, debug = model(value, return_debug=True)
    assert output.shape == (1, 3, 32, 32)
    assert model.color_transfer == "oidn-pu2-v2.5.1"
    assert model.color_transfer_normalized is True
    # OIDN v2.5.1 balanced topology: pool2 is the fixed 48ch adapter
    # contract, while enc_conv3 itself is 64ch at the same H/4 resolution.
    assert debug["encoder"]["pool2"].shape == (1, 48, 8, 8)
    assert debug["encoder"]["h4"].shape == (1, 64, 8, 8)
    assert debug["encoder"]["h8"].shape == (1, 64, 4, 4)
    assert debug["encoder"]["enc4"].shape == (1, 80, 4, 4)
    assert debug["encoder"]["h16"].shape == (1, 96, 2, 2)
    assert debug["decoder"]["h8"].shape == (1, 112, 4, 4)
    assert debug["decoder"]["h4"].shape == (1, 96, 8, 8)
    assert debug["decoder"]["h2"].shape == (1, 64, 16, 16)
    assert debug["decoder"]["h1a"].shape == (1, 64, 32, 32)
    assert debug["decoder"]["h1"].shape == (1, 32, 32, 32)
    assert model.dec_conv1a.in_channels == 64 + 9


@pytest.mark.parametrize(
    ("factory", "route_mode"),
    [
        (DecisionRoutingStereoOIDN, None),
        (StereoAdapterOIDN, None),
        (CenteredFeatureStereoOIDN, "exact"),
        (CenteredFeatureStereoOIDN, "splat"),
    ],
)
def test_stereo_shapes_and_gradients(factory, route_mode):
    value = stereo_input().requires_grad_(True)
    geometry = exact_geometry(value) if route_mode != "splat" else splat_geometry(value)
    model = factory()
    kwargs = {"return_debug": True, "gate_override": 1.0}
    if route_mode is not None:
        kwargs["route_mode"] = route_mode
    output, debug = model(value, geometry, **kwargs)
    assert output.shape == (1, 2, 3, 32, 32)
    assert debug["mono"].shape == output.shape
    output.square().mean().backward()
    assert value.grad is not None
    assert torch.isfinite(value.grad).all()
    parameter_gradients = [
        parameter.grad
        for parameter in model.parameters()
        if parameter.grad is not None
    ]
    assert parameter_gradients
    assert all(torch.isfinite(gradient).all() for gradient in parameter_gradients)


@pytest.mark.parametrize(
    ("factory", "extra"),
    [
        (DecisionRoutingStereoOIDN, {}),
        (StereoAdapterOIDN, {}),
        (CenteredFeatureStereoOIDN, {"route_mode": "exact"}),
    ],
)
def test_eye_swap_equivariance(factory, extra):
    model = factory()
    if isinstance(model, DecisionRoutingStereoOIDN):
        generator = torch.Generator().manual_seed(41)
        for head in (
            model.experts.full_head,
            model.experts.half_head,
            model.experts.quarter_head,
        ):
            torch.nn.init.normal_(head[-1].weight, generator=generator)
    model.eval()
    value = stereo_input()
    geometry = exact_geometry(value)
    with torch.no_grad():
        output = model(value, geometry, gate_override=1.0, **extra)
        swapped = model(
            value.flip(1), geometry.swapped(), gate_override=1.0, **extra
        )
    torch.testing.assert_close(swapped, output.flip(1), atol=2.0e-6, rtol=2.0e-6)


@pytest.mark.parametrize(
    ("factory", "extra"),
    [
        (DecisionRoutingStereoOIDN, {}),
        (StereoAdapterOIDN, {}),
        (CenteredFeatureStereoOIDN, {"route_mode": "exact"}),
    ],
)
def test_zero_mask_is_strict_mono_bypass(factory, extra):
    model = factory()
    model.eval()
    value = stereo_input()
    geometry = GeometryBundle.invalid(1, 32, 32)
    with torch.no_grad():
        output, debug = model(value, geometry, return_debug=True, **extra)
    assert torch.equal(output, debug["mono"])


@pytest.mark.parametrize(
    ("factory", "extra"),
    [
        (DecisionRoutingStereoOIDN, {}),
        (StereoAdapterOIDN, {}),
        (CenteredFeatureStereoOIDN, {"route_mode": "exact"}),
    ],
)
def test_zero_gate_is_strict_mono_bypass(factory, extra):
    model = factory()
    model.eval()
    value = stereo_input()
    geometry = exact_geometry(value)
    with torch.no_grad():
        output, debug = model(
            value,
            geometry,
            gate_override=0.0,
            return_debug=True,
            **extra,
        )
    assert torch.equal(output, debug["mono"])


@pytest.mark.parametrize(
    ("factory", "extra"),
    [
        (DecisionRoutingStereoOIDN, {}),
        (StereoAdapterOIDN, {}),
        (CenteredFeatureStereoOIDN, {"route_mode": "exact"}),
    ],
)
def test_untrained_cross_branch_is_exactly_mono(factory, extra):
    model = factory().eval()
    value = stereo_input()
    with torch.no_grad():
        output, debug = model(
            value, exact_geometry(value), return_debug=True, **extra
        )
    assert torch.count_nonzero(debug["gate"]) == 0
    assert torch.equal(output, debug["mono"])
    if isinstance(model, DecisionRoutingStereoOIDN):
        assert torch.count_nonzero(debug["target_experts"]) == 0


@pytest.mark.parametrize(
    ("factory", "extra"),
    [
        (StereoAdapterOIDN, {}),
        (CenteredFeatureStereoOIDN, {"route_mode": "exact"}),
    ],
)
def test_strict_mono_rezero_strength_still_receives_gradient(factory, extra):
    torch.manual_seed(23)
    model = factory()
    value = stereo_input()
    output = model(value, exact_geometry(value), **extra)
    output.square().mean().backward()
    strength_gradients = [
        parameter.grad
        for name, parameter in model.named_parameters()
        if name.endswith("stereo_strength")
    ]
    assert strength_gradients
    assert all(gradient is not None for gradient in strength_gradients)
    assert all(torch.isfinite(gradient) for gradient in strength_gradients)
    assert all(torch.count_nonzero(gradient) > 0 for gradient in strength_gradients)


@pytest.mark.parametrize(
    ("factory", "extra"),
    [
        (DecisionRoutingStereoOIDN, {}),
        (StereoAdapterOIDN, {}),
        (CenteredFeatureStereoOIDN, {"route_mode": "exact"}),
    ],
)
def test_renderer_risk_veto_cannot_be_overridden(factory, extra):
    model = factory().eval()
    value = stereo_input()
    geometry = exact_geometry(value)
    geometry.risk_mask = torch.ones_like(geometry.target_to_source_mask)
    with torch.no_grad():
        output, debug = model(
            value,
            geometry,
            gate_override=1.0,
            return_debug=True,
            **extra,
        )
    assert torch.count_nonzero(debug["gate"]) == 0
    assert torch.count_nonzero(debug["valid_mask"]) == 0
    assert torch.equal(output, debug["mono"])


def test_decision_path_never_reads_source_eye_experts():
    generator = torch.Generator().manual_seed(13)
    base = torch.randn(1, 2, 3, 4, 4, generator=generator)
    experts = torch.randn(
        1, 2, 4, 3, 4, 4, generator=generator, requires_grad=True
    )
    native_route = torch.softmax(
        torch.randn(1, 2, 4, 4, 4, generator=generator), dim=2
    )
    transferred_route = native_route.flip(1)
    gate = torch.ones(1, 2, 1, 4, 4)
    valid = torch.ones_like(gate)

    output, _, _ = compose_target_only(
        base, experts, native_route, transferred_route, gate, valid
    )
    altered = experts.detach().clone()
    altered[:, 1] += 100_000.0
    altered_output, _, _ = compose_target_only(
        base, altered, native_route, transferred_route, gate, valid
    )
    # Target eye zero is unchanged when only source-eye expert RGB is altered.
    assert torch.equal(output[:, 0], altered_output[:, 0])

    output[:, 0].sum().backward()
    assert experts.grad is not None
    assert torch.count_nonzero(experts.grad[:, 1]) == 0
    assert torch.count_nonzero(experts.grad[:, 0]) > 0


def test_adapter_warps_the_immutable_pre_adapter_snapshot():
    model = StereoAdapterOIDN().eval()
    value = stereo_input()
    geometry = exact_geometry(value)
    with torch.no_grad():
        _, debug = model(value, geometry, return_debug=True)
    assert debug["pre_adapter"].shape[2] == 48
    assert model.source_projection.kernel_size == (1, 1)
    torch.testing.assert_close(
        debug["projected_source"], debug["pre_adapter"], atol=0, rtol=0
    )
    torch.testing.assert_close(
        debug["warped_pre_adapter"],
        debug["projected_source"].flip(1),
        atol=2.0e-6,
        rtol=2.0e-6,
    )
    assert debug["warped_pre_adapter"].data_ptr() != debug["adapter_feature"].data_ptr()


def test_centered_depth_splat_selects_nearest_surface():
    # Both eyes land on the same centered pixel. Eye one is nearer and must win.
    values = torch.tensor([2.0, 7.0]).reshape(1, 2, 1, 1, 1)
    grid = torch.zeros(1, 2, 1, 1, 2)
    depth = torch.tensor([4.0, 1.0]).reshape(1, 2, 1, 1, 1)
    output, valid = depth_aware_splat(values, grid, depth)
    assert output.shape == (1, 1, 1, 1)
    assert valid.item() == 1.0
    assert output.item() == pytest.approx(7.0)


def test_pu_and_stereo_losses_are_finite_and_differentiable():
    prediction = stereo_input()[:, :, :3].clone().requires_grad_(True)
    reference = prediction.detach() * 0.9
    geometry = exact_geometry(prediction)
    reconstruction = pu_reconstruction_loss(
        prediction.flatten(0, 1), reference.flatten(0, 1)
    )
    residual = residual_binocular_consistency_loss(
        prediction, reference, geometry
    )
    objective = StereoObjective()
    components = objective(prediction, reference, geometry=geometry)
    loss = reconstruction + residual + components["total"]
    assert torch.isfinite(loss)
    loss.backward()
    assert prediction.grad is not None
    assert torch.isfinite(prediction.grad).all()


def test_pu2_matches_oidn_v251_reference_constants():
    # Values generated directly from OIDN v2.5.1 training/color.py in float64.
    samples = torch.tensor(
        [0.0, 1.57945760e-6, 0.0322087631, 1.0, 100.0, 65_504.0],
        dtype=torch.float64,
    )
    expected = torch.tensor(
        [
            0.0,
            0.0007117806814824982,
            0.11832876305086137,
            0.31891052325900077,
            0.6015188617131052,
            1.0,
        ],
        dtype=torch.float64,
    )
    torch.testing.assert_close(
        pu_encode(samples), expected, atol=2.0e-12, rtol=2.0e-12
    )
    torch.testing.assert_close(
        pu_decode(expected), samples, atol=2.0e-8, rtol=2.0e-8
    )
