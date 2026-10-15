from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from stereo_oidn import (
    CENTERED_TRUNK_MODEL_IDS,
    COMBINATION_MODEL_IDS,
    EXACT_COMBINATION_MODEL_IDS,
    FORMAL_MODEL_IDS,
    MODEL_IDS,
    centered_trunk_split_scale,
)
from stereo_oidn.geometry import (
    GeometryBundle,
    get_geometry_field,
    materialize_geometry_pyramid,
)
from stereo_oidn.io import PipelineError, sha256_json
from stereo_oidn.models import (
    CompactH4H2CenteredTrunkStereoOIDN,
    CenteredTrunkStereoOIDN,
    H4H2CenteredTrunkStereoOIDN,
    OIDNBalancedUNet,
)
from stereo_oidn.oidn_weights import OFFICIAL_TENSOR_SPECS
from stereo_oidn.train import (
    build_model,
    forward_model,
    resolve_checkpoint_model_id,
    validate_checkpoint_model_config,
)
from stereo_oidn.transfers import depth_aware_splat


torch.set_num_threads(1)


def _stereo_input(
    batch: int = 1, height: int = 32, width: int = 32
) -> torch.Tensor:
    generator = torch.Generator().manual_seed(811)
    return torch.rand(batch, 2, 9, height, width, generator=generator)


def _identity_geometry(value: torch.Tensor) -> GeometryBundle:
    return materialize_geometry_pyramid(
        GeometryBundle.identity(
            value.shape[0],
            value.shape[-2],
            value.shape[-1],
            device=value.device,
            dtype=value.dtype,
        )
    )


def _reference_balanced_forward(
    model: OIDNBalancedUNet, value: torch.Tensor
) -> torch.Tensor:
    relu = lambda tensor: F.relu(tensor, inplace=False)
    pool = lambda tensor: F.max_pool2d(tensor, 2, 2)
    up = lambda tensor: F.interpolate(tensor, scale_factor=2, mode="nearest")

    enc0 = relu(model.enc_conv0(value))
    enc1 = relu(model.enc_conv1(enc0))
    pool1 = pool(enc1)
    enc2 = relu(model.enc_conv2(pool1))
    pool2 = pool(enc2)
    h4_encoder = relu(model.enc_conv3(pool2))
    h8_encoder = pool(h4_encoder)
    enc4 = relu(model.enc_conv4(h8_encoder))
    h16 = relu(model.enc_conv5b(relu(model.enc_conv5a(pool(enc4)))))

    h8 = relu(model.dec_conv4a(torch.cat((up(h16), h8_encoder), dim=1)))
    h8 = relu(model.dec_conv4b(h8))
    h4 = relu(model.dec_conv3a(torch.cat((up(h8), pool2), dim=1)))
    h4 = relu(model.dec_conv3b(h4))
    h2 = relu(model.dec_conv2a(torch.cat((up(h4), pool1), dim=1)))
    h2 = relu(model.dec_conv2b(h2))
    h1 = relu(model.dec_conv1a(torch.cat((up(h2), value), dim=1)))
    h1 = relu(model.dec_conv1b(h1))
    return model.dec_conv0(h1)


def test_balanced_unet_stage_split_preserves_state_and_forward() -> None:
    torch.manual_seed(823)
    model = OIDNBalancedUNet().eval()
    value = _stereo_input(batch=2)[:, 0]

    assert tuple(model.state_dict()) == tuple(OFFICIAL_TENSOR_SPECS)
    with torch.no_grad():
        expected = _reference_balanced_forward(model, value)
        actual = model(value)
    assert torch.equal(actual, expected)


@pytest.mark.parametrize(
    ("split_scale", "eye_layers", "center_layers", "tail_layers"),
    (
        (
            4,
            ("enc_conv0", "enc_conv1", "enc_conv2"),
            (
                "enc_conv3",
                "enc_conv4",
                "enc_conv5a",
                "enc_conv5b",
                "dec_conv4a",
                "dec_conv4b",
                "dec_conv3a",
                "dec_conv3b",
            ),
            ("dec_conv2a", "dec_conv2b", "dec_conv1a", "dec_conv1b", "dec_conv0"),
        ),
        (
            2,
            ("enc_conv0", "enc_conv1"),
            (
                "enc_conv2",
                "enc_conv3",
                "enc_conv4",
                "enc_conv5a",
                "enc_conv5b",
                "dec_conv4a",
                "dec_conv4b",
                "dec_conv3a",
                "dec_conv3b",
                "dec_conv2a",
                "dec_conv2b",
            ),
            ("dec_conv1a", "dec_conv1b", "dec_conv0"),
        ),
    ),
)
def test_centered_trunk_default_batch_topology(
    split_scale: int,
    eye_layers: tuple[str, ...],
    center_layers: tuple[str, ...],
    tail_layers: tuple[str, ...],
) -> None:
    batch = 2
    value = _stereo_input(batch=batch)
    geometry = _identity_geometry(value)
    model = CenteredTrunkStereoOIDN(split_scale).eval()
    calls: dict[str, list[int]] = {name: [] for name, _ in model.mono.named_children()}
    handles = []

    for name, layer in model.mono.named_children():
        handles.append(
            layer.register_forward_hook(
                lambda _module, arguments, _output, selected=name: calls[selected].append(
                    int(arguments[0].shape[0])
                )
            )
        )
    try:
        with torch.no_grad():
            output = model(value, geometry)
    finally:
        for handle in handles:
            handle.remove()

    assert output.shape == (batch, 2, 3, 32, 32)
    for name in eye_layers:
        assert calls[name] == [2 * batch], name
    for name in center_layers:
        assert calls[name] == [batch], name
    for name in tail_layers:
        assert calls[name] == [2 * batch], name


@pytest.mark.parametrize("split_scale", (2, 4))
def test_diagnostic_modes_run_one_center_latent_per_target(split_scale: int) -> None:
    batch = 2
    value = _stereo_input(batch=batch)
    geometry = _identity_geometry(value)
    model = CenteredTrunkStereoOIDN(split_scale).eval()
    first_center_layer = model.mono.enc_conv2 if split_scale == 2 else model.mono.enc_conv3
    calls: list[int] = []
    handle = first_center_layer.register_forward_hook(
        lambda _module, arguments, _output: calls.append(int(arguments[0].shape[0]))
    )
    try:
        with torch.no_grad():
            for mode in ("target-only", "source-only"):
                model(
                    value,
                    geometry,
                    cross_eye_modes={"centered": mode},
                )
    finally:
        handle.remove()
    assert calls == [2 * batch, 2 * batch]


@pytest.mark.parametrize("split_scale", (2, 4))
def test_identity_equal_eyes_initialize_to_per_eye_mono(split_scale: int) -> None:
    torch.manual_seed(827 + split_scale)
    value = _stereo_input(batch=2, height=32, width=48)
    value[:, 1] = value[:, 0]
    geometry = _identity_geometry(value)
    model = CenteredTrunkStereoOIDN(split_scale).eval()

    with torch.no_grad():
        output, debug = model(value, geometry, return_debug=True)
        expected = model.forward_mono(value)

    torch.testing.assert_close(output, expected, atol=1.0e-7, rtol=1.0e-6)
    assert torch.count_nonzero(debug["fusion"]["residual"]) == 0
    assert debug["center_entry"].shape[0] == value.shape[0]
    assert debug["split_feature"].shape[1] == 2
    assert debug["split_feature"].shape[2] == (32 if split_scale == 2 else 48)
    assert debug["center_feature"].shape[1] == (64 if split_scale == 2 else 96)
    assert torch.all(debug["gate_split"] > 0.999)


def test_geometry_pyramid_materializes_h2_for_odd_sizes() -> None:
    geometry = GeometryBundle.identity(1, 17, 19)
    geometry.eye_to_center_splat_mask[..., -1, -1] = 0
    geometry.risk_mask[..., 0, 0] = 1
    pyramid = materialize_geometry_pyramid(geometry)

    for name in (
        "eye_to_center_splat",
        "eye_to_center_splat_mask",
        "center_to_eye_grid",
        "center_to_eye_mask",
        "depth",
        "stereo_safe_mask",
        "risk_mask",
    ):
        value = get_geometry_field(pyramid, name, scale=2)
        assert value is not None
        expected = (9, 10, 2) if value.shape[-1] == 2 and name.endswith(("grid", "splat")) else (9, 10)
        if len(expected) == 3:
            assert value.shape[2:] == expected
        else:
            assert value.shape[-2:] == expected
    assert get_geometry_field(
        pyramid, "eye_to_center_splat_mask", scale=2
    )[..., -1, -1].eq(0).all()
    assert get_geometry_field(
        pyramid, "risk_mask", scale=2
    )[..., 0, 0].eq(1).all()


@pytest.mark.parametrize("model_id", CENTERED_TRUNK_MODEL_IDS)
def test_centered_trunk_public_forward_pads_and_crops_odd_sizes(
    model_id: str,
) -> None:
    value = _stereo_input(height=17, width=19)
    geometry = GeometryBundle.identity(1, 17, 19)
    model, _ = build_model(model_id)
    model.eval()

    with torch.no_grad():
        output, debug = forward_model(
            model,
            model_id,
            value,
            geometry,
            return_debug=True,
        )
    assert output.shape == (1, 2, 3, 17, 19)
    assert debug["local"].shape == output.shape
    assert debug["gate"].shape == (1, 2, 1, 17, 19)
    assert torch.isfinite(output).all()


def test_splat_support_is_post_z_winner_and_default_api_is_unchanged() -> None:
    values = torch.tensor((2.0, 7.0)).reshape(1, 2, 1, 1, 1)
    grid = torch.zeros(1, 2, 1, 1, 2)
    depth = torch.tensor((4.0, 1.0)).reshape(1, 2, 1, 1, 1)
    mask = torch.tensor((0.25, 0.5)).reshape(1, 2, 1, 1, 1)

    historical = depth_aware_splat(values, grid, depth, mask)
    output, valid, support = depth_aware_splat(
        values, grid, depth, mask, return_support=True
    )
    assert len(historical) == 2
    assert torch.equal(historical[0], output)
    assert torch.equal(historical[1], valid)
    assert output.item() == pytest.approx(7.0)
    assert valid.item() == 1.0
    assert support.item() == pytest.approx(0.5)


@pytest.mark.parametrize("split_scale", (2, 4))
def test_soft_source_support_keeps_valid_center_route_fully_open(
    split_scale: int,
) -> None:
    value = _stereo_input()
    geometry = GeometryBundle.identity(1, 32, 32)
    geometry.eye_to_center_splat_mask.fill_(0.25)
    geometry = materialize_geometry_pyramid(geometry)
    model = CenteredTrunkStereoOIDN(split_scale).eval()

    with torch.no_grad():
        _, debug = model(value, geometry, return_debug=True)
    torch.testing.assert_close(
        debug["route_support"],
        torch.full_like(debug["route_support"], 0.25),
        atol=1.0e-6,
        rtol=0.0,
    )
    assert torch.equal(debug["gate_split"], torch.ones_like(debug["gate_split"]))


@pytest.mark.parametrize("split_scale", (2, 4))
def test_source_importance_cannot_exceed_renderer_allow_product(
    split_scale: int,
) -> None:
    value = _stereo_input()
    geometry = GeometryBundle.identity(1, 32, 32)
    geometry.eye_to_center_splat_mask.fill_(0.5)
    geometry.stereo_safe_mask.fill_(0.8)
    geometry.risk_mask.fill_(0.25)
    geometry = materialize_geometry_pyramid(geometry)
    model = CenteredTrunkStereoOIDN(split_scale).eval()

    with torch.no_grad():
        _, debug = model(value, geometry, return_debug=True)
    expected = torch.full_like(
        debug["route"]["source_mask"], 0.5 * 0.8 * 0.75
    )
    torch.testing.assert_close(
        debug["route"]["source_mask"], expected, atol=1.0e-6, rtol=0.0
    )
    assert torch.all(debug["fusion"]["weights"] <= debug["route_support"])


@pytest.mark.parametrize("split_scale", (2, 4))
@pytest.mark.parametrize("veto", ("splat", "return", "risk", "unsafe"))
def test_hard_veto_uses_strict_local_fallback(
    split_scale: int, veto: str
) -> None:
    value = _stereo_input()
    geometry = GeometryBundle.identity(1, 32, 32)
    if veto == "splat":
        geometry.eye_to_center_splat_mask.zero_()
    elif veto == "return":
        geometry.center_to_eye_mask.zero_()
    elif veto == "risk":
        geometry.risk_mask.fill_(1.0)
    else:
        geometry.stereo_safe_mask.zero_()
    geometry = materialize_geometry_pyramid(geometry)
    model = CenteredTrunkStereoOIDN(split_scale).eval()

    with torch.no_grad():
        output, debug = model(
            value,
            geometry,
            gate_override=1.0,
            return_debug=True,
    )
    assert torch.count_nonzero(debug["gate"]) == 0
    assert torch.count_nonzero(debug["valid_mask"]) == 0
    if veto != "return":
        assert torch.count_nonzero(debug["route"]["source_mask"]) == 0
    assert torch.equal(output, debug["local"])


def _activate_stereo_parameters(model: CenteredTrunkStereoOIDN) -> None:
    generator = torch.Generator().manual_seed(839)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.startswith(("center_fusion.", "return_blend.")):
                parameter.normal_(mean=0.0, std=0.02, generator=generator)
        model.return_blend.suppression_strength.fill_(0.35)


@pytest.mark.parametrize("split_scale", (2, 4))
def test_centered_trunk_is_eye_swap_equivariant(split_scale: int) -> None:
    model = CenteredTrunkStereoOIDN(split_scale).eval()
    _activate_stereo_parameters(model)
    value = _stereo_input()
    geometry = _identity_geometry(value)

    with torch.no_grad():
        output = model(value, geometry)
        swapped = model(value.flip(1), geometry.swapped())
    torch.testing.assert_close(swapped, output.flip(1), atol=2.0e-6, rtol=2.0e-6)


@pytest.mark.parametrize("split_scale", (2, 4))
def test_target_only_is_source_eye_invariant_and_source_only_routes_other_eye(
    split_scale: int,
) -> None:
    model = CenteredTrunkStereoOIDN(split_scale).eval()
    _activate_stereo_parameters(model)
    value = _stereo_input()
    geometry = _identity_geometry(value)

    with torch.no_grad():
        target_output, target_debug = model(
            value,
            geometry,
            gate_override=1.0,
            cross_eye_modes={"centered": "target-only"},
            return_debug=True,
        )
        altered = value.clone()
        altered[:, 1].mul_(19.0).add_(3.0)
        altered_output, altered_debug = model(
            altered,
            geometry,
            gate_override=1.0,
            cross_eye_modes={"centered": "target-only"},
            return_debug=True,
        )
        _, source_debug = model(
            value,
            geometry,
            gate_override=1.0,
            cross_eye_modes={"centered": "source-only"},
            return_debug=True,
        )

    assert torch.equal(altered_output[:, 0], target_output[:, 0])
    assert torch.equal(
        altered_debug["center_feature"][:, 0],
        target_debug["center_feature"][:, 0],
    )
    torch.testing.assert_close(
        source_debug["center_feature"][:, 0],
        target_debug["center_feature"][:, 1],
        atol=2.0e-6,
        rtol=2.0e-6,
    )


@pytest.mark.parametrize("split_scale", (2, 4))
def test_centered_trunk_and_local_fallback_have_finite_gradients(
    split_scale: int,
) -> None:
    torch.manual_seed(853 + split_scale)
    model = CenteredTrunkStereoOIDN(split_scale)
    value = _stereo_input().requires_grad_(True)
    geometry = _identity_geometry(value)
    output, debug = model(value, geometry, return_debug=True)
    loss = output.square().mean() + 0.1 * debug["local"].square().mean()
    loss.backward()

    assert value.grad is not None and torch.isfinite(value.grad).all()
    for prefix in ("mono.", "center_fusion.", "return_blend.local_projection."):
        gradients = [
            parameter.grad
            for name, parameter in model.named_parameters()
            if name.startswith(prefix) and parameter.grad is not None
        ]
        assert gradients, prefix
        assert all(torch.isfinite(gradient).all() for gradient in gradients)
        assert any(torch.count_nonzero(gradient) for gradient in gradients)
    strength = model.return_blend.suppression_strength.grad
    assert strength is not None and torch.isfinite(strength)


def test_centered_trunk_registry_and_checkpoint_identity_are_isolated() -> None:
    assert FORMAL_MODEL_IDS[-1] == "centered-trunk-h4-splat"
    assert "centered-trunk-h2-splat" not in FORMAL_MODEL_IDS
    assert all(model_id.endswith("-splat") for model_id in CENTERED_TRUNK_MODEL_IDS)
    assert not any("centered-trunk" in model_id for model_id in COMBINATION_MODEL_IDS)
    assert not any(
        "centered-trunk" in model_id for model_id in EXACT_COMBINATION_MODEL_IDS
    )

    models = {}
    for model_id, split_scale in (
        ("centered-trunk-h4-splat", 4),
        ("centered-trunk-h2-splat", 2),
    ):
        model, config = build_model(model_id)
        models[model_id] = model
        assert isinstance(model, CenteredTrunkStereoOIDN)
        assert len(
            [name for name in model.state_dict() if not name.startswith("mono.")]
        ) == 17
        assert centered_trunk_split_scale(model_id) == split_scale
        assert config["architecture"] == "centered-trunk-v1"
        assert config["split_scale"] == split_scale
        assert config["routing_scales"] == [split_scale]
        assert config["center_trunk_scales"] == (
            [2, 4, 8, 16] if split_scale == 2 else [4, 8, 16]
        )
        assert config["local_skip_scales"] == ([1] if split_scale == 2 else [1, 2])

    with pytest.raises(RuntimeError):
        models["centered-trunk-h4-splat"].load_state_dict(
            models["centered-trunk-h2-splat"].state_dict(), strict=True
        )
    with pytest.raises(RuntimeError):
        models["centered-trunk-h4-splat"].load_state_dict(
            build_model("centered-h8-h16-splat")[0].state_dict(), strict=True
        )
    for recorded in (
        "centered-trunk-h2-splat",
        "centered-h8-h16-splat",
    ):
        with pytest.raises(PipelineError, match="model_id mismatch"):
            resolve_checkpoint_model_id(
                "centered-trunk-h4-splat",
                {"model_id": recorded},
                operation="resume",
            )


def test_h4_h2_compact_topology_and_checkpoint_identity() -> None:
    model_id = "centered-trunk-h4-h2-compact-splat"
    model, config = build_model(model_id)
    assert isinstance(model, CompactH4H2CenteredTrunkStereoOIDN)
    assert model.transfer_channels == 16
    assert centered_trunk_split_scale(model_id) == 2
    assert config == {
        "model_id": model_id,
        "route_mode": "splat",
        "architecture": "centered-trunk-h4-h2-compact-v1",
        "split_scale": 2,
        "centering_scale": 4,
        "branching_scale": 2,
        "routing_scales": [4],
        "center_trunk_scales": [2, 4, 8, 16],
        "local_skip_scales": [1, 2],
        "transfer_scale": 2,
        "transfer_channels": 16,
        "transfer": "center-h2-compact-latent",
        "fallback": "shared-pool1-plus-compact-1x1",
        "gate": "h4-rezero-suppressor-nearest-h2-geometry-veto",
    }
    stereo_state = {
        name: tensor
        for name, tensor in model.state_dict().items()
        if not name.startswith("mono.")
    }
    assert len(stereo_state) == 17
    assert sum(tensor.numel() for tensor in stereo_state.values()) == 84_635
    with pytest.raises(RuntimeError):
        model.load_state_dict(
            build_model("centered-trunk-h2-splat")[0].state_dict(), strict=True
        )


def test_h4_h2_uncompressed_topology_has_no_projection_bottleneck() -> None:
    model_id = "centered-trunk-h4-h2-splat"
    model, config = build_model(model_id)
    assert isinstance(model, H4H2CenteredTrunkStereoOIDN)
    assert not isinstance(model, CompactH4H2CenteredTrunkStereoOIDN)
    assert isinstance(model.transfer_compress, torch.nn.Identity)
    assert model.transfer_channels == 64
    assert model.transfer_compressed is False
    assert config["architecture"] == "centered-trunk-h4-h2-v1"
    assert config["transfer_channels"] == 64
    assert config["transfer_compressed"] is False

    stereo_state = {
        name: tensor
        for name, tensor in model.state_dict().items()
        if not name.startswith("mono.")
    }
    assert len(stereo_state) == 15
    assert sum(tensor.numel() for tensor in stereo_state.values()) == 86_667
    compact, _ = build_model("centered-trunk-h4-h2-compact-splat")
    with pytest.raises(RuntimeError):
        model.load_state_dict(compact.state_dict(), strict=True)

    value = _stereo_input(batch=1, height=32, width=48)
    with torch.no_grad():
        output, debug = model(
            value, _identity_geometry(value), return_debug=True
        )
    assert output.shape == (1, 2, 3, 32, 48)
    assert debug["path"] == "centered-trunk-h4-h2"
    assert debug["center_feature"].shape == (1, 64, 16, 24)
    assert debug["center_transfer"].shape == (1, 64, 16, 24)
    assert "compact_center_latent" not in debug
    assert debug["returned_center"].shape == (1, 2, 64, 16, 24)


def test_h4_h2_compact_routes_at_h4_and_branches_at_h2() -> None:
    batch = 2
    value = _stereo_input(batch=batch, height=32, width=48)
    geometry = _identity_geometry(value)
    model = CompactH4H2CenteredTrunkStereoOIDN().eval()

    with torch.no_grad():
        output, debug = model(value, geometry, return_debug=True)

    assert output.shape == (batch, 2, 3, 32, 48)
    assert debug["split_feature"].shape == (batch, 2, 48, 8, 12)
    assert debug["routed_eyes"].shape == (batch, 2, 48, 8, 12)
    assert debug["center_h4"].shape == (batch, 96, 8, 12)
    assert debug["center_feature"].shape == (batch, 64, 16, 24)
    assert debug["compact_center_latent"].shape == (batch, 16, 16, 24)
    assert debug["returned_center"].shape == (batch, 2, 16, 16, 24)
    assert debug["gate_h4"].shape == (batch, 2, 1, 8, 12)
    assert debug["gate_split"].shape == (batch, 2, 1, 16, 24)
    assert torch.all(debug["gate_h4"] > 0.999)


def test_h4_h2_compact_is_swap_equivariant_and_hard_vetoed() -> None:
    torch.manual_seed(859)
    model = CompactH4H2CenteredTrunkStereoOIDN().eval()
    value = _stereo_input(height=32, width=48)
    geometry = _identity_geometry(value)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if not name.startswith("mono."):
                parameter.normal_(mean=0.0, std=0.02)
        model.transfer_gate.suppression_strength.fill_(0.35)
        output = model(value, geometry)
        swapped = model(value.flip(1), geometry.swapped())
    torch.testing.assert_close(swapped, output.flip(1), atol=2.0e-6, rtol=2.0e-6)

    invalid = GeometryBundle.invalid(1, 32, 48)
    invalid = materialize_geometry_pyramid(invalid)
    with torch.no_grad():
        output, debug = model(
            value, invalid, gate_override=1.0, return_debug=True
        )
    assert torch.count_nonzero(debug["gate"]) == 0
    assert torch.count_nonzero(debug["valid_mask"]) == 0
    assert torch.equal(output, debug["local"])


def test_h4_h2_compact_target_only_is_source_invariant_and_has_gradients() -> None:
    torch.manual_seed(863)
    model = CompactH4H2CenteredTrunkStereoOIDN()
    with torch.no_grad():
        model.transfer_gate.suppression_strength.fill_(0.35)
    value = _stereo_input(height=32, width=48).requires_grad_(True)
    geometry = _identity_geometry(value)
    output, debug = model(
        value,
        geometry,
        gate_override=1.0,
        cross_eye_modes={"centered": "target-only"},
        return_debug=True,
    )
    altered = value.detach().clone()
    altered[:, 1].mul_(17.0).add_(2.0)
    altered_output = model(
        altered,
        geometry,
        gate_override=1.0,
        cross_eye_modes={"centered": "target-only"},
    )
    torch.testing.assert_close(
        altered_output[:, 0], output.detach()[:, 0], atol=2.0e-6, rtol=2.0e-6
    )
    gradient_output, gradient_debug = model(
        value,
        geometry,
        cross_eye_modes={"centered": "target-only"},
        return_debug=True,
    )
    (
        gradient_output.square().mean()
        + 0.1 * gradient_debug["local"].square().mean()
    ).backward()
    assert value.grad is not None and torch.isfinite(value.grad).all()
    for prefix in (
        "center_fusion.",
        "transfer_compress.",
        "transfer_gate.",
        "eye_fusion.",
    ):
        gradients = [
            parameter.grad
            for name, parameter in model.named_parameters()
            if name.startswith(prefix) and parameter.grad is not None
        ]
        assert gradients, prefix
        assert all(torch.isfinite(gradient).all() for gradient in gradients)


def test_h4_h2_transfer_width_is_an_optional_performance_parameter() -> None:
    for channels in (64, 48, 32, 24, 16, 8):
        model = H4H2CenteredTrunkStereoOIDN(transfer_channels=channels)
        assert model.transfer_channels == channels
        assert model.transfer_compressed is (channels < 64)
        expected_type = torch.nn.Identity if channels == 64 else torch.nn.Conv2d
        assert isinstance(model.transfer_compress, expected_type)
    assert CompactH4H2CenteredTrunkStereoOIDN(transfer_channels=48)
    assert CompactH4H2CenteredTrunkStereoOIDN(transfer_channels=63)
    with pytest.raises(ValueError, match=r"\[1,63\]"):
        CompactH4H2CenteredTrunkStereoOIDN(transfer_channels=64)
    with pytest.raises(ValueError, match=r"\[1,64\]"):
        H4H2CenteredTrunkStereoOIDN(transfer_channels=65)


def test_fast_centered_trunk_is_nonformal_and_state_isolated() -> None:
    fast_id = "centered-trunk-h4-fast-splat"
    baseline_id = "centered-trunk-h4-splat"

    assert fast_id in MODEL_IDS
    assert fast_id in CENTERED_TRUNK_MODEL_IDS
    assert fast_id not in FORMAL_MODEL_IDS
    assert centered_trunk_split_scale(fast_id) == 4

    fast_model, _ = build_model(fast_id)
    stereo_state = {
        name: tensor
        for name, tensor in fast_model.state_dict().items()
        if not name.startswith("mono.")
    }
    stereo_parameters = {
        name: parameter
        for name, parameter in fast_model.named_parameters()
        if not name.startswith("mono.")
    }
    assert len(stereo_state) == 17
    assert sum(parameter.numel() for parameter in stereo_parameters.values()) == 157_227

    for destination_id, source_id in (
        (fast_id, baseline_id),
        (baseline_id, fast_id),
    ):
        destination, _ = build_model(destination_id)
        source, _ = build_model(source_id)
        with pytest.raises(RuntimeError):
            destination.load_state_dict(source.state_dict(), strict=True)
        with pytest.raises(PipelineError, match="model_id mismatch"):
            resolve_checkpoint_model_id(
                destination_id,
                {"model_id": source_id},
                operation="resume",
            )


def test_fast_checkpoint_binds_authenticated_architecture_config() -> None:
    fast_id = "centered-trunk-h4-fast-splat"
    _, expected = build_model(fast_id)
    recorded = {**expected, "warm_start": {"source": "test"}}
    metadata = {
        "model_config": recorded,
        "model_config_sha256": sha256_json(recorded),
    }
    validate_checkpoint_model_config(
        fast_id, metadata, expected, operation="evaluation"
    )

    with pytest.raises(PipelineError, match="model_config_sha256"):
        validate_checkpoint_model_config(
            fast_id,
            {"model_config": recorded},
            expected,
            operation="evaluation",
        )
    with pytest.raises(PipelineError, match="architecture configuration"):
        incompatible = {**recorded, "fallback": "different"}
        validate_checkpoint_model_config(
            fast_id,
            {
                "model_config": incompatible,
                "model_config_sha256": sha256_json(incompatible),
            },
            expected,
            operation="evaluation",
        )

    # Existing model families keep accepting pre-hash research checkpoints.
    _, compatible_legacy = build_model("centered-trunk-h4-splat")
    validate_checkpoint_model_config(
        "centered-trunk-h4-splat",
        {},
        compatible_legacy,
        operation="evaluation",
    )
