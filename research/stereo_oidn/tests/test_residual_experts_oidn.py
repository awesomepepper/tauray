from __future__ import annotations

import pytest
import torch

from stereo_oidn import is_single_view_model, model_components
from stereo_oidn.geometry import GeometryBundle
from stereo_oidn.models import DecisionRoutingStereoOIDN, ResidualExpertsOIDN
from stereo_oidn.train import (
    DEFAULT_INPUT_CONTRACT,
    _loss_components,
    _objective,
    build_model,
    forward_model,
    normalize_model_features,
    training_geometry_fields,
)


torch.set_num_threads(1)


def test_residual_experts_model_identity_and_parameter_contract() -> None:
    model, config = build_model("residual-experts-oidn")
    assert isinstance(model, ResidualExpertsOIDN)
    assert model.display_name == "Residual Experts OIDN"
    assert config["display_name"] == "Residual Experts OIDN"
    assert config["view_contract"] == "single-view"
    assert config["native_input"] == "[B,9,H,W]"
    assert config["native_output"] == "[B,3,H,W]"
    assert config["expert_scales"] == [1, 2, 4]
    assert is_single_view_model("residual-experts-oidn")
    assert model_components("residual-experts-oidn") == frozenset()
    assert training_geometry_fields("residual-experts-oidn") == frozenset()

    added_parameters = sum(
        parameter.numel()
        for module in (model.experts, model.router)
        for parameter in module.parameters()
    )
    added_state = [
        name for name in model.state_dict() if not name.startswith("mono.")
    ]
    assert added_parameters == 53_485
    assert len(added_state) == 16


def test_native_forward_formula_shapes_finite_values_and_backward() -> None:
    torch.manual_seed(3)
    model = ResidualExpertsOIDN()
    value = torch.rand(2, 9, 16, 32, requires_grad=True)
    output, debug = model(value, return_debug=True)

    assert output.shape == (2, 3, 16, 32)
    assert debug["base"].shape == output.shape
    assert debug["residuals"].shape == (2, 4, 3, 16, 32)
    assert debug["expert_candidates"].shape == (2, 4, 3, 16, 32)
    assert debug["route"].shape == (2, 4, 16, 32)
    assert torch.isfinite(output).all()
    assert torch.allclose(
        debug["route"].sum(dim=1), torch.ones_like(debug["route"][:, 0])
    )
    assert torch.count_nonzero(debug["residuals"][:, 0]) == 0

    expected = debug["base"] + (
        debug["route"].unsqueeze(2) * debug["residuals"]
    ).sum(dim=1)
    assert torch.equal(output, expected)
    output.square().mean().backward()
    assert value.grad is not None and torch.isfinite(value.grad).all()
    assert model.experts.full_head[-1].weight.grad is not None


def test_zero_initialized_experts_are_exact_oidn_fallback() -> None:
    torch.manual_seed(5)
    model = ResidualExpertsOIDN().eval()
    value = torch.rand(1, 9, 16, 16)
    with torch.no_grad():
        expected = model.mono(value)
        actual, debug = model(value, return_debug=True)
    assert torch.equal(actual, expected)
    assert torch.count_nonzero(debug["residuals"]) == 0


def test_single_view_network_is_the_decision_native_branch_without_stereo_shell() -> None:
    torch.manual_seed(6)
    model = ResidualExpertsOIDN().eval()
    decision = DecisionRoutingStereoOIDN().eval()
    decision.mono.load_state_dict(model.mono.state_dict(), strict=True)
    decision.experts.load_state_dict(model.experts.state_dict(), strict=True)
    decision.router.load_state_dict(model.router.state_dict(), strict=True)
    for head in (
        model.experts.full_head,
        model.experts.half_head,
        model.experts.quarter_head,
    ):
        torch.nn.init.normal_(head[-1].weight, std=0.01)
    decision.experts.load_state_dict(model.experts.state_dict(), strict=True)

    value = torch.rand(1, 9, 16, 16)
    with torch.no_grad():
        expected = model(value)
        stereo = decision(
            value[:, None].repeat(1, 2, 1, 1, 1),
            geometry=None,
            cross_eye_modes={"decision": "target-only"},
        )
    assert torch.allclose(stereo[:, 0], expected, rtol=1.0e-5, atol=1.0e-7)


def test_core_rejects_stereo_or_rgb_only_inputs() -> None:
    model = ResidualExpertsOIDN()
    with pytest.raises(ValueError, match=r"\[B,9,H,W\]"):
        model(torch.zeros(1, 2, 9, 16, 16))
    with pytest.raises(ValueError, match=r"\[B,9,H,W\]"):
        model(torch.zeros(1, 3, 16, 16))


def test_public_forward_supports_one_view_odd_sizes_and_independent_pair_batches() -> None:
    torch.manual_seed(7)
    model = ResidualExpertsOIDN().eval()
    target = torch.rand(1, 9, 17, 19)
    source_a = torch.rand_like(target)
    source_b = torch.rand_like(target)

    with torch.no_grad():
        direct = forward_model(
            model, "residual-experts-oidn", target, None
        )
        pair_a = forward_model(
            model,
            "residual-experts-oidn",
            torch.stack((target, source_a), dim=1),
            GeometryBundle(),
        )
        pair_b = forward_model(
            model,
            "residual-experts-oidn",
            torch.stack((target, source_b), dim=1),
            GeometryBundle(),
        )

    assert direct.shape == (1, 3, 17, 19)
    assert pair_a.shape == (1, 2, 3, 17, 19)
    assert torch.allclose(pair_a[:, 0], direct, rtol=1.0e-5, atol=1.0e-7)
    assert torch.allclose(pair_b[:, 0], direct, rtol=1.0e-5, atol=1.0e-7)
    assert torch.equal(pair_a[:, 0], pair_b[:, 0])


def test_four_dimensional_feature_normalization_matches_stereo_view() -> None:
    torch.manual_seed(11)
    color = torch.rand(2, 3, 16, 16)
    albedo = torch.rand_like(color)
    normal = torch.rand_like(color) * 2.0 - 1.0
    mono = normalize_model_features(
        color, albedo, normal, DEFAULT_INPUT_CONTRACT
    )
    stereo = normalize_model_features(
        color[:, None].repeat(1, 2, 1, 1, 1),
        albedo[:, None].repeat(1, 2, 1, 1, 1),
        normal[:, None].repeat(1, 2, 1, 1, 1),
        DEFAULT_INPUT_CONTRACT,
    )
    assert mono.shape == (2, 9, 16, 16)
    assert torch.equal(mono, stereo[:, 0])


def test_training_objective_has_no_stereo_terms() -> None:
    torch.manual_seed(13)
    model = ResidualExpertsOIDN()
    value = torch.rand(1, 2, 9, 16, 16)
    target = torch.rand(1, 2, 3, 16, 16)
    objective = _objective(
        {
            "loss_weights": {
                "residual_consistency": 1.0,
                "swap": 1.0,
                "fallback": 1.0,
                "gate": 1.0,
            }
        }
    )
    _, losses = _loss_components(
        objective,
        model,
        "residual-experts-oidn",
        value,
        target,
        GeometryBundle(),
        swap_training=True,
        input_contract=DEFAULT_INPUT_CONTRACT,
    )
    assert torch.equal(losses["total"], losses["reconstruction"])
    for name in ("residual_consistency", "swap", "fallback", "gate"):
        assert losses[name].item() == 0.0
