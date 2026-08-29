from __future__ import annotations

from pathlib import Path
from typing import NoReturn

import pytest
import torch

import stereo_oidn.native_kernels as native_kernels
from stereo_oidn.transfers import (
    depth_aware_splat as torch_depth_aware_splat,
    gather_center_to_eyes as torch_gather_center_to_eyes,
)


def _identity_grid(
    batch: int,
    eyes: int,
    height: int,
    width: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    y = (torch.arange(height, device=device, dtype=dtype) + 0.5) * (
        2.0 / height
    ) - 1.0
    x = (torch.arange(width, device=device, dtype=dtype) + 0.5) * (
        2.0 / width
    ) - 1.0
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    return (
        torch.stack((xx, yy), dim=-1)[None, None]
        .expand(batch, eyes, -1, -1, -1)
        .clone()
    )


def _raise_unexpected_load() -> NoReturn:
    raise AssertionError("CPU/autograd fallback attempted to load native kernels")


def _require_native_extension() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    if not native_kernels.native_kernels_available():
        pytest.skip(
            "optional native kernels could not be built: "
            f"{native_kernels.native_kernels_load_error()}"
        )


def _fp32_routing_splat_reference(
    values: torch.Tensor,
    grid: torch.Tensor,
    depth: torch.Tensor,
    mask: torch.Tensor | None = None,
    *,
    output_size: tuple[int, int] | None = None,
    depth_epsilon: float = 1.0e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reference FP16 activations with deployment-quality FP32 routing."""

    output, valid, support = torch_depth_aware_splat(
        values.float(),
        grid.float(),
        depth.float(),
        None if mask is None else mask.float(),
        output_size=output_size,
        depth_epsilon=depth_epsilon,
        return_support=True,
    )
    return tuple(
        value.to(dtype=values.dtype) for value in (output, valid, support)
    )


def _fp32_routing_gather_reference(
    center: torch.Tensor,
    grid: torch.Tensor,
    mask: torch.Tensor | None = None,
    *,
    eye_size: tuple[int, int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    output, valid = torch_gather_center_to_eyes(
        center.float(),
        grid.float(),
        None if mask is None else mask.float(),
        eye_size=eye_size,
    )
    return output.to(dtype=center.dtype), valid.to(dtype=center.dtype)


def _assert_feature_error_bounded(
    actual: torch.Tensor,
    expected: torch.Tensor,
    *,
    mean: float,
    maximum: float,
) -> None:
    error = (actual.float() - expected.float()).abs()
    assert error.mean().item() <= mean
    assert error.max().item() <= maximum


def test_native_sources_are_packaged_beside_the_python_module() -> None:
    package = Path(native_kernels.__file__).resolve().parent
    sources = native_kernels._native_sources()
    assert all(path.is_file() for path in sources)
    assert all(path.parent == package / "native" for path in sources)


def test_cpu_calls_are_safe_fallbacks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(native_kernels, "_load_native_extension", _raise_unexpected_load)
    values = torch.tensor((2.0, 7.0)).reshape(1, 1, 1, 2)
    grid = torch.zeros(1, 1, 2, 2)
    depth = torch.tensor((4.0, 1.0)).reshape(1, 1, 1, 2)
    mask = torch.tensor((0.25, 0.5)).reshape(1, 1, 1, 2)

    expected = torch_depth_aware_splat(
        values, grid, depth, mask, output_size=(1, 1), return_support=True
    )
    assert not native_kernels.native_depth_aware_splat_eligible(
        values, grid, depth, mask
    )
    actual = native_kernels.depth_aware_splat(
        values, grid, depth, mask, output_size=(1, 1), return_support=True
    )
    for actual_value, expected_value in zip(actual, expected):
        assert torch.equal(actual_value, expected_value)

    center = torch.arange(12, dtype=torch.float32).reshape(1, 3, 2, 2)
    return_grid = _identity_grid(
        1, 2, 2, 2, device=center.device, dtype=center.dtype
    )
    return_mask = torch.ones(1, 2, 1, 2, 2)
    expected_gather = torch_gather_center_to_eyes(
        center, return_grid, return_mask
    )
    assert not native_kernels.native_gather_center_to_eyes_eligible(
        center, return_grid, return_mask
    )
    actual_gather = native_kernels.gather_center_to_eyes(
        center, return_grid, return_mask
    )
    for actual_value, expected_value in zip(actual_gather, expected_gather):
        assert torch.equal(actual_value, expected_value)


def test_autograd_uses_differentiable_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        native_kernels, "_load_native_extension", _raise_unexpected_load
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    values = torch.randn(1, 3, 3, 4, device=device, requires_grad=True)
    grid = _identity_grid(
        1, 1, 3, 4, device=device, dtype=values.dtype
    )[:, 0]
    depth = torch.ones(1, 1, 3, 4, device=device)
    assert not native_kernels.native_depth_aware_splat_eligible(
        values, grid, depth
    )
    output, _ = native_kernels.depth_aware_splat(values, grid, depth)
    output.square().mean().backward()
    assert values.grad is not None and torch.isfinite(values.grad).all()

    center = torch.randn(1, 3, 3, 4, device=device, requires_grad=True)
    return_grid = _identity_grid(
        1, 2, 3, 4, device=device, dtype=center.dtype
    ).requires_grad_(True)
    assert not native_kernels.native_gather_center_to_eyes_eligible(
        center, return_grid
    )
    returned, _ = native_kernels.gather_center_to_eyes(center, return_grid)
    returned.square().mean().backward()
    assert center.grad is not None and torch.isfinite(center.grad).all()
    assert return_grid.grad is not None and torch.isfinite(return_grid.grad).all()


def test_fp16_fallback_preserves_fp32_routing_and_mask_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        native_kernels, "_load_native_extension", _raise_unexpected_load
    )
    values = torch.tensor((2.0, 7.0), dtype=torch.float16).reshape(1, 1, 1, 2)
    grid = torch.zeros(1, 1, 2, 2, dtype=torch.float32)
    depth = torch.tensor((1.0001, 1.0004), dtype=torch.float32).reshape(
        1, 1, 1, 2
    )
    mask = torch.tensor((float("inf"), float("nan"))).reshape_as(depth)
    output, valid, support = native_kernels.depth_aware_splat(
        values,
        grid,
        depth,
        mask,
        output_size=(1, 1),
        return_support=True,
    )
    assert output.dtype == values.dtype and output.item() == pytest.approx(2.0)
    assert valid.dtype == values.dtype and valid.item() == 1.0
    assert support.dtype == values.dtype and support.item() == 1.0

    center = torch.tensor([[[[3.0]]]], dtype=torch.float16, requires_grad=True)
    return_grid = torch.zeros(1, 2, 1, 2, 2, dtype=torch.float32)
    return_mask = torch.tensor(
        (float("inf"), float("nan"), -float("inf"), 0.5),
        dtype=torch.float32,
    ).reshape(1, 2, 1, 1, 2)
    returned, returned_valid = native_kernels.gather_center_to_eyes(
        center, return_grid, return_mask
    )
    expected_valid = torch.tensor(
        ((1.0, 0.0), (0.0, 0.5)), dtype=torch.float16
    ).reshape(1, 2, 1, 1, 2)
    assert returned.dtype == center.dtype
    torch.testing.assert_close(returned_valid, expected_valid)
    torch.testing.assert_close(returned, expected_valid * center[:, None])
    returned.float().sum().backward()
    assert center.grad is not None and torch.isfinite(center.grad).all()


def test_cuda_fp16_fast_path_requires_and_preserves_fp32_routing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_native_extension()
    values = torch.tensor((2.0, 7.0), device="cuda", dtype=torch.float16).reshape(
        1, 1, 1, 2
    )
    grid = torch.zeros(1, 1, 2, 2, device="cuda", dtype=torch.float32)
    depth = torch.tensor(
        (1.0001, 1.0004), device="cuda", dtype=torch.float32
    ).reshape(1, 1, 1, 2)
    mask = torch.ones_like(depth)
    assert native_kernels.native_depth_aware_splat_eligible(
        values, grid, depth, mask
    )
    assert not native_kernels.native_depth_aware_splat_eligible(
        values, grid.half(), depth, mask
    )
    assert not native_kernels.native_depth_aware_splat_eligible(
        values, grid, depth.half(), mask
    )
    assert not native_kernels.native_depth_aware_splat_eligible(
        values, grid, depth, mask.half()
    )

    def fail_splat(*_args: object, **_kwargs: object) -> NoReturn:
        raise AssertionError("eligible CUDA splat used the PyTorch fallback")

    monkeypatch.setattr(native_kernels, "_torch_depth_aware_splat", fail_splat)
    output, valid, support = native_kernels.depth_aware_splat(
        values,
        grid,
        depth,
        mask,
        output_size=(1, 1),
        return_support=True,
    )
    # Casting the two depths to FP16 would collapse them to the same winner.
    assert output.item() == pytest.approx(2.0)
    assert valid.item() == 1.0
    assert support.item() == 1.0

    center = torch.tensor([[[[3.0]]]], device="cuda", dtype=torch.float16)
    return_grid = torch.zeros(
        1, 2, 1, 1, 2, device="cuda", dtype=torch.float32
    )
    return_grid[:, 0, ..., 0] = 1.0001
    return_mask = torch.ones(1, 2, 1, 1, 1, device="cuda")
    assert native_kernels.native_gather_center_to_eyes_eligible(
        center, return_grid, return_mask
    )
    assert not native_kernels.native_gather_center_to_eyes_eligible(
        center, return_grid.half(), return_mask
    )
    assert not native_kernels.native_gather_center_to_eyes_eligible(
        center, return_grid, return_mask.half()
    )

    def fail_gather(*_args: object, **_kwargs: object) -> NoReturn:
        raise AssertionError("eligible CUDA gather used the PyTorch fallback")

    monkeypatch.setattr(native_kernels, "_torch_gather_center_to_eyes", fail_gather)
    returned, returned_valid = native_kernels.gather_center_to_eyes(
        center, return_grid, return_mask
    )
    assert returned[0, 0].item() == 0.0
    assert returned_valid[0, 0].item() == 0.0
    assert returned[0, 1].item() == 3.0
    assert returned_valid[0, 1].item() == 1.0


def test_cuda_masks_clamp_positive_infinity_and_veto_other_nonfinite_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_native_extension()
    values = torch.tensor((2.0, 4.0, 8.0), device="cuda", dtype=torch.float16)
    values = values.reshape(3, 1, 1, 1)
    grid = torch.zeros(3, 1, 1, 2, device="cuda", dtype=torch.float32)
    depth = torch.ones(3, 1, 1, 1, device="cuda", dtype=torch.float32)
    mask = torch.tensor(
        (float("inf"), -float("inf"), float("nan")),
        device="cuda",
        dtype=torch.float32,
    ).reshape_as(depth)

    def fail_splat(*_args: object, **_kwargs: object) -> NoReturn:
        raise AssertionError("eligible CUDA splat used the PyTorch fallback")

    monkeypatch.setattr(native_kernels, "_torch_depth_aware_splat", fail_splat)
    output, valid, support = native_kernels.depth_aware_splat(
        values, grid, depth, mask, output_size=(1, 1), return_support=True
    )
    torch.testing.assert_close(
        output.flatten(), torch.tensor((2.0, 0.0, 0.0), device="cuda").half()
    )
    torch.testing.assert_close(
        valid.flatten(), torch.tensor((1.0, 0.0, 0.0), device="cuda").half()
    )
    torch.testing.assert_close(
        support.flatten(), torch.tensor((1.0, 0.0, 0.0), device="cuda").half()
    )

    center = torch.tensor([[[[6.0]]]], device="cuda", dtype=torch.float16)
    return_grid = torch.zeros(1, 2, 1, 3, 2, device="cuda")
    return_mask = torch.tensor(
        (
            float("inf"),
            -float("inf"),
            float("nan"),
            2.0,
            -1.0,
            0.5,
        ),
        device="cuda",
    ).reshape(1, 2, 1, 1, 3)

    def fail_gather(*_args: object, **_kwargs: object) -> NoReturn:
        raise AssertionError("eligible CUDA gather used the PyTorch fallback")

    monkeypatch.setattr(native_kernels, "_torch_gather_center_to_eyes", fail_gather)
    returned, returned_valid = native_kernels.gather_center_to_eyes(
        center, return_grid, return_mask
    )
    expected_valid = torch.tensor(
        ((1.0, 0.0, 0.0), (1.0, 0.0, 0.5)), device="cuda"
    ).half().reshape(1, 2, 1, 1, 3)
    torch.testing.assert_close(returned_valid, expected_valid)
    torch.testing.assert_close(returned, expected_valid * center[:, None])


@pytest.mark.parametrize("dtype", (torch.float32, torch.float16))
@pytest.mark.parametrize("channels_last", (False, True))
def test_cuda_splat_matches_torch_and_preserves_layout(
    dtype: torch.dtype,
    channels_last: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_native_extension()
    generator = torch.Generator(device="cuda").manual_seed(2003)
    batch, channels, height, width = 2, 7, 7, 9
    values = torch.randn(
        batch,
        channels,
        height,
        width,
        generator=generator,
        device="cuda",
        dtype=dtype,
    )
    if channels_last:
        values = values.contiguous(memory_format=torch.channels_last)
    grid = _identity_grid(
        batch, 1, height, width, device=values.device, dtype=torch.float32
    )[:, 0]
    grid = grid + 0.18 * torch.randn(
        grid.shape, generator=generator, device=grid.device, dtype=torch.float32
    )
    grid[0, 0, 0] = torch.tensor(
        (float("nan"), 0.0), device="cuda", dtype=torch.float32
    )
    grid[1, -1, -1] = torch.tensor(
        (1.25, -1.25), device="cuda", dtype=torch.float32
    )
    depth = torch.rand(
        batch,
        1,
        height,
        width,
        generator=generator,
        device="cuda",
        dtype=torch.float32,
    ) + 0.1
    mask = torch.rand(
        depth.shape, generator=generator, device="cuda", dtype=torch.float32
    )
    mask[..., 0, 1] = 0

    assert native_kernels.native_depth_aware_splat_eligible(
        values, grid, depth, mask
    )

    expected = _fp32_routing_splat_reference(values, grid, depth, mask)

    def fail_fallback(*_args: object, **_kwargs: object) -> NoReturn:
        raise AssertionError("eligible CUDA splat used the PyTorch fallback")

    monkeypatch.setattr(native_kernels, "_torch_depth_aware_splat", fail_fallback)
    actual = native_kernels.depth_aware_splat(
        values, grid, depth, mask, return_support=True
    )
    atol = 8.0e-6 if dtype == torch.float32 else 8.0e-3
    rtol = 2.0e-5 if dtype == torch.float32 else 8.0e-3
    torch.testing.assert_close(actual[0], expected[0], atol=atol, rtol=rtol)
    assert torch.equal(actual[1], expected[1])
    torch.testing.assert_close(actual[2], expected[2], atol=atol, rtol=rtol)
    assert actual[0].dtype == dtype
    assert actual[0].is_contiguous(
        memory_format=(
            torch.channels_last if channels_last else torch.contiguous_format
        )
    )


def test_cuda_splat_uses_hard_depth_winner_and_soft_support(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_native_extension()
    values = torch.tensor((2.0, 7.0), device="cuda").reshape(1, 1, 1, 2)
    grid = torch.zeros(1, 1, 2, 2, device="cuda")
    depth = torch.tensor((4.0, 1.0), device="cuda").reshape(1, 1, 1, 2)
    mask = torch.tensor((0.25, 0.5), device="cuda").reshape(1, 1, 1, 2)

    def fail_fallback(*_args: object, **_kwargs: object) -> NoReturn:
        raise AssertionError("eligible CUDA splat used the PyTorch fallback")

    monkeypatch.setattr(native_kernels, "_torch_depth_aware_splat", fail_fallback)
    output, valid, support = native_kernels.depth_aware_splat(
        values,
        grid,
        depth,
        mask,
        output_size=(1, 1),
        return_support=True,
    )
    assert output.item() == pytest.approx(7.0)
    assert valid.item() == 1.0
    assert support.item() == pytest.approx(0.5)


def test_cuda_splat_accepts_negative_zero_and_averages_equal_depths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_native_extension()
    values = torch.tensor((2.0, 6.0), device="cuda").reshape(1, 1, 1, 2)
    grid = torch.zeros(1, 1, 2, 2, device="cuda")
    depth = torch.full((1, 1, 1, 2), -0.0, device="cuda")
    mask = torch.ones_like(depth)

    def fail_fallback(*_args: object, **_kwargs: object) -> NoReturn:
        raise AssertionError("eligible CUDA splat used the PyTorch fallback")

    monkeypatch.setattr(native_kernels, "_torch_depth_aware_splat", fail_fallback)
    output, valid, support = native_kernels.depth_aware_splat(
        values,
        grid,
        depth,
        mask,
        output_size=(1, 1),
        return_support=True,
    )
    assert output.item() == pytest.approx(4.0)
    assert valid.item() == 1.0
    assert support.item() == pytest.approx(2.0)


@pytest.mark.parametrize("dtype", (torch.float32, torch.float16))
@pytest.mark.parametrize("channels_last", (False, True))
def test_cuda_gather_matches_grid_sample_and_preserves_eye_flattening(
    dtype: torch.dtype,
    channels_last: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_native_extension()
    generator = torch.Generator(device="cuda").manual_seed(2011)
    batch, channels, height, width = 2, 11, 6, 8
    center = torch.randn(
        batch,
        channels,
        height,
        width,
        generator=generator,
        device="cuda",
        dtype=dtype,
    )
    if channels_last:
        center = center.contiguous(memory_format=torch.channels_last)
    grid = _identity_grid(
        batch, 2, 5, 7, device=center.device, dtype=torch.float32
    )
    grid = grid + 0.12 * torch.randn(
        grid.shape, generator=generator, device=grid.device, dtype=torch.float32
    )
    grid[0, 0, 0, 0] = torch.tensor(
        (float("nan"), 0.0), device="cuda", dtype=torch.float32
    )
    grid[1, 1, -1, -1] = torch.tensor(
        (1.1, -1.1), device="cuda", dtype=torch.float32
    )
    mask = torch.rand(
        batch,
        2,
        1,
        5,
        7,
        generator=generator,
        device="cuda",
        dtype=torch.float32,
    )
    mask[..., 1, 1] = 0
    assert native_kernels.native_gather_center_to_eyes_eligible(
        center, grid, mask
    )
    expected = _fp32_routing_gather_reference(center, grid, mask)

    def fail_fallback(*_args: object, **_kwargs: object) -> NoReturn:
        raise AssertionError("eligible CUDA gather used the PyTorch fallback")

    monkeypatch.setattr(
        native_kernels, "_torch_gather_center_to_eyes", fail_fallback
    )
    actual = native_kernels.gather_center_to_eyes(center, grid, mask)
    atol = 5.0e-6 if dtype == torch.float32 else 5.0e-3
    rtol = 2.0e-5 if dtype == torch.float32 else 5.0e-3
    torch.testing.assert_close(actual[0], expected[0], atol=atol, rtol=rtol)
    assert torch.equal(actual[1], expected[1])
    flattened = actual[0].reshape(batch * 2, channels, 5, 7)
    assert flattened.is_contiguous(
        memory_format=(
            torch.channels_last if channels_last else torch.contiguous_format
        )
    )


def test_cuda_h4_720p_identity_fp16_features_fp32_routing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_native_extension()
    generator = torch.Generator(device="cuda").manual_seed(7201)
    height, width = 180, 320
    values = torch.randn(
        2,
        48,
        height,
        width,
        generator=generator,
        device="cuda",
        dtype=torch.float16,
    ).contiguous(memory_format=torch.channels_last)
    center = torch.randn(
        1,
        97,
        height,
        width,
        generator=generator,
        device="cuda",
        dtype=torch.float16,
    ).contiguous(memory_format=torch.channels_last)
    splat_grid = _identity_grid(
        2, 1, height, width, device=values.device, dtype=torch.float32
    )[:, 0]
    return_grid = _identity_grid(
        1, 2, height, width, device=values.device, dtype=torch.float32
    )
    depth = torch.ones(2, 1, height, width, device="cuda")
    splat_mask = torch.ones_like(depth)
    return_mask = torch.ones(1, 2, 1, height, width, device="cuda")
    expected_splat = _fp32_routing_splat_reference(
        values, splat_grid, depth, splat_mask
    )
    expected_gather = _fp32_routing_gather_reference(
        center, return_grid, return_mask
    )
    assert native_kernels.native_depth_aware_splat_eligible(
        values, splat_grid, depth, splat_mask
    )
    assert native_kernels.native_gather_center_to_eyes_eligible(
        center, return_grid, return_mask
    )

    def fail_splat(*_args: object, **_kwargs: object) -> NoReturn:
        raise AssertionError("eligible H/4 splat used the PyTorch fallback")

    def fail_gather(*_args: object, **_kwargs: object) -> NoReturn:
        raise AssertionError("eligible H/4 gather used the PyTorch fallback")

    monkeypatch.setattr(native_kernels, "_torch_depth_aware_splat", fail_splat)
    monkeypatch.setattr(
        native_kernels, "_torch_gather_center_to_eyes", fail_gather
    )
    actual_splat = native_kernels.depth_aware_splat(
        values, splat_grid, depth, splat_mask, return_support=True
    )
    actual_gather = native_kernels.gather_center_to_eyes(
        center, return_grid, return_mask
    )

    assert torch.equal(actual_splat[1], expected_splat[1])
    assert torch.all(actual_splat[1] == 1)
    torch.testing.assert_close(
        actual_splat[2], expected_splat[2], atol=1.0e-3, rtol=1.0e-3
    )
    _assert_feature_error_bounded(
        actual_splat[0], expected_splat[0], mean=5.0e-5, maximum=2.0e-3
    )
    assert torch.equal(actual_gather[1], expected_gather[1])
    assert torch.all(actual_gather[1] == 1)
    _assert_feature_error_bounded(
        actual_gather[0], expected_gather[0], mean=5.0e-5, maximum=2.0e-3
    )
    assert actual_splat[0].is_contiguous(memory_format=torch.channels_last)
    assert actual_gather[0].reshape(2, 97, height, width).is_contiguous(
        memory_format=torch.channels_last
    )


@pytest.mark.parametrize("disparity_pixels", (5.0, 2.375))
def test_cuda_h4_720p_integer_and_subpixel_disparity(
    disparity_pixels: float,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_native_extension()
    generator = torch.Generator(device="cuda").manual_seed(
        7202 + int(disparity_pixels * 1000)
    )
    height, width = 180, 320
    values = torch.randn(
        1,
        3,
        height,
        width,
        generator=generator,
        device="cuda",
        dtype=torch.float16,
    ).contiguous(memory_format=torch.channels_last)
    stereo_grid = _identity_grid(
        1, 2, height, width, device=values.device, dtype=torch.float32
    )
    splat_grid = stereo_grid[:, 0].clone()
    splat_grid[..., 0] += 2.0 * disparity_pixels / width
    return_grid = stereo_grid.clone()
    return_grid[:, 0, ..., 0] -= 2.0 * disparity_pixels / width
    return_grid[:, 1, ..., 0] += 2.0 * disparity_pixels / width
    depth = torch.ones(1, 1, height, width, device="cuda")
    splat_mask = torch.ones_like(depth)
    return_mask = torch.ones(1, 2, 1, height, width, device="cuda")
    expected_splat = _fp32_routing_splat_reference(
        values, splat_grid, depth, splat_mask
    )
    expected_gather = _fp32_routing_gather_reference(
        values, return_grid, return_mask
    )

    def fail_splat(*_args: object, **_kwargs: object) -> NoReturn:
        raise AssertionError("eligible disparity splat used the PyTorch fallback")

    def fail_gather(*_args: object, **_kwargs: object) -> NoReturn:
        raise AssertionError("eligible disparity gather used the PyTorch fallback")

    monkeypatch.setattr(native_kernels, "_torch_depth_aware_splat", fail_splat)
    monkeypatch.setattr(
        native_kernels, "_torch_gather_center_to_eyes", fail_gather
    )
    actual_splat = native_kernels.depth_aware_splat(
        values, splat_grid, depth, splat_mask, return_support=True
    )
    actual_gather = native_kernels.gather_center_to_eyes(
        values, return_grid, return_mask
    )

    assert torch.equal(actual_splat[1], expected_splat[1])
    assert actual_splat[1].float().mean().item() > 0.97
    torch.testing.assert_close(
        actual_splat[2], expected_splat[2], atol=2.0e-3, rtol=2.0e-3
    )
    _assert_feature_error_bounded(
        actual_splat[0], expected_splat[0], mean=3.0e-4, maximum=8.0e-3
    )
    assert torch.equal(actual_gather[1], expected_gather[1])
    assert actual_gather[1].float().mean().item() > 0.97
    _assert_feature_error_bounded(
        actual_gather[0], expected_gather[0], mean=3.0e-4, maximum=8.0e-3
    )


def test_cuda_h4_720p_random_boundaries_and_depth_collisions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_native_extension()
    generator = torch.Generator(device="cuda").manual_seed(7203)
    height, width = 180, 320
    values = torch.randn(
        1,
        3,
        height,
        width,
        generator=generator,
        device="cuda",
        dtype=torch.float16,
    ).contiguous(memory_format=torch.channels_last)
    grid = _identity_grid(
        1, 1, height, width, device=values.device, dtype=torch.float32
    )[:, 0]
    jitter = torch.rand(
        grid.shape, generator=generator, device="cuda", dtype=torch.float32
    ) * 2.0 - 1.0
    jitter[..., 0] *= 2.8 / width
    jitter[..., 1] *= 2.8 / height
    grid = grid + jitter
    # Adjacent source columns deliberately collide at exactly one destination.
    grid[:, :, 1::2] = grid[:, :, 0::2]
    grid[:, 0, :, 1] = -1.02
    grid[:, -1, :, 1] = 1.02
    grid[:, :, 0, 0] = -1.02
    grid[:, :, -1, 0] = 1.02

    depth = torch.rand(
        1,
        1,
        height,
        width,
        generator=generator,
        device="cuda",
        dtype=torch.float32,
    ) + 0.1
    # A quarter of the colliding pairs are exact equal-depth contributors;
    # the rest exercise an unambiguous hard winner.
    depth[..., 1::4] = depth[..., 0::4]
    mask = torch.rand(
        depth.shape, generator=generator, device="cuda", dtype=torch.float32
    )
    mask[mask < 0.08] = 0.0
    expected = _fp32_routing_splat_reference(values, grid, depth, mask)

    def fail_fallback(*_args: object, **_kwargs: object) -> NoReturn:
        raise AssertionError("eligible collision splat used the PyTorch fallback")

    monkeypatch.setattr(native_kernels, "_torch_depth_aware_splat", fail_fallback)
    actual = native_kernels.depth_aware_splat(
        values, grid, depth, mask, return_support=True
    )
    assert torch.equal(actual[1], expected[1])
    assert 0.4 < actual[1].float().mean().item() < 0.99
    assert torch.isfinite(actual[2]).all() and torch.all(actual[2] >= 0)
    torch.testing.assert_close(actual[2], expected[2], atol=3.0e-3, rtol=3.0e-3)
    _assert_feature_error_bounded(
        actual[0], expected[0], mean=5.0e-4, maximum=1.0e-2
    )
