"""CUDA inference executors for the fixed OIDN research graphs.

The training and export models deliberately stay expressed with public
PyTorch operators.  These executors are an inference-only deployment layer:
they keep the checkpoint parameter names unchanged, but use cuDNN's native
convolution epilogues and avoid materialising the four U-Net skip
concatenations.

The fused ``aten`` entry points used here are the same CUDA operations exposed
by the pinned PyTorch 2.5.1 build.  They are capability checked at runtime and
never participate in training or ONNX export.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Literal, Mapping, Optional, Tuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .geometry import (
    get_geometry_field,
    resize_depth,
    resize_grid,
    resize_mask,
)
from .models import (
    CenteredTrunkStereoOIDN,
    CompactH4H2CenteredTrunkStereoOIDN,
    H4H2CenteredTrunkStereoOIDN,
    PreActivationH4H2CenteredTrunkStereoOIDN,
    OIDNBalancedUNet,
    _stereo_allow_mask,
)
from .transfers import depth_aware_splat, gather_center_to_eyes


NativePrecision = Literal["fp32", "fp16"]
StereoKernelMode = Literal["auto", "required", "disabled"]


@dataclass(frozen=True)
class NativeExecutionConfig:
    """Immutable preparation contract for a native inference executor."""

    precision: NativePrecision = "fp16"
    preserve_output_dtype: bool = True
    channels_last: Optional[bool] = None
    stereo_kernels: StereoKernelMode = "auto"

    @property
    def torch_dtype(self) -> torch.dtype:
        if self.precision == "fp32":
            return torch.float32
        if self.precision == "fp16":
            return torch.float16
        raise ValueError(f"unsupported native precision {self.precision!r}")

    @property
    def use_channels_last(self) -> bool:
        if self.channels_last is not None:
            return self.channels_last
        return self.precision == "fp16"

    def __post_init__(self) -> None:
        if self.stereo_kernels not in {"auto", "required", "disabled"}:
            raise ValueError(
                f"unsupported stereo kernel mode {self.stereo_kernels!r}"
            )


def cudnn_fused_inference_available() -> bool:
    """Return whether the pinned fused cuDNN inference operators are usable."""

    if not torch.cuda.is_available() or not torch.backends.cudnn.is_available():
        return False
    aten = torch.ops.aten
    return all(
        hasattr(aten, name)
        for name in ("cudnn_convolution_relu", "cudnn_convolution_add_relu")
    )


def _require_cuda_eval(module: nn.Module) -> torch.device:
    try:
        parameter = next(module.parameters())
    except StopIteration as error:
        raise ValueError("native inference requires a parameterized model") from error
    if parameter.device.type != "cuda":
        raise ValueError("native inference requires the source model on CUDA")
    if module.training:
        raise ValueError("native inference requires model.eval()")
    if not cudnn_fused_inference_available():
        raise RuntimeError("fused cuDNN inference operators are unavailable")
    return parameter.device


class _CUDNNGraphOps:
    """Prepared fixed-weight cuDNN operations shared by native executors."""

    _CONCAT_CHANNELS = {
        "dec_conv4a": 96,
        "dec_conv3a": 112,
        "dec_conv2a": 96,
        "dec_conv1a": 64,
    }

    def __init__(self, module: nn.Module, *, channels_last: bool):
        self.module = module
        self.channels_last = bool(channels_last)
        memory_format = (
            torch.channels_last if self.channels_last else torch.contiguous_format
        )
        self.concat_weights: dict[str, Tuple[Tensor, Tensor]] = {}
        for name, leading_channels in self._CONCAT_CHANNELS.items():
            conv = getattr(module, name)
            if not isinstance(conv, nn.Conv2d):
                raise TypeError(f"{name} must be Conv2d")
            if not 0 < leading_channels < conv.weight.shape[1]:
                raise ValueError(f"invalid concat split for {name}")
            self.concat_weights[name] = (
                conv.weight[:, :leading_channels]
                .detach()
                .contiguous(memory_format=memory_format),
                conv.weight[:, leading_channels:]
                .detach()
                .contiguous(memory_format=memory_format),
            )

    @staticmethod
    def conv_relu_weight(
        conv: nn.Conv2d,
        value: Tensor,
        weight: Tensor,
    ) -> Tensor:
        if conv.stride != (1, 1):
            raise ValueError("native OIDN conv_relu expects a stride-one layer")
        return torch.ops.aten.cudnn_convolution_relu.default(
            value,
            weight,
            conv.bias,
            list(conv.stride),
            list(conv.padding),
            list(conv.dilation),
            conv.groups,
        )

    @classmethod
    def conv_relu(cls, conv: nn.Conv2d, value: Tensor) -> Tensor:
        return cls.conv_relu_weight(conv, value, conv.weight)

    @staticmethod
    def conv_no_bias(conv: nn.Conv2d, value: Tensor, weight: Tensor) -> Tensor:
        """Run a cuDNN convolution without a separate bias operation."""

        return torch.ops.aten.cudnn_convolution.default(
            value,
            weight,
            list(conv.padding),
            list(conv.stride),
            list(conv.dilation),
            conv.groups,
            False,  # benchmark: fixed-shape preparation must not retune per call
            False,  # deterministic: allow the normal inference algorithm set
            True,   # allow TF32 for FP32, matching PyTorch's CUDA default
        )

    @classmethod
    def conv_linear(cls, conv: nn.Conv2d, value: Tensor) -> Tensor:
        output = cls.conv_no_bias(conv, value, conv.weight)
        if conv.bias is not None:
            output.add_(conv.bias.reshape(1, -1, 1, 1))
        return output

    def concat_conv_relu(
        self,
        name: str,
        leading: Tensor,
        skip: Tensor,
    ) -> Tensor:
        """Evaluate ``conv(cat(leading, skip))`` without allocating the cat."""

        conv = getattr(self.module, name)
        leading_weight, skip_weight = self.concat_weights[name]
        skip_contribution = self.conv_no_bias(conv, skip, skip_weight)
        return torch.ops.aten.cudnn_convolution_add_relu.default(
            leading,
            leading_weight,
            skip_contribution,
            1.0,
            conv.bias,
            list(conv.stride),
            list(conv.padding),
            list(conv.dilation),
            conv.groups,
        )

    @classmethod
    def split_conv_relu(
        cls,
        conv: nn.Conv2d,
        leading: Tensor,
        trailing: Tensor,
        leading_weight: Tensor,
        trailing_weight: Tensor,
    ) -> Tensor:
        """Evaluate a fixed two-input convolution without allocating a cat."""

        trailing_contribution = cls.conv_no_bias(
            conv, trailing, trailing_weight
        )
        return torch.ops.aten.cudnn_convolution_add_relu.default(
            leading,
            leading_weight,
            trailing_contribution,
            1.0,
            conv.bias,
            list(conv.stride),
            list(conv.padding),
            list(conv.dilation),
            conv.groups,
        )


class _ImmutableNativeModule(nn.Module):
    """Common fail-closed lifecycle for prepared inference executors."""

    def __init__(self) -> None:
        super().__init__()
        self._native_prepared = False

    def _finish_native_preparation(self) -> None:
        nn.Module.train(self, False)
        self._native_prepared = True

    def train(self, mode: bool = True) -> "_ImmutableNativeModule":
        if mode and self._native_prepared:
            raise RuntimeError("prepared native inference cannot enter train mode")
        return super().train(False)

    def _apply(self, function: Any, recurse: bool = True) -> nn.Module:
        if self._native_prepared:
            raise RuntimeError(
                "prepared native inference cannot change device or dtype; "
                "prepare a new executor instead"
            )
        return super()._apply(function, recurse=recurse)

    def load_state_dict(
        self, state_dict: Mapping[str, Any], strict: bool = True, assign: bool = False
    ) -> Any:
        if self._native_prepared:
            raise RuntimeError(
                "prepared native inference weights are immutable; prepare a new "
                "executor from the updated source model"
            )
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def _validate_inference_call(self, value: Tensor) -> None:
        if self.training:
            raise RuntimeError("native inference executor must remain in eval mode")
        if torch.is_grad_enabled():
            raise RuntimeError(
                "native inference requires torch.no_grad() or torch.inference_mode()"
            )
        if not value.is_floating_point():
            raise TypeError("native inference input must have a floating dtype")


class NativeMonoOIDN(_ImmutableNativeModule):
    """Inference-only balanced OIDN executor for one batched pair of eyes.

    ``source`` remains untouched.  A private immutable copy is converted once
    to the selected dtype/layout and its split decoder weights are cached.  The
    public input/output tensor contract stays NCHW and, by default, the output
    dtype matches the caller's input dtype.
    """

    def __init__(
        self,
        source: OIDNBalancedUNet,
        *,
        config: NativeExecutionConfig = NativeExecutionConfig(),
    ):
        super().__init__()
        device = _require_cuda_eval(source)
        self.config = config
        self.compute_dtype = config.torch_dtype
        self.model = copy.deepcopy(source).eval()
        self.model.requires_grad_(False)
        memory_format = (
            torch.channels_last
            if config.use_channels_last
            else torch.contiguous_format
        )
        self.model.to(
            device=device,
            dtype=self.compute_dtype,
            memory_format=memory_format,
        )
        self._ops = _CUDNNGraphOps(
            self.model, channels_last=config.use_channels_last
        )
        self._finish_native_preparation()

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    def _prepare_input(self, value: Tensor) -> Tensor:
        if value.ndim != 4 or value.shape[1] != self.model.in_channels:
            raise ValueError(
                f"mono input must be [N,{self.model.in_channels},H,W], got "
                f"{tuple(value.shape)}"
            )
        if value.device != self.device:
            raise ValueError("native input and prepared weights must share a device")
        if (
            value.shape[-2] % self.model.alignment
            or value.shape[-1] % self.model.alignment
        ):
            raise ValueError("OIDN inputs must be padded to multiples of 16")
        value = value.to(dtype=self.compute_dtype)
        if self.config.use_channels_last:
            value = value.contiguous(memory_format=torch.channels_last)
        else:
            value = value.contiguous()
        return value

    def forward_native_input(self, value: Tensor) -> Tensor:
        """Execute a preformatted tensor and retain the compute dtype."""

        model = self.model
        ops = self._ops
        raw_input = value
        value = ops.conv_relu(model.enc_conv0, value)
        value = ops.conv_relu(model.enc_conv1, value)
        pool1 = F.max_pool2d(value, 2, 2)
        value = ops.conv_relu(model.enc_conv2, pool1)
        pool2 = F.max_pool2d(value, 2, 2)
        value = ops.conv_relu(model.enc_conv3, pool2)
        h8_skip = F.max_pool2d(value, 2, 2)
        value = ops.conv_relu(model.enc_conv4, h8_skip)
        value = F.max_pool2d(value, 2, 2)
        value = ops.conv_relu(model.enc_conv5a, value)
        value = ops.conv_relu(model.enc_conv5b, value)

        value = F.interpolate(value, scale_factor=2, mode="nearest")
        value = ops.concat_conv_relu("dec_conv4a", value, h8_skip)
        value = ops.conv_relu(model.dec_conv4b, value)
        value = F.interpolate(value, scale_factor=2, mode="nearest")
        value = ops.concat_conv_relu("dec_conv3a", value, pool2)
        value = ops.conv_relu(model.dec_conv3b, value)
        value = F.interpolate(value, scale_factor=2, mode="nearest")
        value = ops.concat_conv_relu("dec_conv2a", value, pool1)
        value = ops.conv_relu(model.dec_conv2b, value)
        value = F.interpolate(value, scale_factor=2, mode="nearest")
        value = ops.concat_conv_relu("dec_conv1a", value, raw_input)
        value = ops.conv_relu(model.dec_conv1b, value)
        return ops.conv_linear(model.dec_conv0, value)

    def forward(self, value: Tensor, *, return_debug: bool = False) -> Tensor:
        self._validate_inference_call(value)
        if return_debug:
            raise ValueError("native inference does not retain debug activations")
        input_dtype = value.dtype
        value = self._prepare_input(value)
        output = self.forward_native_input(value)
        if self.config.preserve_output_dtype and output.dtype != input_dtype:
            output = output.to(dtype=input_dtype)
        return output

    def extra_repr(self) -> str:
        return (
            f"precision={self.config.precision}, "
            f"channels_last={self.config.use_channels_last}, "
            f"preserve_output_dtype={self.config.preserve_output_dtype}"
        )


def _flatten_eyes(value: Tensor) -> Tensor:
    return value.reshape(value.shape[0] * 2, *value.shape[2:])


def _unflatten_eyes(value: Tensor, batch: int) -> Tensor:
    return value.reshape(batch, 2, *value.shape[1:])


class NativeCenteredH4OIDN(_ImmutableNativeModule):
    """Native inference executor for the explicit fast H/4 centered model."""

    model_id = "centered-trunk-h4-fast-splat"

    def __init__(
        self,
        source: CenteredTrunkStereoOIDN,
        *,
        config: NativeExecutionConfig = NativeExecutionConfig(),
    ):
        super().__init__()
        device = _require_cuda_eval(source)
        if source.split_scale != 4 or not source.fast_fusion:
            raise ValueError(
                "native centered inference requires the fast H/4 splat model"
            )
        self.config = config
        self.compute_dtype = config.torch_dtype
        self.model = copy.deepcopy(source).eval()
        self.model.requires_grad_(False)
        memory_format = (
            torch.channels_last
            if config.use_channels_last
            else torch.contiguous_format
        )
        self.model.to(
            device=device,
            dtype=self.compute_dtype,
            memory_format=memory_format,
        )
        self._ops = _CUDNNGraphOps(
            self.model.mono,
            channels_last=config.use_channels_last,
        )
        self._native_splat_active = False
        self._native_gather_active = False
        self._finish_native_preparation()

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    @property
    def custom_stereo_active(self) -> bool:
        return self._native_splat_active and self._native_gather_active

    def _prepare_flat(self, value: Tensor) -> Tensor:
        if value.ndim != 5 or value.shape[1:3] != (2, 9):
            raise ValueError(
                f"stereo input must be [B,2,9,H,W], got {tuple(value.shape)}"
            )
        if value.device != self.device:
            raise ValueError("native input and prepared weights must share a device")
        if value.shape[-2] % 16 or value.shape[-1] % 16:
            raise ValueError("OIDN inputs must be padded to multiples of 16")
        flat = _flatten_eyes(value).to(dtype=self.compute_dtype)
        if self.config.use_channels_last:
            return flat.contiguous(memory_format=torch.channels_last)
        return flat.contiguous()

    def _encode_front(self, value: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        mono = self.model.mono
        ops = self._ops
        raw = value
        value = ops.conv_relu(mono.enc_conv0, value)
        value = ops.conv_relu(mono.enc_conv1, value)
        pool1 = F.max_pool2d(value, 2, 2)
        value = ops.conv_relu(mono.enc_conv2, pool1)
        pool2 = F.max_pool2d(value, 2, 2)
        return raw, pool1, pool2

    def _python_splat(
        self,
        features: Tensor,
        grid: Tensor,
        depth: Tensor,
        mask: Tensor,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        # Keep geometry/routing in FP32 even when activations use FP16.  The
        # compiled kernels follow the same mixed-precision contract; this
        # fallback promotes the quantized activations only for routing math so
        # backend availability cannot change the center topology.
        routing_features = (
            features.float() if features.dtype == torch.float16 else features
        )
        result = depth_aware_splat(
            routing_features,
            grid.to(dtype=torch.float32),
            depth.to(dtype=torch.float32),
            mask.to(dtype=torch.float32),
            output_size=features.shape[-2:],
            return_support=True,
        )
        if routing_features.dtype == features.dtype:
            return result
        routed, valid, support = result
        return (
            routed.to(dtype=features.dtype),
            valid.to(dtype=features.dtype),
            support.to(dtype=features.dtype),
        )

    def _splat(
        self,
        features: Tensor,
        grid: Tensor,
        depth: Tensor,
        mask: Tensor,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        if self.config.stereo_kernels != "disabled":
            try:
                from .native_kernels import (
                    depth_aware_splat as native_depth_aware_splat,
                    native_depth_aware_splat_eligible,
                    native_kernels_load_error,
                )
            except (ImportError, OSError) as error:
                if self.config.stereo_kernels == "required":
                    raise RuntimeError(
                        "required native stereo splat is unavailable"
                    ) from error
                self._native_splat_active = False
                return self._python_splat(features, grid, depth, mask)

            eligible = native_depth_aware_splat_eligible(
                features, grid, depth, mask
            )
            if not eligible:
                self._native_splat_active = False
                if self.config.stereo_kernels == "required":
                    detail = native_kernels_load_error() or "input is ineligible"
                    raise RuntimeError(
                        f"required native stereo splat is unavailable: {detail}"
                    )
                return self._python_splat(features, grid, depth, mask)

            # Once eligibility has selected the compiled implementation, an
            # execution error is a real deployment failure and must not be
            # hidden behind the reference fallback.
            result = native_depth_aware_splat(
                features,
                grid,
                depth,
                mask,
                output_size=features.shape[-2:],
                return_support=True,
            )
            self._native_splat_active = True
            return result
        self._native_splat_active = False
        return self._python_splat(features, grid, depth, mask)

    def _route_eyes_to_center(
        self,
        pool2: Tensor,
        geometry: Any,
        batch: int,
    ) -> Tuple[Tensor, Tensor]:
        reference = _unflatten_eyes(pool2, batch)
        size = pool2.shape[-2:]
        grid = get_geometry_field(geometry, "eye_to_center_splat", scale=4)
        depth = get_geometry_field(geometry, "depth", scale=4)
        if grid is None or depth is None:
            raise KeyError(
                "native centered splat requires eye_to_center_splat and depth"
            )
        grid = resize_grid(grid, size).to(device=self.device, dtype=torch.float32)
        depth = resize_depth(depth, size).to(
            device=self.device, dtype=torch.float32
        )
        mask = get_geometry_field(
            geometry, "eye_to_center_splat_mask", scale=4
        )
        if mask is None:
            mask = torch.ones(
                batch, 2, 1, *size, device=self.device, dtype=torch.float32
            )
        else:
            mask = resize_mask(mask, size).to(
                device=self.device, dtype=torch.float32
            )
        allow = _stereo_allow_mask(geometry, reference, scale=4).to(
            dtype=torch.float32
        )
        source_mask = mask.clamp(0.0, 1.0) * allow
        routed, valid, support = self._splat(
            pool2,
            grid.reshape(batch * 2, *grid.shape[2:]),
            depth.reshape(batch * 2, 1, *size),
            source_mask.reshape(batch * 2, 1, *size),
        )
        routed = _unflatten_eyes(routed, batch)
        valid = _unflatten_eyes(valid, batch)
        support = _unflatten_eyes(support, batch)
        support = support.clamp(0.0, 1.0) * valid
        return routed, support

    def _fuse_center(
        self, routed: Tensor, support: Tensor
    ) -> Tuple[Tensor, Tensor]:
        fusion = self.model.center_fusion
        batch = routed.shape[0]
        routed_flat = _flatten_eyes(routed)
        support_flat = _flatten_eyes(support).to(dtype=routed.dtype)
        importance_input = torch.cat((routed_flat, support_flat), dim=1)
        importance_hidden = self._ops.conv_relu(
            fusion.importance[0], importance_input
        )
        importance_logits = self._ops.conv_linear(
            fusion.importance[2], importance_hidden
        )
        learned_importance = _unflatten_eyes(
            torch.sigmoid(importance_logits), batch
        )
        # Splat support can be arbitrarily small at subpixel boundaries.  A
        # half-precision denominator would clamp every value below 2^-10 and
        # visibly attenuate otherwise valid center features.  Keep the cheap
        # normalization in FP32 while the learned convolutions remain FP16.
        weights_fp32 = support.float() * learned_importance.float()
        denominator_fp32 = weights_fp32.sum(dim=1)
        base = (
            (routed.float() * weights_fp32).sum(dim=1)
            / denominator_fp32.clamp_min(torch.finfo(torch.float32).eps)
        ).to(dtype=routed.dtype)
        both = torch.minimum(support[:, 0], support[:, 1])
        difference = (routed[:, 0] - routed[:, 1]).abs() * both
        refine_input = torch.cat((base, difference, both), dim=1)
        refine_hidden = self._ops.conv_relu(fusion.refine[0], refine_input)
        residual = self._ops.conv_linear(fusion.refine[2], refine_hidden)
        center_support = support.float().sum(dim=1).clamp(0.0, 1.0).to(
            dtype=routed.dtype
        )
        center = torch.where(
            center_support > 0,
            base + residual,
            torch.zeros_like(base),
        )
        return center, center_support

    def _run_center_trunk(self, pool2: Tensor) -> Tensor:
        mono = self.model.mono
        ops = self._ops
        value = ops.conv_relu(mono.enc_conv3, pool2)
        h8_skip = F.max_pool2d(value, 2, 2)
        value = ops.conv_relu(mono.enc_conv4, h8_skip)
        value = F.max_pool2d(value, 2, 2)
        value = ops.conv_relu(mono.enc_conv5a, value)
        value = ops.conv_relu(mono.enc_conv5b, value)
        value = F.interpolate(value, scale_factor=2, mode="nearest")
        value = ops.concat_conv_relu("dec_conv4a", value, h8_skip)
        value = ops.conv_relu(mono.dec_conv4b, value)
        value = F.interpolate(value, scale_factor=2, mode="nearest")
        value = ops.concat_conv_relu("dec_conv3a", value, pool2)
        value = ops.conv_relu(mono.dec_conv3b, value)
        return value

    def _python_gather(
        self,
        center: Tensor,
        center_support: Tensor,
        grid: Tensor,
        mask: Tensor,
        size: Tuple[int, int],
    ) -> Tuple[Tensor, Tensor]:
        packed = torch.cat((center, center_support), dim=1)
        routing_center = packed.float() if center.dtype == torch.float16 else packed
        returned_with_support, geometric_valid = gather_center_to_eyes(
            routing_center,
            grid.to(dtype=torch.float32),
            mask.to(dtype=torch.float32),
            eye_size=size,
        )
        if returned_with_support.dtype != center.dtype:
            returned_with_support = returned_with_support.to(dtype=center.dtype)
            geometric_valid = geometric_valid.to(dtype=center.dtype)
        returned = returned_with_support[:, :, :-1]
        returned_support = returned_with_support[:, :, -1:]
        valid = geometric_valid * (returned_support > 0).to(
            dtype=geometric_valid.dtype
        )
        return returned, valid

    def _gather_center(
        self,
        center: Tensor,
        center_support: Tensor,
        geometry: Any,
        reference: Tensor,
    ) -> Tuple[Tensor, Tensor]:
        size = reference.shape[-2:]
        grid = get_geometry_field(geometry, "center_to_eye_grid", scale=4)
        mask = get_geometry_field(geometry, "center_to_eye_mask", scale=4)
        if grid is None or mask is None:
            raise KeyError(
                "native centered return requires center_to_eye_grid and mask"
            )
        grid = resize_grid(grid, size).to(device=self.device, dtype=torch.float32)
        mask = resize_mask(mask, size).to(device=self.device, dtype=torch.float32)
        if self.config.stereo_kernels != "disabled":
            try:
                from .native_kernels import (
                    gather_center_to_eyes as native_gather_center_to_eyes,
                    native_gather_center_to_eyes_eligible,
                    native_kernels_load_error,
                )
            except (ImportError, OSError) as error:
                if self.config.stereo_kernels == "required":
                    raise RuntimeError(
                        "required native centered gather is unavailable"
                    ) from error
                self._native_gather_active = False
                returned, valid = self._python_gather(
                    center, center_support, grid, mask, size
                )
            else:
                packed_center = torch.cat((center, center_support), dim=1)
                eligible = native_gather_center_to_eyes_eligible(
                    packed_center,
                    grid,
                    mask,
                    eye_size=size,
                )
                if not eligible:
                    self._native_gather_active = False
                    if self.config.stereo_kernels == "required":
                        detail = (
                            native_kernels_load_error() or "input is ineligible"
                        )
                        raise RuntimeError(
                            "required native centered gather is unavailable: "
                            f"{detail}"
                        )
                    returned, valid = self._python_gather(
                        center, center_support, grid, mask, size
                    )
                else:
                    returned_with_support, geometric_valid = (
                        native_gather_center_to_eyes(
                            packed_center,
                            grid,
                            mask,
                            eye_size=size,
                        )
                    )
                    returned = returned_with_support[:, :, :-1]
                    returned_support = returned_with_support[:, :, -1:]
                    valid = geometric_valid * (returned_support > 0).to(
                        dtype=geometric_valid.dtype
                    )
                    self._native_gather_active = True
        else:
            self._native_gather_active = False
            returned, valid = self._python_gather(
                center, center_support, grid, mask, size
            )
        valid = valid * _stereo_allow_mask(geometry, reference, scale=4)
        return returned, valid

    def _blend_return(
        self,
        split_feature: Tensor,
        returned: Tensor,
        valid: Tensor,
        gate_override: Optional[float | Tensor],
    ) -> Tensor:
        blend = self.model.return_blend
        local = self._ops.conv_relu(blend.local_projection[0], split_feature)
        local = self._ops.conv_linear(blend.local_projection[2], local)
        difference = (local - returned).abs()
        statistics = torch.cat(
            (
                local.mean(dim=1, keepdim=True),
                returned.mean(dim=1, keepdim=True),
                difference.mean(dim=1, keepdim=True),
                difference.amax(dim=1, keepdim=True),
                valid,
            ),
            dim=1,
        )
        hidden = self._ops.conv_relu(blend.suppression[0], statistics)
        logits = self._ops.conv_linear(blend.suppression[2], hidden)
        learned_open = 1.0 - blend.suppression_strength.clamp(0.0, 1.0) * (
            torch.sigmoid(logits)
        )
        if gate_override is None:
            gate = valid * learned_open
        else:
            gate = valid * torch.as_tensor(
                gate_override, dtype=valid.dtype, device=valid.device
            ).clamp(0.0, 1.0)
        return local + gate * (returned - local)

    def _decode_tail(
        self,
        h4: Tensor,
        pool1: Tensor,
        raw_input: Tensor,
    ) -> Tensor:
        mono = self.model.mono
        ops = self._ops
        value = F.interpolate(h4, scale_factor=2, mode="nearest")
        value = ops.concat_conv_relu("dec_conv2a", value, pool1)
        value = ops.conv_relu(mono.dec_conv2b, value)
        value = F.interpolate(value, scale_factor=2, mode="nearest")
        value = ops.concat_conv_relu("dec_conv1a", value, raw_input)
        value = ops.conv_relu(mono.dec_conv1b, value)
        return ops.conv_linear(mono.dec_conv0, value)

    def forward(
        self,
        value: Tensor,
        geometry: Any,
        *,
        route_mode: str = "splat",
        gate_override: Optional[float | Tensor] = None,
        cross_eye_modes: Optional[Mapping[str, str]] = None,
        return_debug: bool = False,
    ) -> Tensor:
        self._native_splat_active = False
        self._native_gather_active = False
        self._validate_inference_call(value)
        if return_debug:
            raise ValueError("native inference does not retain debug activations")
        if route_mode != "splat":
            raise ValueError("native centered inference supports only splat routing")
        centered_mode = "stereo"
        if cross_eye_modes is not None:
            centered_mode = str(cross_eye_modes.get("centered", "stereo"))
        if centered_mode != "stereo":
            raise ValueError("native inference supports only stereo cross-eye mode")
        input_dtype = value.dtype
        batch = value.shape[0]
        flat = self._prepare_flat(value)
        raw_input, pool1, pool2 = self._encode_front(flat)
        routed, support = self._route_eyes_to_center(pool2, geometry, batch)
        center, center_support = self._fuse_center(routed, support)
        center = self._run_center_trunk(center)
        reference = _unflatten_eyes(pool2, batch)
        returned, valid = self._gather_center(
            center, center_support, geometry, reference
        )
        h4 = self._blend_return(
            pool2,
            _flatten_eyes(returned),
            _flatten_eyes(valid),
            gate_override,
        )
        output = self._decode_tail(h4, pool1, raw_input)
        output = _unflatten_eyes(output, batch)
        if self.config.preserve_output_dtype and output.dtype != input_dtype:
            output = output.to(dtype=input_dtype)
        return output

    def extra_repr(self) -> str:
        return (
            f"precision={self.config.precision}, "
            f"channels_last={self.config.use_channels_last}, "
            f"stereo_kernels={self.config.stereo_kernels}"
        )


class NativeH4H2OIDN(NativeCenteredH4OIDN):
    """Native executor for H/4 centering with an H/2 feature return.

    Geometry and the learned transfer gate stay at H/4.  The shared OIDN
    center decoder continues to H/2, where either its complete feature or an
    explicitly compressed latent is gathered into the two eye branches. The
    fixed graph uses fused cuDNN epilogues,
    removes the H/2 and full-resolution concatenation allocations, and keeps
    routing geometry in FP32 for both FP32 and FP16 activation modes.
    """

    model_id = "centered-trunk-h4-h2-splat"
    _REQUIRED_NATIVE_GATHERS = 2

    def __init__(
        self,
        source: H4H2CenteredTrunkStereoOIDN,
        *,
        config: NativeExecutionConfig = NativeExecutionConfig(),
    ):
        _ImmutableNativeModule.__init__(self)
        device = _require_cuda_eval(source)
        self.config = config
        self.compute_dtype = config.torch_dtype
        self.model = copy.deepcopy(source).eval()
        self.model.requires_grad_(False)
        memory_format = (
            torch.channels_last
            if config.use_channels_last
            else torch.contiguous_format
        )
        self.model.to(
            device=device,
            dtype=self.compute_dtype,
            memory_format=memory_format,
        )
        self._ops = _CUDNNGraphOps(
            self.model.mono,
            channels_last=config.use_channels_last,
        )

        def split_weight(conv: nn.Conv2d, channels: int) -> Tuple[Tensor, Tensor]:
            return (
                conv.weight[:, :channels]
                .detach()
                .contiguous(memory_format=memory_format),
                conv.weight[:, channels:]
                .detach()
                .contiguous(memory_format=memory_format),
            )

        self._gate_weights = split_weight(
            self.model.transfer_gate.suppression[0], 48
        )
        self._eye_fusion_weights = (
            split_weight(self.model.eye_fusion, 32)
            if hasattr(self.model, "eye_fusion") else None
        )
        self._native_splat_active = False
        self._native_gather_calls = 0
        self._native_gather_failed = False
        self._finish_native_preparation()

    @property
    def custom_stereo_active(self) -> bool:
        return (
            self._native_splat_active
            and not self._native_gather_failed
            and self._native_gather_calls == self._REQUIRED_NATIVE_GATHERS
        )

    @staticmethod
    def _python_gather_field(
        center: Tensor,
        grid: Tensor,
        mask: Tensor,
        size: Tuple[int, int],
    ) -> Tuple[Tensor, Tensor]:
        routing_center = center.float() if center.dtype == torch.float16 else center
        returned, valid = gather_center_to_eyes(
            routing_center,
            grid.to(dtype=torch.float32),
            mask.to(dtype=torch.float32),
            eye_size=size,
        )
        if returned.dtype != center.dtype:
            returned = returned.to(dtype=center.dtype)
            valid = valid.to(dtype=center.dtype)
        return returned, valid

    def _gather_field(
        self,
        center: Tensor,
        geometry: Any,
        reference: Tensor,
        *,
        scale: int,
    ) -> Tuple[Tensor, Tensor]:
        size = reference.shape[-2:]
        grid = get_geometry_field(geometry, "center_to_eye_grid", scale=scale)
        mask = get_geometry_field(geometry, "center_to_eye_mask", scale=scale)
        if grid is None or mask is None:
            raise KeyError(
                "native compact return requires center_to_eye_grid and mask"
            )
        grid = resize_grid(grid, size).to(device=self.device, dtype=torch.float32)
        mask = resize_mask(mask, size).to(device=self.device, dtype=torch.float32)

        if self.config.stereo_kernels == "disabled":
            self._native_gather_failed = True
            return self._python_gather_field(center, grid, mask, size)

        try:
            from .native_kernels import (
                gather_center_to_eyes as native_gather_center_to_eyes,
                native_gather_center_to_eyes_eligible,
                native_kernels_load_error,
            )
        except (ImportError, OSError) as error:
            self._native_gather_failed = True
            if self.config.stereo_kernels == "required":
                raise RuntimeError(
                    "required native compact gather is unavailable"
                ) from error
            return self._python_gather_field(center, grid, mask, size)

        eligible = native_gather_center_to_eyes_eligible(
            center,
            grid,
            mask,
            eye_size=size,
        )
        if not eligible:
            self._native_gather_failed = True
            if self.config.stereo_kernels == "required":
                detail = native_kernels_load_error() or "input is ineligible"
                raise RuntimeError(
                    f"required native compact gather is unavailable: {detail}"
                )
            return self._python_gather_field(center, grid, mask, size)

        returned, valid = native_gather_center_to_eyes(
            center,
            grid,
            mask,
            eye_size=size,
        )
        self._native_gather_calls += 1
        return returned, valid

    def _run_center_to_transfer(self, center: Tensor) -> Tensor:
        mono = self.model.mono
        center_h4 = self._run_center_trunk(center)
        center_h2 = F.interpolate(center_h4, scale_factor=2, mode="nearest")
        center_h2 = self._ops.conv_relu_weight(
            mono.dec_conv2a,
            center_h2,
            self._ops.concat_weights["dec_conv2a"][0],
        )
        center_h2 = self._ops.conv_relu(mono.dec_conv2b, center_h2)
        if not self.model.transfer_compressed:
            return center_h2
        compress = self.model.transfer_compress
        if not isinstance(compress, nn.Conv2d):
            raise TypeError("compressed H4-to-H2 transfer must be Conv2d")
        return self._ops.conv_linear(compress, center_h2)

    def _transfer_gate(
        self,
        pool2: Tensor,
        returned_support: Tensor,
        valid: Tensor,
        gate_override: Optional[float | Tensor],
    ) -> Tensor:
        gate = self.model.transfer_gate
        hidden = self._ops.split_conv_relu(
            gate.suppression[0],
            pool2,
            returned_support.clamp(0.0, 1.0),
            *self._gate_weights,
        )
        logits = self._ops.conv_linear(gate.suppression[2], hidden)
        learned_open = 1.0 - gate.suppression_strength.clamp(0.0, 1.0) * (
            torch.sigmoid(logits)
        )
        if gate_override is None:
            return valid * learned_open
        return valid * torch.as_tensor(
            gate_override, dtype=valid.dtype, device=valid.device
        ).clamp(0.0, 1.0)

    def _fuse_eye_h2(
        self,
        pool1: Tensor,
        returned_transfer: Tensor,
        gate_h2: Tensor,
    ) -> Tensor:
        return self._ops.split_conv_relu(
            self.model.eye_fusion,
            pool1,
            returned_transfer * gate_h2,
            *self._eye_fusion_weights,
        )

    def _decode_compact_tail(
        self,
        h2: Tensor,
        raw_input: Tensor,
    ) -> Tensor:
        mono = self.model.mono
        value = F.interpolate(h2, scale_factor=2, mode="nearest")
        value = self._ops.concat_conv_relu("dec_conv1a", value, raw_input)
        value = self._ops.conv_relu(mono.dec_conv1b, value)
        return self._ops.conv_linear(mono.dec_conv0, value)

    def forward(
        self,
        value: Tensor,
        geometry: Any,
        *,
        route_mode: str = "splat",
        gate_override: Optional[float | Tensor] = None,
        cross_eye_modes: Optional[Mapping[str, str]] = None,
        return_debug: bool = False,
    ) -> Tensor:
        self._native_splat_active = False
        self._native_gather_calls = 0
        self._native_gather_failed = False
        self._validate_inference_call(value)
        if return_debug:
            raise ValueError("native inference does not retain debug activations")
        if route_mode != "splat":
            raise ValueError("native compact inference supports only splat routing")
        centered_mode = "stereo"
        if cross_eye_modes is not None:
            centered_mode = str(cross_eye_modes.get("centered", "stereo"))
        if centered_mode != "stereo":
            raise ValueError("native inference supports only stereo cross-eye mode")

        input_dtype = value.dtype
        batch = value.shape[0]
        flat = self._prepare_flat(value)
        raw_input, pool1, pool2 = self._encode_front(flat)
        routed, support = self._route_eyes_to_center(pool2, geometry, batch)
        center, center_support = self._fuse_center(routed, support)
        transfer = self._run_center_to_transfer(center)
        del routed, support, center

        pool2_eyes = _unflatten_eyes(pool2, batch)
        returned_support, support_geometry_valid = self._gather_field(
            center_support,
            geometry,
            pool2_eyes,
            scale=4,
        )
        h4_allow = _stereo_allow_mask(geometry, pool2_eyes, scale=4)
        h4_valid = (
            support_geometry_valid
            * (returned_support > 0).to(dtype=support_geometry_valid.dtype)
            * h4_allow
        )
        gate_h4 = self._transfer_gate(
            pool2,
            _flatten_eyes(returned_support),
            _flatten_eyes(h4_valid),
            gate_override,
        )
        del pool2, pool2_eyes, returned_support, support_geometry_valid, h4_valid

        pool1_eyes = _unflatten_eyes(pool1, batch)
        returned_transfer, transfer_geometry_valid = self._gather_field(
            transfer,
            geometry,
            pool1_eyes,
            scale=2,
        )
        del transfer
        h2_allow = _stereo_allow_mask(geometry, pool1_eyes, scale=2)
        gate_h2 = F.interpolate(
            gate_h4,
            size=pool1.shape[-2:],
            mode="nearest",
        )
        gate_h2 = gate_h2 * _flatten_eyes(transfer_geometry_valid * h2_allow)
        fused_h2 = self._fuse_eye_h2(
            pool1,
            _flatten_eyes(returned_transfer),
            gate_h2,
        )
        output = self._decode_compact_tail(fused_h2, raw_input)
        output = _unflatten_eyes(output, batch)
        if self.config.preserve_output_dtype and output.dtype != input_dtype:
            output = output.to(dtype=input_dtype)
        return output


class NativePreActivationH4H2OIDN(NativeH4H2OIDN):
    """Fixed-weight CUDA executor for signed preactivation transport."""

    model_id = "centered-trunk-h4-h2-pa-splat"

    def _run_center_to_transfer(self, center: Tensor) -> Tensor:
        center_h4 = self._run_center_trunk(center)
        return F.conv2d(
            F.interpolate(center_h4, scale_factor=2, mode="nearest"),
            self._ops.concat_weights["dec_conv2a"][0],
            bias=None, padding=1,
        )

    def _fuse_eye_h2(
        self, pool1: Tensor, returned_transfer: Tensor, gate_h2: Tensor
    ) -> Tensor:
        mono = self.model.mono
        local = F.conv2d(
            pool1, self._ops.concat_weights["dec_conv2a"][1],
            bias=mono.dec_conv2a.bias, padding=1,
        )
        activated = F.relu(local + returned_transfer * gate_h2)
        return self._ops.conv_relu(mono.dec_conv2b, activated)


class NativeCompactH4H2OIDN(NativeH4H2OIDN):
    """Compatibility identity for checkpoints with ``C_t < 64``."""

    model_id = "centered-trunk-h4-h2-compact-splat"


def prepare_native_inference(
    model: nn.Module,
    model_id: str,
    *,
    precision: NativePrecision = "fp16",
    preserve_output_dtype: bool = True,
    channels_last: Optional[bool] = None,
    stereo_kernels: StereoKernelMode = "auto",
) -> nn.Module:
    """Prepare one supported research model for fixed-weight CUDA inference."""

    config = NativeExecutionConfig(
        precision=precision,
        preserve_output_dtype=preserve_output_dtype,
        channels_last=channels_last,
        stereo_kernels=stereo_kernels,
    )
    if model_id == "mono":
        if not isinstance(model, OIDNBalancedUNet):
            raise TypeError("mono native inference requires OIDNBalancedUNet")
        return NativeMonoOIDN(model, config=config)
    if model_id == NativeCenteredH4OIDN.model_id:
        if not isinstance(model, CenteredTrunkStereoOIDN):
            raise TypeError(
                "centered native inference requires CenteredTrunkStereoOIDN"
            )
        return NativeCenteredH4OIDN(model, config=config)
    if model_id == NativePreActivationH4H2OIDN.model_id:
        if not isinstance(model, PreActivationH4H2CenteredTrunkStereoOIDN):
            raise TypeError("PA native inference requires PreActivationH4H2CenteredTrunkStereoOIDN")
        return NativePreActivationH4H2OIDN(model, config=config)
    if model_id == NativeH4H2OIDN.model_id:
        if not isinstance(model, H4H2CenteredTrunkStereoOIDN) or isinstance(
            model, PreActivationH4H2CenteredTrunkStereoOIDN
        ):
            raise TypeError(
                "H4-to-H2 native inference requires "
                "H4H2CenteredTrunkStereoOIDN"
            )
        if model.transfer_compressed:
            raise TypeError(
                "uncompressed H4-to-H2 identity requires C_t=64"
            )
        return NativeH4H2OIDN(model, config=config)
    if model_id == NativeCompactH4H2OIDN.model_id:
        if not isinstance(model, CompactH4H2CenteredTrunkStereoOIDN):
            raise TypeError(
                "compact H4-to-H2 native inference requires "
                "CompactH4H2CenteredTrunkStereoOIDN"
            )
        return NativeCompactH4H2OIDN(model, config=config)
    raise ValueError(f"native inference does not yet support {model_id!r}")


__all__ = [
    "NativeExecutionConfig",
    "NativeCenteredH4OIDN",
    "NativeCompactH4H2OIDN",
    "NativeH4H2OIDN",
    "NativePreActivationH4H2OIDN",
    "NativeMonoOIDN",
    "NativePrecision",
    "cudnn_fused_inference_available",
    "prepare_native_inference",
]
