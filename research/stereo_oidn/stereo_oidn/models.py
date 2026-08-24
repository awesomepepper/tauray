"""PyTorch cores for the three stereo OIDN research paths.

Every stereo model consumes ``[B,2,9,H,W]`` and shares all learned weights
between eyes.  Channels 0:3 and the three-channel network output use OIDN
v2.5.1's normalized PU2 domain; albedo and normal channels stay in their native
feature domains.  Linear-HDR callers must explicitly PU-encode color before the
model and clamp plus PU-decode its output.  Passing ``return_debug=True``
returns ``(color, debug)``; the debug dictionaries deliberately expose native
outputs, masks, gates and pre-transfer tensors needed by the ablation tests.
Path B's fixed H/4, 48-channel adapter contract is the official ``pool2``
tensor; the following ``enc_conv3`` tensor is H/4 with 64 channels.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Tuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .geometry import (
    get_geometry_field,
    resize_depth,
    resize_grid,
    resize_mask,
    validate_stereo_tensor,
)
from .transfers import (
    depth_aware_splat,
    gather_center_to_eyes,
    gather_eyes_to_center,
    warp_other_to_target,
)


def _flatten_eyes(value: Tensor) -> Tensor:
    return value.reshape(value.shape[0] * 2, *value.shape[2:])


def _unflatten_eyes(value: Tensor, batch: int) -> Tensor:
    return value.reshape(batch, 2, *value.shape[1:])


def _eye_dict_flatten(features: Mapping[str, Tensor]) -> Dict[str, Tensor]:
    return {name: _flatten_eyes(value) for name, value in features.items()}


def _eye_dict_unflatten(
    features: Mapping[str, Tensor], batch: int
) -> Dict[str, Tensor]:
    return {name: _unflatten_eyes(value, batch) for name, value in features.items()}


def _stereo_allow_mask(
    geometry: Any,
    reference: Tensor,
    *,
    scale: Optional[int] = None,
) -> Tensor:
    """Combine renderer allow/deny masks at ``reference`` resolution.

    ``stereo_safe_mask == 0`` and ``risk_mask == 1`` are both hard vetoes.
    Learned gates and explicit gate overrides cannot reopen a vetoed pixel.
    """

    if reference.ndim != 5 or reference.shape[1] != 2:
        raise ValueError("reference must be [B,2,C,H,W]")
    size = reference.shape[-2:]
    allow = reference.new_ones(reference.shape[0], 2, 1, *size)
    safe = get_geometry_field(geometry, "stereo_safe_mask", scale=scale)
    if safe is not None:
        allow = allow * resize_mask(safe, size).to(
            device=reference.device, dtype=reference.dtype
        ).clamp(0.0, 1.0)
    risk = get_geometry_field(geometry, "risk_mask", scale=scale)
    if risk is not None:
        allow = allow * (
            1.0
            - resize_mask(risk, size).to(
                device=reference.device, dtype=reference.dtype
            ).clamp(0.0, 1.0)
        )
    return allow


def _conservative_gate(
    logits: Tensor,
    valid: Tensor,
    stereo_strength: Tensor,
    gate_override: Optional[float | Tensor],
) -> Tuple[Tensor, Tensor]:
    """Return raw learned confidence and the effective conservative gate."""

    raw = valid * torch.sigmoid(logits)
    if gate_override is None:
        gate = raw * stereo_strength.clamp(0.0, 1.0)
    else:
        gate = valid * torch.as_tensor(
            gate_override, dtype=logits.dtype, device=logits.device
        ).clamp(0.0, 1.0)
    return raw, gate


class OIDNBalancedUNet(nn.Module):
    """OIDN v2.5.1 balanced U-Net, split into encoder and decoder stages.

    Layer names, channel counts, max-pool placement, nearest-neighbour
    upsampling, and the final raw-input skip follow ``training/model.py`` from
    OIDN v2.5.1.  The split API exposes the official H/4 ``enc_conv3`` feature
    (64 channels), the H/8 ``pool3`` decoder skip (64 channels), and the H/16
    bottleneck (96 channels) for stereo experiments without changing the mono
    forward graph.
    """

    alignment = 16
    color_transfer = "oidn-pu2-v2.5.1"
    color_transfer_normalized = True
    input_layout = ("color_pu", "albedo", "normal")
    output_layout = "color_pu"
    feature_channels = (32, 48, 64, 80, 96)
    decoder_channels = (112, 96, 64, 64, 32)

    def __init__(self, in_channels: int = 9, out_channels: int = 3):
        super().__init__()
        if in_channels != 9:
            raise ValueError("the research contract requires nine mono inputs")
        self.in_channels = in_channels
        self.out_channels = out_channels
        ec1, ec2, ec3, ec4, ec5 = self.feature_channels
        dc4, dc3, dc2a, dc1a, dc1b = self.decoder_channels
        dc2b = 64

        self.enc_conv0 = nn.Conv2d(in_channels, ec1, 3, padding=1)
        self.enc_conv1 = nn.Conv2d(ec1, ec1, 3, padding=1)
        self.enc_conv2 = nn.Conv2d(ec1, ec2, 3, padding=1)
        self.enc_conv3 = nn.Conv2d(ec2, ec3, 3, padding=1)
        self.enc_conv4 = nn.Conv2d(ec3, ec4, 3, padding=1)
        self.enc_conv5a = nn.Conv2d(ec4, ec5, 3, padding=1)
        self.enc_conv5b = nn.Conv2d(ec5, ec5, 3, padding=1)
        self.dec_conv4a = nn.Conv2d(ec5 + ec3, dc4, 3, padding=1)
        self.dec_conv4b = nn.Conv2d(dc4, dc4, 3, padding=1)
        self.dec_conv3a = nn.Conv2d(dc4 + ec2, dc3, 3, padding=1)
        self.dec_conv3b = nn.Conv2d(dc3, dc3, 3, padding=1)
        self.dec_conv2a = nn.Conv2d(dc3 + ec1, dc2a, 3, padding=1)
        self.dec_conv2b = nn.Conv2d(dc2a, dc2b, 3, padding=1)
        self.dec_conv1a = nn.Conv2d(dc2b + in_channels, dc1a, 3, padding=1)
        self.dec_conv1b = nn.Conv2d(dc1a, dc1b, 3, padding=1)
        self.dec_conv0 = nn.Conv2d(dc1b, out_channels, 3, padding=1)

    @staticmethod
    def _relu(value: Tensor) -> Tensor:
        return F.relu(value, inplace=False)

    @staticmethod
    def _pool(value: Tensor) -> Tensor:
        return F.max_pool2d(value, 2, 2)

    @staticmethod
    def _upsample(value: Tensor) -> Tensor:
        return F.interpolate(value, scale_factor=2, mode="nearest")

    def reencode_from_h4(
        self, encoded: Mapping[str, Tensor], h4: Tensor
    ) -> Dict[str, Tensor]:
        """Recompute official downstream encoder stages after an H/4 edit."""

        if h4.shape[1] != 64 or h4.shape[-2:] != encoded["h4"].shape[-2:]:
            raise ValueError("replacement h4 must match [N,64,H/4,W/4]")
        h8 = self._pool(h4)
        enc4 = self._relu(self.enc_conv4(h8))
        x = self._pool(enc4)
        x = self._relu(self.enc_conv5a(x))
        h16 = self._relu(self.enc_conv5b(x))
        result = dict(encoded)
        result.update({"h4": h4, "h8": h8, "enc4": enc4, "h16": h16})
        return result

    def reencode_from_pool2(
        self, encoded: Mapping[str, Tensor], pool2: Tensor
    ) -> Dict[str, Tensor]:
        """Recompute ``enc_conv3`` and all deeper stages after a 48ch edit."""

        if pool2.shape[1] != 48 or pool2.shape[-2:] != encoded["pool2"].shape[-2:]:
            raise ValueError("replacement pool2 must match [N,48,H/4,W/4]")
        h4 = self._relu(self.enc_conv3(pool2))
        result = dict(encoded)
        result["pool2"] = pool2
        return self.reencode_from_h4(result, h4)

    def encode(self, value: Tensor) -> Dict[str, Tensor]:
        if value.ndim != 4 or value.shape[1] != self.in_channels:
            raise ValueError(
                f"mono input must be [N,{self.in_channels},H,W], got "
                f"{tuple(value.shape)}"
            )
        if value.shape[-2] % self.alignment or value.shape[-1] % self.alignment:
            raise ValueError("OIDN inputs must be padded to multiples of 16")

        enc0 = self._relu(self.enc_conv0(value))
        enc1 = self._relu(self.enc_conv1(enc0))
        pool1 = self._pool(enc1)
        enc2 = self._relu(self.enc_conv2(pool1))
        pool2 = self._pool(enc2)
        h4 = self._relu(self.enc_conv3(pool2))
        result: Dict[str, Tensor] = {
            "input": value,
            "enc0": enc0,
            "enc1": enc1,
            "pool1": pool1,
            "enc2": enc2,
            "pool2": pool2,
            "h4": h4,
        }
        return self.reencode_from_h4(result, h4)

    def decode(self, encoded: Mapping[str, Tensor]) -> Tuple[Tensor, Dict[str, Tensor]]:
        h8 = self._upsample(encoded["h16"])
        h8 = torch.cat((h8, encoded["h8"]), dim=1)
        h8 = self._relu(self.dec_conv4a(h8))
        h8 = self._relu(self.dec_conv4b(h8))

        h4 = self._upsample(h8)
        h4 = torch.cat((h4, encoded["pool2"]), dim=1)
        h4 = self._relu(self.dec_conv3a(h4))
        h4 = self._relu(self.dec_conv3b(h4))

        h2 = self._upsample(h4)
        h2 = torch.cat((h2, encoded["pool1"]), dim=1)
        h2 = self._relu(self.dec_conv2a(h2))
        h2 = self._relu(self.dec_conv2b(h2))

        h1a = self._upsample(h2)
        h1a = torch.cat((h1a, encoded["input"]), dim=1)
        h1a = self._relu(self.dec_conv1a(h1a))
        h1 = self._relu(self.dec_conv1b(h1a))
        rgb = self.dec_conv0(h1)
        return rgb, {"h8": h8, "h4": h4, "h2": h2, "h1a": h1a, "h1": h1}

    def forward(
        self, value: Tensor, *, return_debug: bool = False
    ) -> Tensor | Tuple[Tensor, Mapping[str, Any]]:
        encoded = self.encode(value)
        rgb, decoded = self.decode(encoded)
        if return_debug:
            return rgb, {"encoder": encoded, "decoder": decoded}
        return rgb


class StereoModelBase(nn.Module):
    """Shared helpers for the common stereo input contract."""

    def __init__(self, mono: Optional[OIDNBalancedUNet] = None):
        super().__init__()
        self.mono = mono or OIDNBalancedUNet()

    def encode_stereo(self, value: Tensor) -> Dict[str, Tensor]:
        validate_stereo_tensor(value, channels=9)
        batch = value.shape[0]
        return _eye_dict_unflatten(self.mono.encode(_flatten_eyes(value)), batch)

    def decode_stereo(
        self, encoded: Mapping[str, Tensor]
    ) -> Tuple[Tensor, Dict[str, Tensor]]:
        batch = next(iter(encoded.values())).shape[0]
        rgb, decoded = self.mono.decode(_eye_dict_flatten(encoded))
        return _unflatten_eyes(rgb, batch), _eye_dict_unflatten(decoded, batch)

    def forward_mono(self, value: Tensor) -> Tensor:
        encoded = self.encode_stereo(value)
        rgb, _ = self.decode_stereo(encoded)
        return rgb


class DecisionExpertBank(nn.Module):
    """Four target-only output candidates with fixed receptive-field identities."""

    def __init__(self):
        super().__init__()
        self.full_head = nn.Sequential(
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(), nn.Conv2d(32, 3, 1)
        )
        self.half_head = nn.Sequential(
            nn.Conv2d(64, 24, 3, padding=1), nn.ReLU(), nn.Conv2d(24, 3, 1)
        )
        self.quarter_head = nn.Sequential(
            nn.Conv2d(96, 24, 3, padding=1), nn.ReLU(), nn.Conv2d(24, 3, 1)
        )
        # Expert zero is an explicit no-op; the other three residual experts
        # start as no-ops too so an untrained path A is exactly mono OIDN.
        for head in (self.full_head, self.half_head, self.quarter_head):
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)

    def forward(
        self, decoded: Mapping[str, Tensor], output_size: Tuple[int, int]
    ) -> Tensor:
        batch = decoded["h1"].shape[0]
        zero = decoded["h1"].new_zeros(batch, 3, *output_size)
        full = self.full_head(decoded["h1"])
        half = F.interpolate(
            self.half_head(decoded["h2"]),
            size=output_size,
            mode="bilinear",
            align_corners=False,
        )
        quarter = F.interpolate(
            self.quarter_head(decoded["h4"]),
            size=output_size,
            mode="bilinear",
            align_corners=False,
        )
        return torch.stack((zero, full, half, quarter), dim=1)


class ConservativeRouteGate(nn.Module):
    def __init__(self, experts: int):
        super().__init__()
        channels = 3 * experts + 1
        self.network = nn.Sequential(
            nn.Conv2d(channels, 32, 3, padding=1),
            nn.ReLU(inplace=False),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.ReLU(inplace=False),
            nn.Conv2d(32, 1, 1),
        )
        nn.init.constant_(self.network[-1].bias, -4.0)
        self.stereo_strength = nn.Parameter(torch.zeros(()))

    def forward(
        self,
        native: Tensor,
        transferred: Tensor,
        valid: Tensor,
        gate_override: Optional[float | Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        features = torch.cat((native, transferred, (native - transferred).abs(), valid), 1)
        return _conservative_gate(
            self.network(features), valid, self.stereo_strength, gate_override
        )


def compose_target_only(
    base: Tensor,
    target_experts: Tensor,
    native_route: Tensor,
    transferred_route: Tensor,
    gate: Tensor,
    valid_mask: Optional[Tensor] = None,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Compose Decision output without accepting any source-eye expert tensor.

    This deliberately narrow signature is the architectural no-leakage
    invariant.  The source eye can affect only ``transferred_route`` and
    ``gate``; every RGB residual comes from ``target_experts``.
    """

    if target_experts.ndim != 6:
        raise ValueError("target_experts must be [B,2,K,3,H,W]")
    if native_route.shape != transferred_route.shape:
        raise ValueError("native and transferred route shapes differ")
    native = base + (
        native_route.unsqueeze(3) * target_experts
    ).sum(dim=2)
    route_delta = transferred_route - native_route
    stereo_delta = (route_delta.unsqueeze(3) * target_experts).sum(dim=2)
    candidate = native + gate * stereo_delta
    if valid_mask is None:
        output = candidate
    else:
        output = torch.where(valid_mask > 0, candidate, native)
    fused_route = native_route + gate * route_delta
    if valid_mask is not None:
        fused_route = torch.where(valid_mask > 0, fused_route, native_route)
    return output, native, fused_route


class DecisionRoutingStereoOIDN(StereoModelBase):
    """Path A: source decisions route target-only reconstruction experts."""

    expert_count = 4

    def __init__(self, mono: Optional[OIDNBalancedUNet] = None):
        super().__init__(mono)
        self.experts = DecisionExpertBank()
        self.router = nn.Sequential(
            nn.Conv2d(32, 32, 3, padding=1),
            nn.ReLU(inplace=False),
            nn.Conv2d(32, self.expert_count, 1),
        )
        self.gate = ConservativeRouteGate(self.expert_count)

    def forward(
        self,
        value: Tensor,
        geometry: Any = None,
        *,
        gate_override: Optional[float | Tensor] = None,
        return_debug: bool = False,
    ) -> Tensor | Tuple[Tensor, Mapping[str, Any]]:
        validate_stereo_tensor(value, channels=9)
        batch, _, _, height, width = value.shape
        encoded = self.encode_stereo(value)
        base, decoded = self.decode_stereo(encoded)

        flat_decoded = _eye_dict_flatten(decoded)
        expert_flat = self.experts(flat_decoded, (height, width))
        target_experts = expert_flat.reshape(
            batch, 2, self.expert_count, 3, height, width
        )
        route_logits = self.router(flat_decoded["h1"])
        route_native = F.softmax(
            route_logits.reshape(batch, 2, self.expert_count, height, width),
            dim=2,
        )

        grid = get_geometry_field(geometry, "target_to_source_grid")
        geometry_mask = get_geometry_field(geometry, "target_to_source_mask")
        route_warped, valid = warp_other_to_target(
            route_native, grid, geometry_mask, target_size=(height, width)
        )
        valid = valid * _stereo_allow_mask(geometry, route_native)
        route_warped = route_warped / route_warped.sum(
            dim=2, keepdim=True
        ).clamp_min(1.0e-8)

        raw_gate_flat, gate_flat = self.gate(
            _flatten_eyes(route_native),
            _flatten_eyes(route_warped),
            _flatten_eyes(valid),
            gate_override,
        )
        raw_gate = _unflatten_eyes(raw_gate_flat, batch)
        gate = _unflatten_eyes(gate_flat, batch)

        output, mono_output, route_fused = compose_target_only(
            base,
            target_experts,
            route_native,
            route_warped,
            gate,
            valid,
        )
        if not return_debug:
            return output
        return output, {
            "path": "decision",
            "base": base,
            "mono": mono_output,
            "target_experts": target_experts,
            "route_logits": route_logits.reshape(
                batch, 2, self.expert_count, height, width
            ),
            "route_native": route_native,
            "route_warped": route_warped,
            "route_fused": route_fused,
            "gate_raw": raw_gate,
            "gate_learned": gate,
            "gate": gate,
            "valid_mask": valid,
        }


class MaskAwareAdapter(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        inputs = 3 * channels + 1
        self.residual = nn.Sequential(
            nn.Conv2d(inputs, channels, 3, padding=1),
            nn.ReLU(inplace=False),
            nn.Conv2d(channels, channels, 3, padding=1),
        )
        self.gate = nn.Sequential(
            nn.Conv2d(inputs, 24, 3, padding=1),
            nn.ReLU(inplace=False),
            nn.Conv2d(24, 1, 1),
        )
        nn.init.constant_(self.gate[-1].bias, -4.0)
        # A ReZero-style scalar makes the untrained cross-eye branch exactly
        # inactive while retaining a gradient that can open it during training.
        self.stereo_strength = nn.Parameter(torch.zeros(()))

    def forward(
        self,
        target: Tensor,
        transferred: Tensor,
        valid: Tensor,
        gate_override: Optional[float | Tensor] = None,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        features = torch.cat(
            (target, transferred, (target - transferred).abs(), valid), dim=1
        )
        raw_gate, gate = _conservative_gate(
            self.gate(features), valid, self.stereo_strength, gate_override
        )
        residual = gate * self.residual(features)
        adapted = torch.where(valid > 0, target + residual, target)
        return adapted, residual, raw_gate, gate


class StereoAdapterOIDN(StereoModelBase):
    """Path B: one mask-aware residual adapter at H/4, 48 channels."""

    def __init__(self, mono: Optional[OIDNBalancedUNet] = None):
        super().__init__(mono)
        self.source_projection = nn.Conv2d(48, 48, 1, bias=False)
        nn.init.dirac_(self.source_projection.weight)
        self.adapter = MaskAwareAdapter(48)

    def forward(
        self,
        value: Tensor,
        geometry: Any = None,
        *,
        gate_override: Optional[float | Tensor] = None,
        return_debug: bool = False,
    ) -> Tensor | Tuple[Tensor, Mapping[str, Any]]:
        validate_stereo_tensor(value, channels=9)
        batch = value.shape[0]
        encoded = self.encode_stereo(value)
        mono_output, _ = self.decode_stereo(encoded)

        # Snapshot both eyes before either adapter update.  This is the explicit
        # same-frame cycle barrier tested by ``pre_adapter``.
        pre_adapter = encoded["pool2"]
        projected_source = _unflatten_eyes(
            self.source_projection(_flatten_eyes(pre_adapter)), batch
        )
        grid = get_geometry_field(geometry, "target_to_source_grid", scale=4)
        geometry_mask = get_geometry_field(
            geometry, "target_to_source_mask", scale=4
        )
        transferred, valid = warp_other_to_target(
            projected_source,
            grid,
            geometry_mask,
            target_size=pre_adapter.shape[-2:],
        )
        valid = valid * _stereo_allow_mask(
            geometry, pre_adapter, scale=4
        )
        adapted_flat, residual_flat, raw_gate_flat, gate_flat = self.adapter(
            _flatten_eyes(pre_adapter),
            _flatten_eyes(transferred),
            _flatten_eyes(valid),
            gate_override,
        )
        adapted = _unflatten_eyes(adapted_flat, batch)
        residual = _unflatten_eyes(residual_flat, batch)
        raw_gate = _unflatten_eyes(raw_gate_flat, batch)
        gate = _unflatten_eyes(gate_flat, batch)
        adapted_encoded = _eye_dict_unflatten(
            self.mono.reencode_from_pool2(
                _eye_dict_flatten(encoded), _flatten_eyes(adapted)
            ),
            batch,
        )
        candidate, _ = self.decode_stereo(adapted_encoded)

        output_valid = F.interpolate(
            _flatten_eyes(valid),
            size=value.shape[-2:],
            mode="nearest",
        )
        output_valid = _unflatten_eyes(output_valid, batch)
        output_gate = _unflatten_eyes(
            F.interpolate(
                _flatten_eyes(gate), size=value.shape[-2:], mode="nearest"
            ),
            batch,
        )
        # The feature residual is exactly zero when the effective gate is zero,
        # so selecting by geometry validity preserves gradients to the ReZero
        # strength while still producing the exact mono graph value.
        output = torch.where(output_valid > 0, candidate, mono_output)
        if not return_debug:
            return output
        return output, {
            "path": "adapter-h4",
            "mono": mono_output,
            "pre_adapter": pre_adapter,
            "projected_source": projected_source,
            "warped_pre_adapter": transferred,
            "adapter_residual": residual,
            "adapter_feature": adapted,
            "gate_raw": raw_gate,
            "gate_learned": gate,
            "gate_h4": gate,
            "gate": output_gate,
            "valid_mask_h4": valid,
            "valid_mask": output_valid,
        }


class SymmetricCenterRefine(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.exact = nn.Sequential(
            nn.Conv2d(2 * channels + 1, channels, 3, padding=1),
            nn.ReLU(inplace=False),
            nn.Conv2d(channels, channels, 3, padding=1),
        )
        self.splat = nn.Sequential(
            nn.Conv2d(channels + 1, channels, 3, padding=1),
            nn.ReLU(inplace=False),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def exact_forward(
        self, aligned: Tensor, validity: Tensor
    ) -> Tuple[Tensor, Tensor, Tensor]:
        left, right = aligned[:, 0], aligned[:, 1]
        left_valid, right_valid = validity[:, 0], validity[:, 1]
        count = left_valid + right_valid
        base = (left + right) / count.clamp_min(1.0)
        both = torch.minimum(left_valid, right_valid)
        symmetric = torch.cat((base, (left - right).abs(), both), dim=1)
        center = torch.where(both > 0, base + both * self.exact(symmetric), base)
        return center, both, base

    def splat_forward(
        self, routed: Tensor, validity: Tensor
    ) -> Tuple[Tensor, Tensor]:
        center = torch.where(
            validity > 0,
            routed + validity * self.splat(torch.cat((routed, validity), 1)),
            routed,
        )
        return center, routed


class CenterInjection(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        inputs = 3 * channels + 1
        self.residual = nn.Sequential(
            nn.Conv2d(inputs, channels, 3, padding=1),
            nn.ReLU(inplace=False),
            nn.Conv2d(channels, channels, 3, padding=1),
        )
        self.gate = nn.Sequential(
            nn.Conv2d(inputs, 24, 3, padding=1),
            nn.ReLU(inplace=False),
            nn.Conv2d(24, 1, 1),
        )
        nn.init.constant_(self.gate[-1].bias, -4.0)
        self.stereo_strength = nn.Parameter(torch.zeros(()))

    def forward(
        self,
        target: Tensor,
        returned_center: Tensor,
        valid: Tensor,
        gate_override: Optional[float | Tensor],
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        inputs = torch.cat(
            (target, returned_center, (target - returned_center).abs(), valid), 1
        )
        raw_gate, gate = _conservative_gate(
            self.gate(inputs), valid, self.stereo_strength, gate_override
        )
        residual = gate * self.residual(inputs)
        return (
            torch.where(valid > 0, target + residual, target),
            residual,
            raw_gate,
            gate,
        )


class CenterLevel(nn.Module):
    def __init__(self, channels: int, scale: int):
        super().__init__()
        self.channels = channels
        self.scale = scale
        self.refine = SymmetricCenterRefine(channels)
        self.inject = CenterInjection(channels)

    def _route_exact(
        self, features: Tensor, geometry: Any
    ) -> Tuple[Tensor, Tensor, Mapping[str, Any]]:
        grid = get_geometry_field(geometry, "eye_to_center_grid", scale=self.scale)
        if grid is None:
            raise KeyError("exact centering requires eye_to_center_grid")
        mask = get_geometry_field(geometry, "eye_to_center_mask", scale=self.scale)
        aligned, aligned_valid = gather_eyes_to_center(
            features,
            grid,
            mask,
            center_size=features.shape[-2:],
        )
        center, center_valid, routed = self.refine.exact_forward(
            aligned, aligned_valid
        )
        return center, center_valid, {
            "aligned_eyes": aligned,
            "aligned_valid": aligned_valid,
            "center_routed": routed,
        }

    def _route_splat(
        self, features: Tensor, geometry: Any
    ) -> Tuple[Tensor, Tensor, Mapping[str, Any]]:
        grid = get_geometry_field(
            geometry, "eye_to_center_splat", scale=self.scale
        )
        depth = get_geometry_field(geometry, "depth", scale=self.scale)
        if grid is None or depth is None:
            raise KeyError("splat centering requires eye_to_center_splat and depth")
        mask = get_geometry_field(
            geometry, "eye_to_center_splat_mask", scale=self.scale
        )
        size = features.shape[-2:]
        grid = resize_grid(grid, size)
        depth = resize_depth(depth, size)
        if mask is not None:
            mask = resize_mask(mask, size)
        routed, center_valid = depth_aware_splat(
            features, grid, depth, mask, output_size=size
        )
        center, routed_before_refine = self.refine.splat_forward(
            routed, center_valid
        )
        return center, center_valid, {
            "center_routed": routed_before_refine,
            "splat_grid": grid,
            "splat_depth": depth,
        }

    def forward(
        self,
        features: Tensor,
        geometry: Any,
        route_mode: str,
        gate_override: Optional[float | Tensor],
    ) -> Tuple[Tensor, Tensor, Mapping[str, Any]]:
        if route_mode == "exact":
            center, center_valid, route_debug = self._route_exact(
                features, geometry
            )
        elif route_mode == "splat":
            center, center_valid, route_debug = self._route_splat(
                features, geometry
            )
        else:
            raise ValueError("route_mode must be 'exact' or 'splat'")

        return_grid = get_geometry_field(
            geometry, "center_to_eye_grid", scale=self.scale
        )
        return_mask = get_geometry_field(
            geometry, "center_to_eye_mask", scale=self.scale
        )
        if return_grid is None or return_mask is None:
            raise KeyError(
                f"{route_mode} centering requires center_to_eye_grid and "
                "center_to_eye_mask; refusing a silent mono fallback"
            )

        returned, returned_valid = gather_center_to_eyes(
            center,
            return_grid,
            return_mask,
            eye_size=features.shape[-2:],
        )
        returned_center_valid, _ = gather_center_to_eyes(
            center_valid,
            return_grid,
            return_mask,
            eye_size=features.shape[-2:],
        )
        returned_valid = returned_valid * returned_center_valid.clamp(0.0, 1.0)
        returned_valid = returned_valid * _stereo_allow_mask(
            geometry, features, scale=self.scale
        )
        adapted_flat, residual_flat, raw_gate_flat, gate_flat = self.inject(
            _flatten_eyes(features),
            _flatten_eyes(returned),
            _flatten_eyes(returned_valid),
            gate_override,
        )
        batch = features.shape[0]
        adapted = _unflatten_eyes(adapted_flat, batch)
        residual = _unflatten_eyes(residual_flat, batch)
        raw_gate = _unflatten_eyes(raw_gate_flat, batch)
        gate = _unflatten_eyes(gate_flat, batch)
        return adapted, returned_valid, {
            **route_debug,
            "center": center,
            "center_valid": center_valid,
            "returned_center": returned,
            "injection": residual,
            "gate_raw": raw_gate,
            "gate": gate,
        }


class CenteredFeatureStereoOIDN(StereoModelBase):
    """Path C: centered feature residuals at H/8 and H/16."""

    def __init__(self, mono: Optional[OIDNBalancedUNet] = None):
        super().__init__(mono)
        self.center_h8 = CenterLevel(64, 8)
        self.center_h16 = CenterLevel(96, 16)

    @staticmethod
    def _select_route_mode(geometry: Any, route_mode: str) -> str:
        if route_mode != "auto":
            return route_mode
        if get_geometry_field(geometry, "eye_to_center_grid", scale=8) is not None:
            return "exact"
        if get_geometry_field(geometry, "eye_to_center_splat", scale=8) is not None:
            return "splat"
        return "none"

    def forward(
        self,
        value: Tensor,
        geometry: Any = None,
        *,
        route_mode: str = "auto",
        gate_override: Optional[float | Tensor] = None,
        return_debug: bool = False,
    ) -> Tensor | Tuple[Tensor, Mapping[str, Any]]:
        validate_stereo_tensor(value, channels=9)
        encoded = self.encode_stereo(value)
        mono_output, _ = self.decode_stereo(encoded)
        selected = self._select_route_mode(geometry, route_mode)
        if selected == "none":
            if return_debug:
                zero = value.new_zeros(value.shape[0], 2, 1, *value.shape[-2:])
                return mono_output, {
                    "path": "centered-h8-h16",
                    "route_mode": "none",
                    "mono": mono_output,
                    "gate": zero,
                    "valid_mask": zero,
                }
            return mono_output

        adapted = dict(encoded)
        adapted_h16, valid_h16, debug_h16 = self.center_h16(
            encoded["h16"], geometry, selected, gate_override
        )
        adapted_h8, valid_h8, debug_h8 = self.center_h8(
            encoded["h8"], geometry, selected, gate_override
        )
        adapted["h16"] = adapted_h16
        adapted["h8"] = adapted_h8
        candidate, _ = self.decode_stereo(adapted)

        batch = value.shape[0]
        valid_h16_out = _unflatten_eyes(
            F.interpolate(
                _flatten_eyes(valid_h16), size=value.shape[-2:], mode="nearest"
            ),
            batch,
        )
        valid_h8_out = _unflatten_eyes(
            F.interpolate(
                _flatten_eyes(valid_h8), size=value.shape[-2:], mode="nearest"
            ),
            batch,
        )
        output_valid = torch.maximum(valid_h8_out, valid_h16_out)
        gate_h16_out = _unflatten_eyes(
            F.interpolate(
                _flatten_eyes(debug_h16["gate"]),
                size=value.shape[-2:],
                mode="nearest",
            ),
            batch,
        )
        gate_h8_out = _unflatten_eyes(
            F.interpolate(
                _flatten_eyes(debug_h8["gate"]),
                size=value.shape[-2:],
                mode="nearest",
            ),
            batch,
        )
        output_gate = torch.maximum(gate_h8_out, gate_h16_out)
        output = torch.where(output_valid > 0, candidate, mono_output)
        if not return_debug:
            return output
        return output, {
            "path": "centered-h8-h16",
            "route_mode": selected,
            "mono": mono_output,
            "pre_center_h8": encoded["h8"],
            "pre_center_h16": encoded["h16"],
            "h8": debug_h8,
            "h16": debug_h16,
            "valid_mask_h8": valid_h8,
            "valid_mask_h16": valid_h16,
            "gate": output_gate,
            "valid_mask": output_valid,
        }


# Compact aliases used by experiment configuration and notebooks.
MonoOIDN = OIDNBalancedUNet
DecisionStereoOIDN = DecisionRoutingStereoOIDN
AdapterStereoOIDN = StereoAdapterOIDN
CenteredStereoOIDN = CenteredFeatureStereoOIDN


__all__ = [
    "AdapterStereoOIDN",
    "CenteredFeatureStereoOIDN",
    "CenteredStereoOIDN",
    "DecisionRoutingStereoOIDN",
    "DecisionStereoOIDN",
    "MonoOIDN",
    "OIDNBalancedUNet",
    "StereoAdapterOIDN",
    "compose_target_only",
]
