"""PyTorch cores for the three stereo OIDN paths and their compositions.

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
    masked_grid_sample,
    warp_other_to_target,
)


CROSS_EYE_MODE_OPTIONS = {
    "decision": frozenset({"stereo", "target-only"}),
    "adapter": frozenset({"stereo", "target-only"}),
    "centered": frozenset({"stereo", "target-only", "source-only"}),
}


def normalize_cross_eye_modes(
    cross_eye_modes: Optional[Mapping[str, str]],
    components: Tuple[str, ...],
    *,
    allow_source_only: bool = True,
) -> Dict[str, str]:
    """Validate and materialize the per-branch causal intervention contract.

    An omitted mapping is deliberately identical to the historical stereo
    graph.  Unknown/inactive keys are rejected so a misspelled intervention
    can never silently become a normal stereo forward.
    """

    if cross_eye_modes is None:
        supplied: Dict[str, str] = {}
    elif isinstance(cross_eye_modes, Mapping):
        supplied = {str(name): str(mode) for name, mode in cross_eye_modes.items()}
    else:
        raise TypeError("cross_eye_modes must be a mapping or None")
    active = frozenset(components)
    unknown = sorted(set(supplied).difference(active))
    if unknown:
        raise ValueError(
            "cross_eye_modes contains inactive components: " + ", ".join(unknown)
        )
    result: Dict[str, str] = {}
    for component in components:
        mode = supplied.get(component, "stereo")
        allowed = CROSS_EYE_MODE_OPTIONS[component]
        if mode not in allowed:
            raise ValueError(
                f"invalid {component} cross-eye mode {mode!r}; expected one of "
                f"{sorted(allowed)}"
            )
        if mode == "source-only" and not allow_source_only:
            raise ValueError("source-only centered mode is inference-only")
        result[component] = mode
    return result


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
        result = dict(encoded)
        result.update(self.encode_deep_from_pool2(pool2))
        return result

    def encode_to_pool2(self, value: Tensor) -> Dict[str, Tensor]:
        """Run only the native-eye stem through the 48-channel H/4 tensor."""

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
        return {
            "input": value,
            "enc0": enc0,
            "enc1": enc1,
            "pool1": pool1,
            "enc2": enc2,
            "pool2": pool2,
        }

    def encode_deep_from_pool2(self, pool2: Tensor) -> Dict[str, Tensor]:
        """Run the expensive H/4-to-H/16 encoder on one feature stream."""

        if pool2.ndim != 4 or pool2.shape[1] != 48:
            raise ValueError("pool2 must be [N,48,H/4,W/4]")
        h4 = self._relu(self.enc_conv3(pool2))
        h8 = self._pool(h4)
        enc4 = self._relu(self.enc_conv4(h8))
        x = self._pool(enc4)
        x = self._relu(self.enc_conv5a(x))
        h16 = self._relu(self.enc_conv5b(x))
        return {
            "pool2": pool2,
            "h4": h4,
            "h8": h8,
            "enc4": enc4,
            "h16": h16,
        }

    def encode(self, value: Tensor) -> Dict[str, Tensor]:
        result = self.encode_to_pool2(value)
        result.update(self.encode_deep_from_pool2(result["pool2"]))
        return result

    def decode_deep_to_h4(
        self, encoded: Mapping[str, Tensor]
    ) -> Tuple[Tensor, Dict[str, Tensor]]:
        """Decode one H/16 stream back to the 96-channel H/4 feature."""

        h8 = self._upsample(encoded["h16"])
        h8 = torch.cat((h8, encoded["h8"]), dim=1)
        h8 = self._relu(self.dec_conv4a(h8))
        h8 = self._relu(self.dec_conv4b(h8))

        h4 = self._upsample(h8)
        h4 = torch.cat((h4, encoded["pool2"]), dim=1)
        h4 = self._relu(self.dec_conv3a(h4))
        h4 = self._relu(self.dec_conv3b(h4))
        return h4, {"h8": h8, "h4": h4}

    def decode_tail_from_h4(
        self, h4: Tensor, shallow: Mapping[str, Tensor]
    ) -> Tuple[Tensor, Dict[str, Tensor]]:
        """Run the target-grid H/2 and full-resolution reconstruction tail."""

        if h4.ndim != 4 or h4.shape[1] != 96:
            raise ValueError("decoder h4 must be [N,96,H/4,W/4]")
        if h4.shape[-2:] != shallow["pool2"].shape[-2:]:
            raise ValueError("decoder h4 and shallow pool2 resolutions differ")

        h2 = self._upsample(h4)
        h2 = torch.cat((h2, shallow["pool1"]), dim=1)
        h2 = self._relu(self.dec_conv2a(h2))
        h2 = self._relu(self.dec_conv2b(h2))

        h1a = self._upsample(h2)
        h1a = torch.cat((h1a, shallow["input"]), dim=1)
        h1a = self._relu(self.dec_conv1a(h1a))
        h1 = self._relu(self.dec_conv1b(h1a))
        rgb = self.dec_conv0(h1)
        return rgb, {"h2": h2, "h1a": h1a, "h1": h1}

    def decode(self, encoded: Mapping[str, Tensor]) -> Tuple[Tensor, Dict[str, Tensor]]:
        h4, deep = self.decode_deep_to_h4(encoded)
        rgb, tail = self.decode_tail_from_h4(h4, encoded)
        return rgb, {**deep, **tail}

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
        cross_eye_modes: Optional[Mapping[str, str]] = None,
        return_debug: bool = False,
    ) -> Tensor | Tuple[Tensor, Mapping[str, Any]]:
        validate_stereo_tensor(value, channels=9)
        cross_eye_mode = normalize_cross_eye_modes(
            cross_eye_modes, ("decision",)
        )["decision"]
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
        stereo_route_warped, valid = warp_other_to_target(
            route_native, grid, geometry_mask, target_size=(height, width)
        )
        valid = valid * _stereo_allow_mask(geometry, route_native)
        stereo_route_warped = stereo_route_warped / stereo_route_warped.sum(
            dim=2, keepdim=True
        ).clamp_min(1.0e-8)
        route_warped = (
            stereo_route_warped
            if cross_eye_mode == "stereo"
            else route_native
        )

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
            "cross_eye_mode": cross_eye_mode,
            "base": base,
            "mono": mono_output,
            "target_experts": target_experts,
            "route_logits": route_logits.reshape(
                batch, 2, self.expert_count, height, width
            ),
            "route_native": route_native,
            "route_warped_stereo": stereo_route_warped,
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
        cross_eye_modes: Optional[Mapping[str, str]] = None,
        return_debug: bool = False,
    ) -> Tensor | Tuple[Tensor, Mapping[str, Any]]:
        validate_stereo_tensor(value, channels=9)
        cross_eye_mode = normalize_cross_eye_modes(
            cross_eye_modes, ("adapter",)
        )["adapter"]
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
        stereo_transferred, valid = warp_other_to_target(
            projected_source,
            grid,
            geometry_mask,
            target_size=pre_adapter.shape[-2:],
        )
        valid = valid * _stereo_allow_mask(
            geometry, pre_adapter, scale=4
        )
        transferred = (
            stereo_transferred
            if cross_eye_mode == "stereo"
            else projected_source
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
            "cross_eye_mode": cross_eye_mode,
            "mono": mono_output,
            "pre_adapter": pre_adapter,
            "projected_source": projected_source,
            "warped_pre_adapter_stereo": stereo_transferred,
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

    def _route_splat_per_target(
        self,
        features: Tensor,
        geometry: Any,
        cross_eye_mode: str,
    ) -> Tuple[Tensor, Tensor, Mapping[str, Any]]:
        """Build one independent center latent for each target eye.

        ``target-only`` routes eye i into the center used by target i;
        ``source-only`` routes eye 1-i.  Keeping the target dimension explicit
        prevents either depth winner pass from observing both eyes.
        """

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
        source_indices = (0, 1) if cross_eye_mode == "target-only" else (1, 0)
        routed_values = []
        routed_validity = []
        for source_eye in source_indices:
            eye_mask = None if mask is None else mask[:, source_eye]
            routed, valid = depth_aware_splat(
                features[:, source_eye],
                grid[:, source_eye],
                depth[:, source_eye],
                eye_mask,
                output_size=size,
            )
            routed_values.append(routed)
            routed_validity.append(valid)
        routed_per_target = torch.stack(routed_values, dim=1)
        valid_per_target = torch.stack(routed_validity, dim=1)
        batch = features.shape[0]
        center_flat, routed_before_refine_flat = self.refine.splat_forward(
            _flatten_eyes(routed_per_target),
            _flatten_eyes(valid_per_target),
        )
        center = _unflatten_eyes(center_flat, batch)
        routed_before_refine = _unflatten_eyes(
            routed_before_refine_flat, batch
        )
        return center, valid_per_target, {
            "center_routed": routed_before_refine,
            "splat_grid": grid,
            "splat_depth": depth,
            "source_eye_for_target": source_indices,
        }

    @staticmethod
    def _return_per_target(
        center: Tensor,
        center_valid: Tensor,
        return_grid: Tensor,
        return_mask: Tensor,
        size: Tuple[int, int],
    ) -> Tuple[Tensor, Tensor]:
        grid = resize_grid(return_grid, size)
        mask = resize_mask(return_mask, size)
        returned = []
        validity = []
        for target_eye in range(2):
            eye_returned, geometric_valid = masked_grid_sample(
                center[:, target_eye],
                grid[:, target_eye],
                mask[:, target_eye],
            )
            returned_center_valid, _ = masked_grid_sample(
                center_valid[:, target_eye],
                grid[:, target_eye],
                mask[:, target_eye],
            )
            returned.append(eye_returned)
            validity.append(
                geometric_valid * returned_center_valid.clamp(0.0, 1.0)
            )
        return torch.stack(returned, dim=1), torch.stack(validity, dim=1)

    def forward(
        self,
        features: Tensor,
        geometry: Any,
        route_mode: str,
        gate_override: Optional[float | Tensor],
        cross_eye_mode: str = "stereo",
    ) -> Tuple[Tensor, Tensor, Mapping[str, Any]]:
        if route_mode == "exact":
            if cross_eye_mode != "stereo":
                raise ValueError(
                    "target/source-only centered interventions require splat routing"
                )
            center, center_valid, route_debug = self._route_exact(
                features, geometry
            )
        elif route_mode == "splat":
            if cross_eye_mode == "stereo":
                center, center_valid, route_debug = self._route_splat(
                    features, geometry
                )
            elif cross_eye_mode in {"target-only", "source-only"}:
                center, center_valid, route_debug = self._route_splat_per_target(
                    features, geometry, cross_eye_mode
                )
            else:
                raise ValueError(f"invalid centered cross-eye mode {cross_eye_mode!r}")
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

        if center.ndim == 4:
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
            returned_valid = (
                returned_valid * returned_center_valid.clamp(0.0, 1.0)
            )
        else:
            returned, returned_valid = self._return_per_target(
                center,
                center_valid,
                return_grid,
                return_mask,
                features.shape[-2:],
            )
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
            "cross_eye_mode": cross_eye_mode,
            "center": center,
            "center_valid": center_valid,
            "returned_center": returned,
            "injection": residual,
            "gate_raw": raw_gate,
            "gate": gate,
        }


class C1SymmetricCenterFusion(nn.Module):
    """Fuse the two native H/4 stems into one visibility-resolved latent.

    The hard depth winner is resolved before learned fusion.  Eye provenance
    is splatted alongside the features, which lets the refinement observe an
    absolute (therefore eye-order invariant) difference only when both eyes
    actually contributed to the winning surface.
    """

    def __init__(self, channels: int = 48):
        super().__init__()
        self.channels = channels
        self.refine = nn.Sequential(
            nn.Conv2d(2 * channels + 2, channels, 3, padding=1),
            nn.ReLU(inplace=False),
            nn.Conv2d(channels, channels, 3, padding=1),
        )
        # Official OIDN features initially pass through the centered winner
        # unchanged; fine-tuning can then learn only the genuinely binocular
        # correction.
        nn.init.zeros_(self.refine[-1].weight)
        nn.init.zeros_(self.refine[-1].bias)

    @staticmethod
    def _routing_geometry(
        features: Tensor, geometry: Any
    ) -> Tuple[Tensor, Tensor, Tensor]:
        size = features.shape[-2:]
        grid = get_geometry_field(geometry, "eye_to_center_splat", scale=4)
        depth = get_geometry_field(geometry, "depth", scale=4)
        mask = get_geometry_field(
            geometry, "eye_to_center_splat_mask", scale=4
        )
        if grid is None or depth is None or mask is None:
            raise KeyError(
                "C1 requires eye_to_center_splat, "
                "eye_to_center_splat_mask, and depth at H/4"
            )
        grid = resize_grid(grid, size)
        depth = resize_depth(depth, size)
        mask = resize_mask(mask, size).to(
            device=features.device, dtype=features.dtype
        )
        # Renderer vetoes constrain source contribution before the winner
        # pass.  They are applied again on the target grid after return.
        mask = mask * _stereo_allow_mask(geometry, features, scale=4)
        return grid, depth, mask

    def _route_stereo(
        self, features: Tensor, grid: Tensor, depth: Tensor, mask: Tensor
    ) -> Tuple[Tensor, Tensor, Mapping[str, Tensor]]:
        batch, _, channels, height, width = features.shape
        zero_scalar = features.new_zeros(batch, 1, height, width)
        one_scalar = features.new_ones(batch, 1, height, width)
        zero_feature = features.new_zeros(batch, channels, height, width)

        # One splat jointly resolves depth and transports both the winning
        # feature and its eye identity.  Dividing the eye slots by provenance
        # recovers each eye's mean feature without mixing a farther layer.
        left_value = torch.cat(
            (
                one_scalar,
                zero_scalar,
                features[:, 0],
                zero_feature,
            ),
            dim=1,
        )
        right_value = torch.cat(
            (
                zero_scalar,
                one_scalar,
                zero_feature,
                features[:, 1],
            ),
            dim=1,
        )
        routed, center_valid = depth_aware_splat(
            torch.stack((left_value, right_value), dim=1),
            grid,
            depth,
            mask,
            output_size=(height, width),
        )
        provenance = routed[:, :2].clamp(0.0, 1.0)
        left_weight = provenance[:, 0:1]
        right_weight = provenance[:, 1:2]
        left_weighted = routed[:, 2 : 2 + channels]
        right_weighted = routed[:, 2 + channels : 2 + 2 * channels]
        left_slot = left_weighted / left_weight.clamp_min(1.0e-8)
        right_slot = right_weighted / right_weight.clamp_min(1.0e-8)
        left_slot = torch.where(
            left_weight > 0, left_slot, torch.zeros_like(left_slot)
        )
        right_slot = torch.where(
            right_weight > 0, right_slot, torch.zeros_like(right_slot)
        )

        base = left_weighted + right_weighted
        # Equal winners produce overlap=1; a sole winner produces zero.  The
        # expression is invariant to swapping left and right.
        overlap = 2.0 * torch.minimum(left_weight, right_weight)
        refinement_input = torch.cat(
            (
                base,
                (left_slot - right_slot).abs(),
                overlap,
                center_valid,
            ),
            dim=1,
        )
        residual = overlap * self.refine(refinement_input)
        center = torch.where(
            center_valid > 0, base + residual, torch.zeros_like(base)
        )
        return center, center_valid, {
            "center_base": base,
            "center_residual": residual,
            "eye_provenance": provenance,
            "winner_overlap": overlap,
            "left_winner_slot": left_slot,
            "right_winner_slot": right_slot,
        }

    def _route_per_target(
        self,
        features: Tensor,
        grid: Tensor,
        depth: Tensor,
        mask: Tensor,
        cross_eye_mode: str,
    ) -> Tuple[Tensor, Tensor, Mapping[str, Any]]:
        source_indices = (
            (0, 1) if cross_eye_mode == "target-only" else (1, 0)
        )
        centers = []
        validities = []
        for source_eye in source_indices:
            center, valid = depth_aware_splat(
                features[:, source_eye],
                grid[:, source_eye],
                depth[:, source_eye],
                mask[:, source_eye],
                output_size=features.shape[-2:],
            )
            centers.append(center)
            validities.append(valid)
        return (
            torch.stack(centers, dim=1),
            torch.stack(validities, dim=1),
            {"source_eye_for_target": source_indices},
        )

    def forward(
        self,
        features: Tensor,
        geometry: Any,
        cross_eye_mode: str,
    ) -> Tuple[Tensor, Tensor, Mapping[str, Any]]:
        grid, depth, mask = self._routing_geometry(features, geometry)
        if cross_eye_mode == "stereo":
            center, valid, debug = self._route_stereo(
                features, grid, depth, mask
            )
        elif cross_eye_mode in {"target-only", "source-only"}:
            center, valid, debug = self._route_per_target(
                features, grid, depth, mask, cross_eye_mode
            )
        else:
            raise ValueError(f"invalid C1 cross-eye mode {cross_eye_mode!r}")
        return center, valid, {
            **debug,
            "splat_grid": grid,
            "splat_depth": depth,
            "splat_mask": mask,
        }


class C1EyeTailFusion(nn.Module):
    """Return one centered deep feature to tied native-eye decoder tails."""

    def __init__(self, native_channels: int = 48, deep_channels: int = 96):
        super().__init__()
        self.native_projection = nn.Conv2d(
            native_channels, deep_channels, 1
        )
        self.refine = nn.Sequential(
            nn.Conv2d(3 * deep_channels + 1, deep_channels, 3, padding=1),
            nn.ReLU(inplace=False),
            nn.Conv2d(deep_channels, deep_channels, 3, padding=1),
        )
        nn.init.zeros_(self.refine[-1].weight)
        nn.init.zeros_(self.refine[-1].bias)

    def forward(
        self, native_pool2: Tensor, returned_deep: Tensor, valid: Tensor
    ) -> Tuple[Tensor, Tensor, Tensor]:
        native = self.native_projection(native_pool2)
        refinement_input = torch.cat(
            (native, returned_deep, (native - returned_deep).abs(), valid),
            dim=1,
        )
        residual = valid * self.refine(refinement_input)
        base = torch.where(valid > 0, returned_deep, native)
        return base + residual, native, residual


class C1CenteredJointStereoOIDN(StereoModelBase):
    """C1: tied eye stems/tails around one centered deep OIDN trunk.

    Normal stereo inference executes the expensive H/4--H/16 encoder,
    bottleneck and H/16--H/4 decoder exactly once with batch ``B``.  Only the
    shallow stem and reconstruction tail use the flattened ``2B`` eye batch.
    The public research API remains ``[B,2,3,H,W]``; ONNX export packs that to
    ``[B,6,H,W]`` in left-RGB/right-RGB channel order.

    Unlike paths A/B/C, C1 has no exact mono bypass: after two eye stems become
    one centered latent there is no pair of native deep features to recover.
    Missing geometry is consequently an error rather than a silent fallback.
    """

    center_scale = 4
    export_output_layout = "left_rgb_right_rgb_channels"

    def __init__(self, mono: Optional[OIDNBalancedUNet] = None):
        super().__init__(mono)
        self.center_fusion = C1SymmetricCenterFusion(48)
        self.eye_tail_fusion = C1EyeTailFusion(48, 96)

    @staticmethod
    def _gather_per_target(
        centers: Tensor,
        center_valid: Tensor,
        return_grid: Tensor,
        return_mask: Tensor,
        size: Tuple[int, int],
    ) -> Tuple[Tensor, Tensor]:
        grid = resize_grid(return_grid, size)
        mask = resize_mask(return_mask, size)
        returned = []
        validities = []
        for target_eye in range(2):
            eye_value, geometric_valid = masked_grid_sample(
                centers[:, target_eye],
                grid[:, target_eye],
                mask[:, target_eye],
            )
            eye_center_valid, _ = masked_grid_sample(
                center_valid[:, target_eye],
                grid[:, target_eye],
                mask[:, target_eye],
            )
            returned.append(eye_value)
            validities.append(
                geometric_valid * eye_center_valid.clamp(0.0, 1.0)
            )
        return torch.stack(returned, dim=1), torch.stack(validities, dim=1)

    def _return_to_eyes(
        self,
        center_deep: Tensor,
        center_valid: Tensor,
        geometry: Any,
        reference: Tensor,
    ) -> Tuple[Tensor, Tensor]:
        return_grid = get_geometry_field(
            geometry, "center_to_eye_grid", scale=4
        )
        return_mask = get_geometry_field(
            geometry, "center_to_eye_mask", scale=4
        )
        if return_grid is None or return_mask is None:
            raise KeyError(
                "C1 requires center_to_eye_grid and center_to_eye_mask at "
                "H/4; refusing a nonexistent mono fallback"
            )
        if center_deep.ndim == 4:
            returned, geometric_valid = gather_center_to_eyes(
                center_deep,
                return_grid,
                return_mask,
                eye_size=reference.shape[-2:],
            )
            returned_center_valid, _ = gather_center_to_eyes(
                center_valid,
                return_grid,
                return_mask,
                eye_size=reference.shape[-2:],
            )
            valid = geometric_valid * returned_center_valid.clamp(0.0, 1.0)
        else:
            returned, valid = self._gather_per_target(
                center_deep,
                center_valid,
                return_grid,
                return_mask,
                reference.shape[-2:],
            )
        valid = valid * _stereo_allow_mask(geometry, reference, scale=4)
        return returned, valid

    def forward(
        self,
        value: Tensor,
        geometry: Any = None,
        *,
        route_mode: str = "splat",
        cross_eye_modes: Optional[Mapping[str, str]] = None,
        return_debug: bool = False,
    ) -> Tensor | Tuple[Tensor, Mapping[str, Any]]:
        validate_stereo_tensor(value, channels=9)
        if route_mode not in {"auto", "splat"}:
            raise ValueError("C1 supports only depth-aware splat centering")
        cross_eye_mode = normalize_cross_eye_modes(
            cross_eye_modes, ("centered",)
        )["centered"]
        batch = value.shape[0]

        # Tied native-eye work.  The returned mapping is kept flat so the same
        # official tail can consume the two eye skips without copying weights.
        shallow_flat = self.mono.encode_to_pool2(_flatten_eyes(value))
        native_pool2 = _unflatten_eyes(shallow_flat["pool2"], batch)
        center_pool2, center_valid, center_debug = self.center_fusion(
            native_pool2, geometry, cross_eye_mode
        )

        # The deployable stereo path is the key C1 invariant: one deep stream
        # per stereo pair.  Per-target causal interventions deliberately use
        # 2B deep streams and are diagnostics, not the deployed graph.
        deep_input = (
            center_pool2
            if center_pool2.ndim == 4
            else _flatten_eyes(center_pool2)
        )
        deep_encoded = self.mono.encode_deep_from_pool2(deep_input)
        center_deep_flat, deep_decoder = self.mono.decode_deep_to_h4(
            deep_encoded
        )
        center_deep = (
            center_deep_flat
            if center_pool2.ndim == 4
            else _unflatten_eyes(center_deep_flat, batch)
        )
        returned_deep, returned_valid = self._return_to_eyes(
            center_deep, center_valid, geometry, native_pool2
        )

        eye_h4_flat, native_projection_flat, eye_residual_flat = (
            self.eye_tail_fusion(
                shallow_flat["pool2"],
                _flatten_eyes(returned_deep),
                _flatten_eyes(returned_valid),
            )
        )
        rgb_flat, tail_debug = self.mono.decode_tail_from_h4(
            eye_h4_flat, shallow_flat
        )
        output = _unflatten_eyes(rgb_flat, batch)
        if not return_debug:
            return output

        output_valid = _unflatten_eyes(
            F.interpolate(
                _flatten_eyes(returned_valid),
                size=value.shape[-2:],
                mode="nearest",
            ),
            batch,
        )
        return output, {
            "path": "c1",
            "route_mode": "splat",
            "cross_eye_mode": cross_eye_mode,
            "single_deep_trunk": cross_eye_mode == "stereo",
            "deep_batch_size": int(deep_input.shape[0]),
            "native_pool2": native_pool2,
            "center_pool2": center_pool2,
            "center_valid": center_valid,
            "center": center_debug,
            "center_deep_h4": center_deep,
            "returned_deep_h4": returned_deep,
            "returned_valid_h4": returned_valid,
            "native_projection_h4": _unflatten_eyes(
                native_projection_flat, batch
            ),
            "eye_tail_residual_h4": _unflatten_eyes(
                eye_residual_flat, batch
            ),
            "eye_tail_h4": _unflatten_eyes(eye_h4_flat, batch),
            "deep_decoder": deep_decoder,
            "tail_decoder": tail_debug,
            "valid_mask": output_valid,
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
        cross_eye_modes: Optional[Mapping[str, str]] = None,
        return_debug: bool = False,
    ) -> Tensor | Tuple[Tensor, Mapping[str, Any]]:
        validate_stereo_tensor(value, channels=9)
        cross_eye_mode = normalize_cross_eye_modes(
            cross_eye_modes, ("centered",)
        )["centered"]
        encoded = self.encode_stereo(value)
        mono_output, _ = self.decode_stereo(encoded)
        selected = self._select_route_mode(geometry, route_mode)
        if selected == "none":
            if return_debug:
                zero = value.new_zeros(value.shape[0], 2, 1, *value.shape[-2:])
                return mono_output, {
                    "path": "centered-h8-h16",
                    "route_mode": "none",
                    "cross_eye_mode": cross_eye_mode,
                    "mono": mono_output,
                    "gate": zero,
                    "valid_mask": zero,
                }
            return mono_output

        adapted = dict(encoded)
        adapted_h16, valid_h16, debug_h16 = self.center_h16(
            encoded["h16"],
            geometry,
            selected,
            gate_override,
            cross_eye_mode,
        )
        adapted_h8, valid_h8, debug_h8 = self.center_h8(
            encoded["h8"],
            geometry,
            selected,
            gate_override,
            cross_eye_mode,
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
            "cross_eye_mode": cross_eye_mode,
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


class ComposedStereoOIDN(StereoModelBase):
    """Compose two or three stereo paths around one immutable mono snapshot.

    The composition is deliberately not a naive serial nesting.  Path B edits
    ``pool2`` and is re-encoded normally, while path C computes its H/8 and
    H/16 residuals from the original mono encoder tensors and adds those
    residuals to the B candidate.  Path A likewise builds its target-only
    experts and route probabilities from the original mono decoder.  Thus a
    source-eye feature accepted by B cannot circulate through C and cannot
    become source-eye expert RGB in A.
    """

    expert_count = 4

    def __init__(
        self,
        *,
        use_decision: bool,
        use_adapter: bool,
        use_centered: bool,
        mono: Optional[OIDNBalancedUNet] = None,
    ):
        super().__init__(mono)
        enabled = int(use_decision) + int(use_adapter) + int(use_centered)
        if enabled < 2:
            raise ValueError("a composed stereo model requires at least two paths")
        self.use_decision = bool(use_decision)
        self.use_adapter = bool(use_adapter)
        self.use_centered = bool(use_centered)

        # Attribute names intentionally match the single-path models.  This
        # keeps branch-only checkpoint extraction and ablation comparisons
        # mechanical while retaining a single shared ``mono`` module.
        if self.use_decision:
            self.experts = DecisionExpertBank()
            self.router = nn.Sequential(
                nn.Conv2d(32, 32, 3, padding=1),
                nn.ReLU(inplace=False),
                nn.Conv2d(32, self.expert_count, 1),
            )
            self.gate = ConservativeRouteGate(self.expert_count)
        if self.use_adapter:
            self.source_projection = nn.Conv2d(48, 48, 1, bias=False)
            nn.init.dirac_(self.source_projection.weight)
            self.adapter = MaskAwareAdapter(48)
        if self.use_centered:
            self.center_h8 = CenterLevel(64, 8)
            self.center_h16 = CenterLevel(96, 16)

    @property
    def composition(self) -> Tuple[str, ...]:
        result = []
        if self.use_decision:
            result.append("decision")
        if self.use_adapter:
            result.append("adapter-h4")
        if self.use_centered:
            result.append("centered-h8-h16")
        return tuple(result)

    @staticmethod
    def _branch_override(
        name: str,
        gate_override: Optional[float | Tensor],
        branch_gate_overrides: Optional[Mapping[str, float | Tensor]],
    ) -> Optional[float | Tensor]:
        if branch_gate_overrides is None:
            return gate_override
        return branch_gate_overrides.get(name, gate_override)

    @staticmethod
    def _branch_enable(
        name: str,
        branch_enable_overrides: Optional[Mapping[str, float | Tensor]],
    ) -> float | Tensor:
        if branch_enable_overrides is None:
            return 1.0
        return branch_enable_overrides.get(name, 1.0)

    @staticmethod
    def _branch_scale(reference: Tensor, value: float | Tensor) -> Tensor:
        scale = torch.as_tensor(
            value, dtype=reference.dtype, device=reference.device
        )
        if scale.numel() != 1:
            raise ValueError("branch enable overrides must be scalar")
        return scale.clamp(0.0, 1.0)

    @staticmethod
    def _to_output_size(value: Tensor, output_size: Tuple[int, int]) -> Tensor:
        batch = value.shape[0]
        return _unflatten_eyes(
            F.interpolate(
                _flatten_eyes(value), size=output_size, mode="nearest"
            ),
            batch,
        )

    def _apply_adapter(
        self,
        native: Mapping[str, Tensor],
        geometry: Any,
        gate_override: Optional[float | Tensor],
        branch_enable: float | Tensor,
        output_size: Tuple[int, int],
        cross_eye_mode: str,
    ) -> Tuple[Dict[str, Tensor], Mapping[str, Any]]:
        batch = native["pool2"].shape[0]
        # Both directions read the same immutable pre-adapter snapshot.
        pre_adapter = native["pool2"]
        projected_source = _unflatten_eyes(
            self.source_projection(_flatten_eyes(pre_adapter)), batch
        )
        grid = get_geometry_field(geometry, "target_to_source_grid", scale=4)
        geometry_mask = get_geometry_field(
            geometry, "target_to_source_mask", scale=4
        )
        stereo_transferred, valid = warp_other_to_target(
            projected_source,
            grid,
            geometry_mask,
            target_size=pre_adapter.shape[-2:],
        )
        valid = valid * _stereo_allow_mask(geometry, pre_adapter, scale=4)
        transferred = (
            stereo_transferred
            if cross_eye_mode == "stereo"
            else projected_source
        )
        adapted_flat, residual_flat, raw_gate_flat, gate_flat = self.adapter(
            _flatten_eyes(pre_adapter),
            _flatten_eyes(transferred),
            _flatten_eyes(valid),
            gate_override,
        )
        adapted_native = _unflatten_eyes(adapted_flat, batch)
        residual = _unflatten_eyes(residual_flat, batch)
        raw_gate = _unflatten_eyes(raw_gate_flat, batch)
        gate_native = _unflatten_eyes(gate_flat, batch)
        branch_scale = self._branch_scale(residual, branch_enable)
        residual = branch_scale * residual
        gate = branch_scale * gate_native
        adapted = pre_adapter + residual
        encoded = _eye_dict_unflatten(
            self.mono.reencode_from_pool2(
                _eye_dict_flatten(native), _flatten_eyes(adapted)
            ),
            batch,
        )
        return encoded, {
            "cross_eye_mode": cross_eye_mode,
            "pre_adapter": pre_adapter,
            "projected_source": projected_source,
            "warped_pre_adapter_stereo": stereo_transferred,
            "warped_pre_adapter": transferred,
            "adapter_feature_native": adapted_native,
            "adapter_residual": residual,
            "adapter_feature": adapted,
            "gate_raw": raw_gate,
            "gate_native": gate_native,
            "gate": gate,
            "branch_enable": branch_scale,
            "gate_output": self._to_output_size(gate, output_size),
            "valid_mask_h4": valid,
            "valid_mask": self._to_output_size(valid, output_size),
        }

    def _apply_centered(
        self,
        native: Mapping[str, Tensor],
        candidate: Mapping[str, Tensor],
        geometry: Any,
        route_mode: str,
        gate_override: Optional[float | Tensor],
        branch_enable: float | Tensor,
        output_size: Tuple[int, int],
        cross_eye_mode: str,
    ) -> Tuple[Dict[str, Tensor], Mapping[str, Any]]:
        selected = CenteredFeatureStereoOIDN._select_route_mode(
            geometry, route_mode
        )
        if selected == "none":
            reference = native["h8"]
            zero = reference.new_zeros(
                reference.shape[0], 2, 1, *output_size
            )
            return dict(candidate), {
                "route_mode": "none",
                "cross_eye_mode": cross_eye_mode,
                "gate": zero,
                "valid_mask": zero,
            }

        # Centering always reads native features.  Its residuals are then
        # composed with (rather than recomputed from) the B candidate.
        _, valid_h16, debug_h16 = self.center_h16(
            native["h16"],
            geometry,
            selected,
            gate_override,
            cross_eye_mode,
        )
        _, valid_h8, debug_h8 = self.center_h8(
            native["h8"],
            geometry,
            selected,
            gate_override,
            cross_eye_mode,
        )
        debug_h16 = dict(debug_h16)
        debug_h8 = dict(debug_h8)
        branch_scale = self._branch_scale(
            debug_h8["injection"], branch_enable
        )
        for level_debug in (debug_h8, debug_h16):
            level_debug["injection_native"] = level_debug["injection"]
            level_debug["gate_native"] = level_debug["gate"]
            level_debug["injection"] = (
                branch_scale * level_debug["injection"]
            )
            level_debug["gate"] = branch_scale * level_debug["gate"]
        combined = dict(candidate)
        combined["h16"] = candidate["h16"] + debug_h16["injection"]
        combined["h8"] = candidate["h8"] + debug_h8["injection"]

        valid_h16_out = self._to_output_size(valid_h16, output_size)
        valid_h8_out = self._to_output_size(valid_h8, output_size)
        gate_h16_out = self._to_output_size(debug_h16["gate"], output_size)
        gate_h8_out = self._to_output_size(debug_h8["gate"], output_size)
        return combined, {
            "route_mode": selected,
            "cross_eye_mode": cross_eye_mode,
            "source_h8": native["h8"],
            "source_h16": native["h16"],
            "candidate_h8_before_injection": candidate["h8"],
            "candidate_h16_before_injection": candidate["h16"],
            "h8": debug_h8,
            "h16": debug_h16,
            "branch_enable": branch_scale,
            "valid_mask_h8": valid_h8,
            "valid_mask_h16": valid_h16,
            "gate": torch.maximum(gate_h8_out, gate_h16_out),
            "valid_mask": torch.maximum(valid_h8_out, valid_h16_out),
        }

    def _apply_decision(
        self,
        decoded_native: Mapping[str, Tensor],
        base: Tensor,
        geometry: Any,
        gate_override: Optional[float | Tensor],
        branch_enable: float | Tensor,
        cross_eye_mode: str,
    ) -> Tuple[Tensor, Tensor, Mapping[str, Any]]:
        batch, _, _, height, width = base.shape
        flat_decoded = _eye_dict_flatten(decoded_native)
        expert_flat = self.experts(flat_decoded, (height, width))
        target_experts = expert_flat.reshape(
            batch, 2, self.expert_count, 3, height, width
        )
        route_logits = self.router(flat_decoded["h1"])
        route_native = F.softmax(
            route_logits.reshape(
                batch, 2, self.expert_count, height, width
            ),
            dim=2,
        )
        grid = get_geometry_field(geometry, "target_to_source_grid")
        geometry_mask = get_geometry_field(geometry, "target_to_source_mask")
        stereo_route_warped, valid = warp_other_to_target(
            route_native, grid, geometry_mask, target_size=(height, width)
        )
        valid = valid * _stereo_allow_mask(geometry, route_native)
        stereo_route_warped = stereo_route_warped / stereo_route_warped.sum(
            dim=2, keepdim=True
        ).clamp_min(1.0e-8)
        route_warped = (
            stereo_route_warped
            if cross_eye_mode == "stereo"
            else route_native
        )
        raw_gate_flat, gate_flat = self.gate(
            _flatten_eyes(route_native),
            _flatten_eyes(route_warped),
            _flatten_eyes(valid),
            gate_override,
        )
        raw_gate = _unflatten_eyes(raw_gate_flat, batch)
        gate = _unflatten_eyes(gate_flat, batch)
        (
            decision_output,
            decision_native,
            route_fused_native,
        ) = compose_target_only(
            base, target_experts, route_native, route_warped, gate, valid
        )
        branch_scale = self._branch_scale(base, branch_enable)
        output = base + branch_scale * (decision_output - base)
        native_output = base + branch_scale * (decision_native - base)
        route_fused = route_native + branch_scale * (
            route_fused_native - route_native
        )
        effective_gate = branch_scale * gate
        return output, native_output, {
            "cross_eye_mode": cross_eye_mode,
            "base": base,
            "target_experts": target_experts,
            "route_logits": route_logits.reshape(
                batch, 2, self.expert_count, height, width
            ),
            "route_native": route_native,
            "route_warped_stereo": stereo_route_warped,
            "route_warped": route_warped,
            "route_fused_native": route_fused_native,
            "route_fused": route_fused,
            "branch_enable": branch_scale,
            "gate_raw": raw_gate,
            "gate_native": gate,
            "gate": effective_gate,
            "valid_mask": valid,
        }

    def forward(
        self,
        value: Tensor,
        geometry: Any = None,
        *,
        route_mode: str = "auto",
        gate_override: Optional[float | Tensor] = None,
        branch_gate_overrides: Optional[Mapping[str, float | Tensor]] = None,
        branch_enable_overrides: Optional[Mapping[str, float | Tensor]] = None,
        cross_eye_modes: Optional[Mapping[str, str]] = None,
        return_debug: bool = False,
    ) -> Tensor | Tuple[Tensor, Mapping[str, Any]]:
        validate_stereo_tensor(value, channels=9)
        causal_components = tuple(
            name
            for name, enabled in (
                ("decision", self.use_decision),
                ("adapter", self.use_adapter),
                ("centered", self.use_centered),
            )
            if enabled
        )
        selected_cross_eye_modes = normalize_cross_eye_modes(
            cross_eye_modes, causal_components
        )
        output_size = value.shape[-2:]
        native = self.encode_stereo(value)
        pure_mono, decoded_native = self.decode_stereo(native)
        candidate: Dict[str, Tensor] = dict(native)
        branch_debug: Dict[str, Mapping[str, Any]] = {}
        gates = []
        validity = []
        feature_validity = []

        if self.use_adapter:
            candidate, adapter_debug = self._apply_adapter(
                native,
                geometry,
                self._branch_override(
                    "adapter", gate_override, branch_gate_overrides
                ),
                self._branch_enable("adapter", branch_enable_overrides),
                output_size,
                selected_cross_eye_modes["adapter"],
            )
            branch_debug["adapter"] = adapter_debug
            gates.append(adapter_debug["gate_output"])
            validity.append(adapter_debug["valid_mask"])
            feature_validity.append(
                adapter_debug["valid_mask"]
                * adapter_debug["branch_enable"]
            )

        if self.use_centered:
            candidate, centered_debug = self._apply_centered(
                native,
                candidate,
                geometry,
                route_mode,
                self._branch_override(
                    "centered", gate_override, branch_gate_overrides
                ),
                self._branch_enable("centered", branch_enable_overrides),
                output_size,
                selected_cross_eye_modes["centered"],
            )
            branch_debug["centered"] = centered_debug
            gates.append(centered_debug["gate"])
            validity.append(centered_debug["valid_mask"])
            feature_validity.append(
                centered_debug["valid_mask"]
                * centered_debug.get("branch_enable", 1.0)
            )

        feature_candidate, _ = self.decode_stereo(candidate)
        feature_valid = feature_validity[0]
        for item in feature_validity[1:]:
            feature_valid = torch.maximum(feature_valid, item)
        # Decoder convolutions spread accepted feature residuals spatially.
        # Reapply the union validity in output space so a hard-vetoed pixel is
        # still bitwise on the native mono path.
        feature_base = torch.where(
            feature_valid > 0, feature_candidate, pure_mono
        )
        if self.use_decision:
            output, mono_output, decision_debug = self._apply_decision(
                decoded_native,
                feature_base,
                geometry,
                self._branch_override(
                    "decision", gate_override, branch_gate_overrides
                ),
                self._branch_enable("decision", branch_enable_overrides),
                selected_cross_eye_modes["decision"],
            )
            branch_debug["decision"] = decision_debug
            gates.append(decision_debug["gate"])
            validity.append(decision_debug["valid_mask"])
        else:
            output = feature_base
            mono_output = pure_mono

        combined_gate = gates[0]
        combined_valid = validity[0]
        for item in gates[1:]:
            combined_gate = torch.maximum(combined_gate, item)
        for item in validity[1:]:
            combined_valid = torch.maximum(combined_valid, item)

        if not return_debug:
            return output
        debug: Dict[str, Any] = {
            "path": "composed",
            "composition": self.composition,
            "cross_eye_modes": selected_cross_eye_modes,
            "pure_mono": pure_mono,
            "feature_candidate": feature_candidate,
            "feature_valid_mask": feature_valid,
            "feature_base": feature_base,
            "mono": mono_output,
            "gate": combined_gate,
            "valid_mask": combined_valid,
            **branch_debug,
        }
        # Keep the established top-level Decision diagnostic contract.
        if self.use_decision:
            debug.update(branch_debug["decision"])
            debug["mono"] = mono_output
            debug["gate"] = combined_gate
            debug["valid_mask"] = combined_valid
        return output, debug


# Compact aliases used by experiment configuration and notebooks.
MonoOIDN = OIDNBalancedUNet
DecisionStereoOIDN = DecisionRoutingStereoOIDN
AdapterStereoOIDN = StereoAdapterOIDN
CenteredStereoOIDN = CenteredFeatureStereoOIDN
CombinedStereoOIDN = ComposedStereoOIDN


__all__ = [
    "AdapterStereoOIDN",
    "CROSS_EYE_MODE_OPTIONS",
    "CenteredFeatureStereoOIDN",
    "CenteredStereoOIDN",
    "CombinedStereoOIDN",
    "ComposedStereoOIDN",
    "DecisionRoutingStereoOIDN",
    "DecisionStereoOIDN",
    "MonoOIDN",
    "OIDNBalancedUNet",
    "StereoAdapterOIDN",
    "compose_target_only",
    "normalize_cross_eye_modes",
]
