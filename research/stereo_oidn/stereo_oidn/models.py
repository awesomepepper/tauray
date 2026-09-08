"""PyTorch cores for the stereo OIDN paths and their compositions.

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
        # Official OIDN backends fuse ReLU into convolution kernels. PyTorch
        # eager cannot express that fusion directly, but an in-place ReLU
        # avoids allocating another activation tensor while preserving the
        # exported weights and graph topology.
        return F.relu(value, inplace=True)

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
        result.update({"pool2": pool2, "h4": h4})
        return self.reencode_from_h4(result, h4)

    def reencode_from_pool1(
        self, encoded: Mapping[str, Tensor], pool1: Tensor
    ) -> Dict[str, Tensor]:
        """Recompute ``enc_conv2`` and all deeper stages after an H/2 edit."""

        if pool1.shape[1] != 32 or pool1.shape[-2:] != encoded["pool1"].shape[-2:]:
            raise ValueError("replacement pool1 must match [N,32,H/2,W/2]")
        enc2 = self._relu(self.enc_conv2(pool1))
        pool2 = self._pool(enc2)
        result = dict(encoded)
        result.update({"pool1": pool1, "enc2": enc2, "pool2": pool2})
        return self.reencode_from_pool2(result, pool2)

    def encode_to_pool1(self, value: Tensor) -> Dict[str, Tensor]:
        """Run the official per-view encoder through the H/2 ``pool1`` split."""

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
        return {
            "input": value,
            "enc0": enc0,
            "enc1": enc1,
            "pool1": pool1,
        }

    def encode_to_pool2(self, value: Tensor) -> Dict[str, Tensor]:
        """Run the official per-view encoder through the H/4 ``pool2`` split."""

        result = self.encode_to_pool1(value)
        pool1 = result["pool1"]
        enc2 = self._relu(self.enc_conv2(pool1))
        pool2 = self._pool(enc2)
        result.update({"enc2": enc2, "pool2": pool2})
        return result

    def encode(self, value: Tensor) -> Dict[str, Tensor]:
        result = self.encode_to_pool2(value)
        return self.reencode_from_pool2(result, result["pool2"])

    def decode_to_h4(
        self, encoded: Mapping[str, Tensor]
    ) -> Tuple[Tensor, Dict[str, Tensor]]:
        """Run the shared deep decoder through its H/4 output."""

        h8 = self._upsample(encoded["h16"])
        h8 = torch.cat((h8, encoded["h8"]), dim=1)
        h8 = self._relu(self.dec_conv4a(h8))
        h8 = self._relu(self.dec_conv4b(h8))

        h4 = self._upsample(h8)
        h4 = torch.cat((h4, encoded["pool2"]), dim=1)
        h4 = self._relu(self.dec_conv3a(h4))
        h4 = self._relu(self.dec_conv3b(h4))
        return h4, {"h8": h8, "h4": h4}

    def decode_h4_to_h2(self, h4: Tensor, pool1: Tensor) -> Tensor:
        """Run the official H/2 decoder block from an H/4 feature."""

        h2 = self._upsample(h4)
        h2 = torch.cat((h2, pool1), dim=1)
        h2 = self._relu(self.dec_conv2a(h2))
        h2 = self._relu(self.dec_conv2b(h2))
        return h2

    def decode_h4_to_center_h2(self, h4: Tensor) -> Tensor:
        """Decode a centered H/4 feature to H/2 without an eye-space skip.

        ``dec_conv2a`` stores the official OIDN weights for the concatenation
        ``[upsampled_h4, pool1]``.  The first 96 input channels are therefore a
        self-contained centered decoder.  Slicing them avoids both an invalid
        eye-space ``pool1`` concatenation and the arithmetic of convolving 32
        known-zero channels.
        """

        if h4.ndim != 4 or h4.shape[1] != 96:
            raise ValueError("center h4 must be [N,96,H/4,W/4]")
        h2 = self._upsample(h4)
        h2 = F.conv2d(
            h2,
            self.dec_conv2a.weight[:, : h2.shape[1]],
            self.dec_conv2a.bias,
            padding=self.dec_conv2a.padding,
        )
        h2 = self._relu(h2)
        return self._relu(self.dec_conv2b(h2))

    def decode_h2_to_output(
        self, h2: Tensor, raw_input: Tensor
    ) -> Tuple[Tensor, Dict[str, Tensor]]:
        """Run the full-resolution decoder tail from an H/2 feature."""

        h1a = self._upsample(h2)
        h1a = torch.cat((h1a, raw_input), dim=1)
        h1a = self._relu(self.dec_conv1a(h1a))
        h1 = self._relu(self.dec_conv1b(h1a))
        rgb = self.dec_conv0(h1)
        return rgb, {"h2": h2, "h1a": h1a, "h1": h1}

    def decode_h2_to_output_compact(self, h2: Tensor, raw_input: Tensor) -> Tensor:
        """Run the output tail without retaining debug-only activations."""

        value = self._upsample(h2)
        value = torch.cat((value, raw_input), dim=1)
        value = self._relu(self.dec_conv1a(value))
        value = self._relu(self.dec_conv1b(value))
        return self.dec_conv0(value)

    def run_pool2_to_h4_compact(self, pool2: Tensor) -> Tensor:
        """Run the H/4 center trunk with OIDN-style activation lifetimes."""

        h4_encoder = self._relu(self.enc_conv3(pool2))
        h8_skip = self._pool(h4_encoder)
        value = self._relu(self.enc_conv4(h8_skip))
        value = self._pool(value)
        value = self._relu(self.enc_conv5a(value))
        value = self._relu(self.enc_conv5b(value))
        value = self._upsample(value)
        value = torch.cat((value, h8_skip), dim=1)
        value = self._relu(self.dec_conv4a(value))
        value = self._relu(self.dec_conv4b(value))
        value = self._upsample(value)
        value = torch.cat((value, pool2), dim=1)
        value = self._relu(self.dec_conv3a(value))
        return self._relu(self.dec_conv3b(value))

    def run_pool1_to_h2_compact(self, pool1: Tensor) -> Tensor:
        """Run the H/2 center trunk without retaining debug-only tensors."""

        value = self._relu(self.enc_conv2(pool1))
        pool2 = self._pool(value)
        value = self.run_pool2_to_h4_compact(pool2)
        return self.decode_h4_to_h2(value, pool1)

    def forward_compact(self, value: Tensor) -> Tensor:
        """Execute Mono OIDN with the same ops and shorter tensor lifetimes."""

        if value.ndim != 4 or value.shape[1] != self.in_channels:
            raise ValueError(
                f"mono input must be [N,{self.in_channels},H,W], got "
                f"{tuple(value.shape)}"
            )
        if value.shape[-2] % self.alignment or value.shape[-1] % self.alignment:
            raise ValueError("OIDN inputs must be padded to multiples of 16")

        raw_input = value
        value = self._relu(self.enc_conv0(value))
        value = self._relu(self.enc_conv1(value))
        pool1 = self._pool(value)
        value = self._relu(self.enc_conv2(pool1))
        pool2 = self._pool(value)
        value = self.run_pool2_to_h4_compact(pool2)
        value = self.decode_h4_to_h2(value, pool1)
        return self.decode_h2_to_output_compact(value, raw_input)

    def decode(self, encoded: Mapping[str, Tensor]) -> Tuple[Tensor, Dict[str, Tensor]]:
        h4, deep = self.decode_to_h4(encoded)
        h2 = self.decode_h4_to_h2(h4, encoded["pool1"])
        rgb, tail = self.decode_h2_to_output(h2, encoded["input"])
        return rgb, {**deep, **tail}

    def forward(
        self, value: Tensor, *, return_debug: bool = False
    ) -> Tensor | Tuple[Tensor, Mapping[str, Any]]:
        if not return_debug:
            return self.forward_compact(value)
        encoded = self.encode(value)
        rgb, decoded = self.decode(encoded)
        return rgb, {"encoder": encoded, "decoder": decoded}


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


class SymmetricCenterFusion(nn.Module):
    """Fuse two independently splatted eye features without eye-order bias."""

    def __init__(self, channels: int):
        super().__init__()
        hidden = max(16, channels // 2)
        self.importance = nn.Sequential(
            nn.Conv2d(channels + 1, hidden, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, 1, 1),
        )
        self.refine = nn.Sequential(
            nn.Conv2d(2 * channels + 1, channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1),
        )
        # Equal eye importance and a no-op residual reproduce the geometric
        # weighted mean at initialization.
        nn.init.zeros_(self.importance[-1].weight)
        nn.init.zeros_(self.importance[-1].bias)
        nn.init.zeros_(self.refine[-1].weight)
        nn.init.zeros_(self.refine[-1].bias)

    def forward(
        self, routed: Tensor, support: Tensor
    ) -> Tuple[Tensor, Tensor, Mapping[str, Tensor]]:
        if routed.ndim != 5 or routed.shape[1] != 2:
            raise ValueError("routed center features must be [B,2,C,H,W]")
        if support.shape != (routed.shape[0], 2, 1, *routed.shape[-2:]):
            raise ValueError("center support must be [B,2,1,H,W]")
        batch = routed.shape[0]
        support = support.to(dtype=routed.dtype).clamp(0.0, 1.0)
        importance_logits = self.importance(
            torch.cat((_flatten_eyes(routed), _flatten_eyes(support)), dim=1)
        )
        learned_importance = _unflatten_eyes(
            torch.sigmoid(importance_logits), batch
        )
        weights = support * learned_importance
        denominator = weights.sum(dim=1)
        base = (routed * weights).sum(dim=1) / denominator.clamp_min(
            torch.finfo(routed.dtype).eps
        )
        both = torch.minimum(support[:, 0], support[:, 1])
        difference = (routed[:, 0] - routed[:, 1]).abs() * both
        residual = self.refine(torch.cat((base, difference, both), dim=1))
        center_support = support.sum(dim=1).clamp(0.0, 1.0)
        center = torch.where(
            center_support > 0,
            base + residual,
            torch.zeros_like(base),
        )
        return center, center_support, {
            "base": base,
            "residual": residual,
            "importance": learned_importance,
            "weights": weights,
            "both_support": both,
        }


class CenterReturnBlend(nn.Module):
    """Blend a returned center feature with a shallow target-eye fallback."""

    def __init__(self, input_channels: int, output_channels: int):
        super().__init__()
        self.local_projection = nn.Sequential(
            nn.Conv2d(input_channels, output_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(output_channels, output_channels, 3, padding=1),
        )
        self.suppression = nn.Sequential(
            nn.Conv2d(3 * output_channels + 1, 24, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(24, 1, 1),
        )
        self.suppression_strength = nn.Parameter(torch.zeros(()))
        # The official center path is initially fully open. The local fallback
        # is still exact wherever geometry makes validity zero.
        nn.init.zeros_(self.local_projection[-1].weight)
        nn.init.zeros_(self.local_projection[-1].bias)
        nn.init.zeros_(self.suppression[-1].weight)
        nn.init.zeros_(self.suppression[-1].bias)

    def forward(
        self,
        split_feature: Tensor,
        returned_center: Tensor,
        valid: Tensor,
        gate_override: Optional[float | Tensor],
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        local = self.local_projection(split_feature)
        inputs = torch.cat(
            (local, returned_center, (local - returned_center).abs(), valid), dim=1
        )
        learned_open = 1.0 - self.suppression_strength.clamp(0.0, 1.0) * (
            torch.sigmoid(self.suppression(inputs))
        )
        if gate_override is None:
            gate = valid * learned_open
        else:
            gate = valid * torch.as_tensor(
                gate_override, dtype=valid.dtype, device=valid.device
            ).clamp(0.0, 1.0)
        blended = local + gate * (returned_center - local)
        return blended, local, learned_open, gate


class FastCenterReturnBlend(nn.Module):
    """Low-GMAC center return used only by the explicit speed ablation."""

    def __init__(self, input_channels: int, output_channels: int):
        super().__init__()
        hidden = 64
        self.local_projection = nn.Sequential(
            nn.Conv2d(input_channels, hidden, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, output_channels, 3, padding=1),
        )
        self.suppression = nn.Sequential(
            nn.Conv2d(5, 16, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 1, 1),
        )
        self.suppression_strength = nn.Parameter(torch.zeros(()))
        nn.init.zeros_(self.local_projection[-1].weight)
        nn.init.zeros_(self.local_projection[-1].bias)
        nn.init.zeros_(self.suppression[-1].weight)
        nn.init.zeros_(self.suppression[-1].bias)

    def forward(
        self,
        split_feature: Tensor,
        returned_center: Tensor,
        valid: Tensor,
        gate_override: Optional[float | Tensor],
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        local = self.local_projection(split_feature)
        difference = (local - returned_center).abs()
        inputs = torch.cat(
            (
                local.mean(dim=1, keepdim=True),
                returned_center.mean(dim=1, keepdim=True),
                difference.mean(dim=1, keepdim=True),
                difference.amax(dim=1, keepdim=True),
                valid,
            ),
            dim=1,
        )
        learned_open = 1.0 - self.suppression_strength.clamp(0.0, 1.0) * (
            torch.sigmoid(self.suppression(inputs))
        )
        if gate_override is None:
            gate = valid * learned_open
        else:
            gate = valid * torch.as_tensor(
                gate_override, dtype=valid.dtype, device=valid.device
            ).clamp(0.0, 1.0)
        blended = local + gate * (returned_center - local)
        return blended, local, learned_open, gate


class H4H2TransferGate(nn.Module):
    """Predict an H/4 suppressor for an H/2 center transfer.

    The learned work remains at H/4.  Only the resulting scalar gate is
    nearest-neighbour upsampled to H/2, where renderer geometry applies a final
    hard veto.  A zero-strength ReZero suppressor initializes every valid
    transfer fully open without allowing learned logits to override geometry.
    """

    def __init__(self, local_channels: int):
        super().__init__()
        self.suppression = nn.Sequential(
            nn.Conv2d(local_channels + 1, 16, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 1, 1),
        )
        self.suppression_strength = nn.Parameter(torch.zeros(()))
        nn.init.zeros_(self.suppression[-1].weight)
        nn.init.zeros_(self.suppression[-1].bias)

    def forward(
        self,
        local_h4: Tensor,
        returned_support: Tensor,
        valid: Tensor,
        gate_override: Optional[float | Tensor],
    ) -> Tuple[Tensor, Tensor]:
        if returned_support.shape != valid.shape:
            raise ValueError("returned support and validity shapes differ")
        logits = self.suppression(
            torch.cat((local_h4, returned_support.clamp(0.0, 1.0)), dim=1)
        )
        learned_open = 1.0 - self.suppression_strength.clamp(0.0, 1.0) * (
            torch.sigmoid(logits)
        )
        if gate_override is None:
            gate = valid * learned_open
        else:
            gate = valid * torch.as_tensor(
                gate_override, dtype=valid.dtype, device=valid.device
            ).clamp(0.0, 1.0)
        return learned_open, gate


class CenteredTrunkStereoOIDN(StereoModelBase):
    """Single centered OIDN trunk with an H/2 or H/4 eye-space split."""

    _SPLIT_CHANNELS = {2: 32, 4: 48}
    _RETURN_CHANNELS = {2: 64, 4: 96}

    def __init__(
        self,
        split_scale: int,
        mono: Optional[OIDNBalancedUNet] = None,
        *,
        fast_fusion: bool = False,
    ):
        super().__init__(mono)
        if split_scale not in self._SPLIT_CHANNELS:
            raise ValueError("centered trunk split_scale must be 2 or 4")
        self.split_scale = int(split_scale)
        self.fast_fusion = bool(fast_fusion)
        if self.fast_fusion and self.split_scale != 4:
            raise ValueError("fast centered trunk is defined only for the H/4 split")
        self.split_key = "pool1" if split_scale == 2 else "pool2"
        split_channels = self._SPLIT_CHANNELS[self.split_scale]
        return_channels = self._RETURN_CHANNELS[self.split_scale]
        # The speed variant keeps the full symmetric center estimator because
        # it runs only once at H/4. Most avoidable GMACs are in the two-eye
        # local return path, where a narrower projection and statistical gate
        # avoid the original 289-channel suppression convolution.
        return_type = (
            FastCenterReturnBlend if self.fast_fusion else CenterReturnBlend
        )
        self.center_fusion = SymmetricCenterFusion(split_channels)
        self.return_blend = return_type(split_channels, return_channels)

    @property
    def center_trunk_scales(self) -> Tuple[int, ...]:
        return (2, 4, 8, 16) if self.split_scale == 2 else (4, 8, 16)

    @property
    def local_skip_scales(self) -> Tuple[int, ...]:
        return (1,) if self.split_scale == 2 else (1, 2)

    def _encode_front(self, value: Tensor) -> Dict[str, Tensor]:
        validate_stereo_tensor(value, channels=9)
        batch = value.shape[0]
        flattened = _flatten_eyes(value)
        if self.split_scale == 2:
            encoded = self.mono.encode_to_pool1(flattened)
            encoded = {name: encoded[name] for name in ("input", "pool1")}
        else:
            encoded = self.mono.encode_to_pool2(flattened)
            encoded = {
                name: encoded[name] for name in ("input", "pool1", "pool2")
            }
        return _eye_dict_unflatten(encoded, batch)

    def _route_eyes_to_center(
        self,
        features: Tensor,
        geometry: Any,
    ) -> Tuple[Tensor, Tensor, Mapping[str, Tensor]]:
        route_scale = int(getattr(self, "route_scale", self.split_scale))
        grid = get_geometry_field(
            geometry, "eye_to_center_splat", scale=route_scale
        )
        depth = get_geometry_field(geometry, "depth", scale=route_scale)
        if grid is None or depth is None:
            raise KeyError(
                "centered trunk splat requires eye_to_center_splat and depth"
            )
        mask = get_geometry_field(
            geometry, "eye_to_center_splat_mask", scale=route_scale
        )
        size = features.shape[-2:]
        grid = resize_grid(grid, size)
        depth = resize_depth(depth, size)
        if mask is None:
            mask = features.new_ones(features.shape[0], 2, 1, *size)
        else:
            mask = resize_mask(mask, size).to(
                device=features.device, dtype=features.dtype
            )
        source_allow = _stereo_allow_mask(
            geometry, features, scale=route_scale
        )
        source_mask = mask.clamp(0.0, 1.0) * source_allow

        batch, eyes, channels = features.shape[:3]
        eye_routed, eye_valid, eye_support = depth_aware_splat(
            features.reshape(batch * eyes, channels, *size),
            grid.reshape(batch * eyes, *grid.shape[2:]),
            depth.reshape(batch * eyes, 1, *size),
            source_mask.reshape(batch * eyes, 1, *size),
            output_size=size,
            return_support=True,
        )
        routed = eye_routed.reshape(batch, eyes, channels, *size)
        hard_valid = eye_valid.reshape(batch, eyes, 1, *size)
        support = (
            eye_support.clamp(0.0, 1.0) * eye_valid
        ).reshape(batch, eyes, 1, *size)
        return (
            routed,
            support,
            {
                "grid": grid,
                "depth": depth,
                "source_mask": source_mask,
                "hard_valid": hard_valid,
            },
        )

    def _fuse_center(
        self,
        routed: Tensor,
        support: Tensor,
        cross_eye_mode: str,
    ) -> Tuple[Tensor, Tensor, Mapping[str, Tensor]]:
        if cross_eye_mode == "stereo":
            return self.center_fusion(routed, support)
        if cross_eye_mode not in {"target-only", "source-only"}:
            raise ValueError(f"invalid centered cross-eye mode {cross_eye_mode!r}")
        selected = routed if cross_eye_mode == "target-only" else routed.flip(1)
        selected_support = (
            support if cross_eye_mode == "target-only" else support.flip(1)
        )
        zero_features = torch.zeros_like(selected)
        zero_support = torch.zeros_like(selected_support)
        pairs = torch.stack((selected, zero_features), dim=2)
        pair_support = torch.stack((selected_support, zero_support), dim=2)
        batch = routed.shape[0]
        center, center_support, debug = self.center_fusion(
            pairs.reshape(batch * 2, 2, *routed.shape[2:]),
            pair_support.reshape(batch * 2, 2, *support.shape[2:]),
        )
        center = center.reshape(batch, 2, *center.shape[1:])
        center_support = center_support.reshape(
            batch, 2, *center_support.shape[1:]
        )
        return center, center_support, debug

    def _run_center_trunk(self, center_entry: Tensor) -> Tensor:
        per_target = center_entry.ndim == 5
        batch = center_entry.shape[0]
        flattened = _flatten_eyes(center_entry) if per_target else center_entry
        if self.split_scale == 2:
            returned = self.mono.run_pool1_to_h2_compact(flattened)
        else:
            returned = self.mono.run_pool2_to_h4_compact(flattened)
        return _unflatten_eyes(returned, batch) if per_target else returned

    def _return_center_to_eyes(
        self,
        center: Tensor,
        center_support: Tensor,
        geometry: Any,
        reference: Tensor,
    ) -> Tuple[Tensor, Tensor]:
        return_grid = get_geometry_field(
            geometry, "center_to_eye_grid", scale=self.split_scale
        )
        return_mask = get_geometry_field(
            geometry, "center_to_eye_mask", scale=self.split_scale
        )
        if return_grid is None or return_mask is None:
            raise KeyError(
                "centered trunk splat requires center_to_eye_grid and "
                "center_to_eye_mask"
            )
        if center.ndim == 4:
            # Features and support use the same return grid. Concatenating the
            # single support channel folds four former grid-sample launches
            # (two fields x two eyes) into one batched launch.
            returned_with_support, geometric_valid = gather_center_to_eyes(
                torch.cat((center, center_support), dim=1),
                return_grid,
                return_mask,
                eye_size=reference.shape[-2:],
            )
            returned = returned_with_support[:, :, :-1]
            returned_support = returned_with_support[:, :, -1:]
            # Support magnitude remains a fusion confidence, not a second
            # blend gate. Any post-z-winner support opens the center path
            # fully at initialization; exact zero remains a hard local route.
            valid = geometric_valid * (returned_support > 0).to(
                dtype=geometric_valid.dtype
            )
        else:
            size = reference.shape[-2:]
            grid = resize_grid(return_grid, size)
            mask = resize_mask(return_mask, size)
            returned_values = []
            validity = []
            for target_eye in range(2):
                eye_returned, geometric_valid = masked_grid_sample(
                    center[:, target_eye],
                    grid[:, target_eye],
                    mask[:, target_eye],
                )
                eye_support, _ = masked_grid_sample(
                    center_support[:, target_eye],
                    grid[:, target_eye],
                    mask[:, target_eye],
                )
                returned_values.append(eye_returned)
                validity.append(
                    geometric_valid
                    * (eye_support > 0).to(dtype=geometric_valid.dtype)
                )
            returned = torch.stack(returned_values, dim=1)
            valid = torch.stack(validity, dim=1)
        valid = valid * _stereo_allow_mask(
            geometry, reference, scale=self.split_scale
        )
        return returned, valid

    def _decode_from_split(
        self,
        split_feature: Tensor,
        front: Mapping[str, Tensor],
        *,
        return_debug: bool = True,
    ) -> Tuple[Tensor, Dict[str, Tensor]]:
        batch = split_feature.shape[0]
        flattened = _flatten_eyes(split_feature)
        flat_front = _eye_dict_flatten(front)
        decoded: Dict[str, Tensor] = {}
        if self.split_scale == 4:
            h2 = self.mono.decode_h4_to_h2(flattened, flat_front["pool1"])
            decoded["h4"] = flattened
        else:
            h2 = flattened
        if not return_debug:
            rgb = self.mono.decode_h2_to_output_compact(h2, flat_front["input"])
            return _unflatten_eyes(rgb, batch), {}
        rgb, tail = self.mono.decode_h2_to_output(h2, flat_front["input"])
        decoded.update(tail)
        return _unflatten_eyes(rgb, batch), _eye_dict_unflatten(decoded, batch)

    @staticmethod
    def _to_output_size(value: Tensor, size: Tuple[int, int]) -> Tensor:
        batch = value.shape[0]
        resized = F.interpolate(
            _flatten_eyes(value), size=size, mode="nearest"
        )
        return _unflatten_eyes(resized, batch)

    def forward(
        self,
        value: Tensor,
        geometry: Any = None,
        *,
        route_mode: str = "splat",
        gate_override: Optional[float | Tensor] = None,
        cross_eye_modes: Optional[Mapping[str, str]] = None,
        return_debug: bool = False,
    ) -> Tensor | Tuple[Tensor, Mapping[str, Any]]:
        validate_stereo_tensor(value, channels=9)
        if route_mode != "splat":
            raise ValueError("centered trunk models support only splat routing")
        cross_eye_mode = normalize_cross_eye_modes(
            cross_eye_modes, ("centered",)
        )["centered"]
        front = self._encode_front(value)
        split_feature = front[self.split_key]
        routed, support, route_debug = self._route_eyes_to_center(
            split_feature, geometry
        )
        center_entry, center_support, fusion_debug = self._fuse_center(
            routed, support, cross_eye_mode
        )
        center_feature = self._run_center_trunk(center_entry)
        returned, valid = self._return_center_to_eyes(
            center_feature, center_support, geometry, split_feature
        )
        batch = value.shape[0]
        blended_flat, local_flat, learned_open_flat, gate_flat = self.return_blend(
            _flatten_eyes(split_feature),
            _flatten_eyes(returned),
            _flatten_eyes(valid),
            gate_override,
        )
        blended = _unflatten_eyes(blended_flat, batch)
        local = _unflatten_eyes(local_flat, batch)
        learned_open = _unflatten_eyes(learned_open_flat, batch)
        gate = _unflatten_eyes(gate_flat, batch)
        output, decoder_debug = self._decode_from_split(
            blended, front, return_debug=return_debug
        )
        if not return_debug:
            return output
        local_output, _ = self._decode_from_split(local, front)
        output_gate = self._to_output_size(gate, value.shape[-2:])
        output_valid = self._to_output_size(valid, value.shape[-2:])
        return output, {
            "path": f"centered-trunk-h{self.split_scale}",
            "route_mode": route_mode,
            "cross_eye_mode": cross_eye_mode,
            "split_scale": self.split_scale,
            "local": local_output,
            "split_feature": split_feature,
            "routed_eyes": routed,
            "route_support": support,
            "center_entry": center_entry,
            "center_support": center_support,
            "center_feature": center_feature,
            "returned_center": returned,
            "local_feature": local,
            "blended_feature": blended,
            "gate_raw": learned_open,
            "gate_split": gate,
            "valid_mask_split": valid,
            "gate": output_gate,
            "valid_mask": output_valid,
            "decoder": decoder_debug,
            "route": route_debug,
            "fusion": fusion_debug,
        }


class H4H2CenteredTrunkStereoOIDN(CenteredTrunkStereoOIDN):
    """H/4 centering with an optionally compressed H/2 transfer.

    Correspondence, depth-aware splatting, learned eye importance, and the
    return suppressor all operate at H/4.  The single center trunk continues
    through an H/2 decoder without using either eye's ``pool1`` skip.  By
    default its complete 64-channel feature is gathered into both eyes.  A
    narrower ``transfer_channels`` value enables an explicit 1x1 transport
    bottleneck as an optional performance variant.
    """

    centering_scale = 4
    branching_scale = 2

    def __init__(
        self,
        mono: Optional[OIDNBalancedUNet] = None,
        *,
        transfer_channels: Optional[int] = None,
    ):
        # Initialize only the common mono wrapper. Calling the parent
        # CenteredTrunk constructor would register its incompatible H/4 return
        # blend and make the two checkpoint identities accidentally overlap.
        StereoModelBase.__init__(self, mono)
        resolved_transfer_channels = (
            64 if transfer_channels is None else int(transfer_channels)
        )
        if not 1 <= resolved_transfer_channels <= 64:
            raise ValueError("transfer_channels must be in [1,64]")
        self.split_scale = self.branching_scale
        self.route_scale = self.centering_scale
        self.split_key = "pool2"
        self.transfer_channels = resolved_transfer_channels
        self.transfer_compressed = self.transfer_channels < 64
        self.center_fusion = SymmetricCenterFusion(48)
        self.transfer_compress: nn.Module = (
            nn.Conv2d(64, self.transfer_channels, 1)
            if self.transfer_compressed
            else nn.Identity()
        )
        self.transfer_gate = H4H2TransferGate(48)
        self.eye_fusion = nn.Conv2d(32 + self.transfer_channels, 64, 1)

    def _fuse_eye_h2(
        self, pool1: Tensor, returned_transfer: Tensor, gate_h2: Tensor
    ) -> Tensor:
        return F.relu(
            self.eye_fusion(torch.cat((pool1, returned_transfer * gate_h2), dim=1)),
            inplace=True,
        )

    @property
    def center_trunk_scales(self) -> Tuple[int, ...]:
        return (2, 4, 8, 16)

    @property
    def local_skip_scales(self) -> Tuple[int, ...]:
        return (1, 2)

    def _encode_front(self, value: Tensor) -> Dict[str, Tensor]:
        validate_stereo_tensor(value, channels=9)
        batch = value.shape[0]
        encoded = self.mono.encode_to_pool2(_flatten_eyes(value))
        return _eye_dict_unflatten(
            {name: encoded[name] for name in ("input", "pool1", "pool2")},
            batch,
        )

    def _run_center_to_h2(
        self, center_entry: Tensor
    ) -> Tuple[Tensor, Tensor, Tensor]:
        per_target = center_entry.ndim == 5
        batch = center_entry.shape[0]
        flattened = _flatten_eyes(center_entry) if per_target else center_entry
        center_h4 = self.mono.run_pool2_to_h4_compact(flattened)
        center_h2 = self.mono.decode_h4_to_center_h2(center_h4)
        transfer = self.transfer_compress(center_h2)
        if per_target:
            return (
                _unflatten_eyes(center_h4, batch),
                _unflatten_eyes(center_h2, batch),
                _unflatten_eyes(transfer, batch),
            )
        return center_h4, center_h2, transfer

    @staticmethod
    def _gather_center_field_to_eyes(
        center: Tensor,
        geometry: Any,
        reference: Tensor,
        *,
        scale: int,
    ) -> Tuple[Tensor, Tensor]:
        return_grid = get_geometry_field(
            geometry, "center_to_eye_grid", scale=scale
        )
        return_mask = get_geometry_field(
            geometry, "center_to_eye_mask", scale=scale
        )
        if return_grid is None or return_mask is None:
            raise KeyError(
                "H4-to-H2 centered trunk requires center_to_eye_grid and "
                "center_to_eye_mask"
            )
        size = reference.shape[-2:]
        if center.ndim == 4:
            return gather_center_to_eyes(
                center,
                return_grid,
                return_mask,
                eye_size=size,
            )
        grid = resize_grid(return_grid, size)
        mask = resize_mask(return_mask, size)
        returned_values = []
        validity = []
        for target_eye in range(2):
            eye_returned, eye_valid = masked_grid_sample(
                center[:, target_eye],
                grid[:, target_eye],
                mask[:, target_eye],
            )
            returned_values.append(eye_returned)
            validity.append(eye_valid)
        return torch.stack(returned_values, dim=1), torch.stack(validity, dim=1)

    def _decode_h2(
        self,
        h2: Tensor,
        front: Mapping[str, Tensor],
        *,
        return_debug: bool,
    ) -> Tuple[Tensor, Dict[str, Tensor]]:
        batch = h2.shape[0]
        flattened = _flatten_eyes(h2)
        raw_input = _flatten_eyes(front["input"])
        if not return_debug:
            output = self.mono.decode_h2_to_output_compact(flattened, raw_input)
            return _unflatten_eyes(output, batch), {}
        output, decoded = self.mono.decode_h2_to_output(flattened, raw_input)
        return _unflatten_eyes(output, batch), _eye_dict_unflatten(decoded, batch)

    def forward(
        self,
        value: Tensor,
        geometry: Any = None,
        *,
        route_mode: str = "splat",
        gate_override: Optional[float | Tensor] = None,
        cross_eye_modes: Optional[Mapping[str, str]] = None,
        return_debug: bool = False,
    ) -> Tensor | Tuple[Tensor, Mapping[str, Any]]:
        validate_stereo_tensor(value, channels=9)
        if route_mode != "splat":
            raise ValueError("H4-to-H2 centered trunk supports only splat routing")
        cross_eye_mode = normalize_cross_eye_modes(
            cross_eye_modes, ("centered",)
        )["centered"]
        front = self._encode_front(value)
        pool2 = front["pool2"]
        routed, support, route_debug = self._route_eyes_to_center(pool2, geometry)
        center_entry, center_support, fusion_debug = self._fuse_center(
            routed, support, cross_eye_mode
        )
        center_h4, center_h2, transfer = self._run_center_to_h2(center_entry)

        returned_support, support_geometry_valid = self._gather_center_field_to_eyes(
            center_support,
            geometry,
            pool2,
            scale=self.centering_scale,
        )
        h4_allow = _stereo_allow_mask(
            geometry, pool2, scale=self.centering_scale
        )
        h4_valid = (
            support_geometry_valid
            * (returned_support > 0).to(dtype=support_geometry_valid.dtype)
            * h4_allow
        )
        batch = value.shape[0]
        learned_open_flat, gate_h4_flat = self.transfer_gate(
            _flatten_eyes(pool2),
            _flatten_eyes(returned_support),
            _flatten_eyes(h4_valid),
            gate_override,
        )
        learned_open_h4 = _unflatten_eyes(learned_open_flat, batch)
        gate_h4 = _unflatten_eyes(gate_h4_flat, batch)

        pool1 = front["pool1"]
        returned_transfer, transfer_geometry_valid = (
            self._gather_center_field_to_eyes(
                transfer,
                geometry,
                pool1,
                scale=self.branching_scale,
            )
        )
        h2_allow = _stereo_allow_mask(
            geometry, pool1, scale=self.branching_scale
        )
        upsampled_h4_valid = _unflatten_eyes(
            F.interpolate(
                _flatten_eyes(h4_valid),
                size=pool1.shape[-2:],
                mode="nearest",
            ),
            batch,
        )
        valid_h2 = upsampled_h4_valid * transfer_geometry_valid * h2_allow
        gate_h2 = _unflatten_eyes(
            F.interpolate(
                _flatten_eyes(gate_h4),
                size=pool1.shape[-2:],
                mode="nearest",
            ),
            batch,
        )
        gate_h2 = gate_h2 * transfer_geometry_valid * h2_allow

        fused_h2 = _unflatten_eyes(
            self._fuse_eye_h2(
                _flatten_eyes(pool1),
                _flatten_eyes(returned_transfer),
                _flatten_eyes(gate_h2),
            ),
            batch,
        )
        output, decoder_debug = self._decode_h2(
            fused_h2, front, return_debug=return_debug
        )
        if not return_debug:
            return output

        local_h2 = _unflatten_eyes(
            self._fuse_eye_h2(
                _flatten_eyes(pool1),
                torch.zeros_like(_flatten_eyes(returned_transfer)),
                _flatten_eyes(gate_h2),
            ),
            batch,
        )
        local_output, _ = self._decode_h2(local_h2, front, return_debug=False)
        output_gate = self._to_output_size(gate_h2, value.shape[-2:])
        output_valid = self._to_output_size(valid_h2, value.shape[-2:])
        return output, {
            "path": (
                "centered-trunk-h4-h2-compact"
                if self.transfer_compressed
                else "centered-trunk-h4-h2"
            ),
            "route_mode": route_mode,
            "cross_eye_mode": cross_eye_mode,
            "centering_scale": self.centering_scale,
            "branching_scale": self.branching_scale,
            "transfer_channels": self.transfer_channels,
            "transfer_compressed": self.transfer_compressed,
            "local": local_output,
            "split_feature": pool2,
            "pool1": pool1,
            "routed_eyes": routed,
            "route_support": support,
            "center_entry": center_entry,
            "center_support": center_support,
            "center_h4": center_h4,
            "center_feature": center_h2,
            "center_transfer": transfer,
            **(
                {"compact_center_latent": transfer}
                if self.transfer_compressed
                else {}
            ),
            "returned_support_h4": returned_support,
            "returned_center": returned_transfer,
            "local_feature": local_h2,
            "blended_feature": fused_h2,
            "gate_raw_h4": learned_open_h4,
            "gate_h4": gate_h4,
            "gate_split": gate_h2,
            "valid_mask_split": valid_h2,
            "gate": output_gate,
            "valid_mask": output_valid,
            "decoder": decoder_debug,
            "route": route_debug,
            "fusion": fusion_debug,
        }


class PreActivationH4H2CenteredTrunkStereoOIDN(H4H2CenteredTrunkStereoOIDN):
    """H4→H2-PA: gather signed center preactivations before the H2 ReLU.

    Reuses both slices of official dec_conv2a and all of dec_conv2b. Only
    the center-input linear term is shared; bias, pool1, and both nonlinear
    stages stay in eye coordinates. This is NOT an exact mono fallback:
    convolution and spatial warping do not generally commute.
    """

    def __init__(self, mono: Optional[OIDNBalancedUNet] = None):
        StereoModelBase.__init__(self, mono)
        self.split_scale = self.branching_scale
        self.route_scale = self.centering_scale
        self.split_key = "pool2"
        self.transfer_channels = 64
        self.transfer_compressed = False
        self.center_fusion = SymmetricCenterFusion(48)
        self.transfer_compress = nn.Identity()
        # Keep routing/gating unchanged to isolate the preactivation design.
        self.transfer_gate = H4H2TransferGate(48)

    def _run_center_to_h2(
        self, center_entry: Tensor
    ) -> Tuple[Tensor, Tensor, Tensor]:
        per_target = center_entry.ndim == 5
        batch = center_entry.shape[0]
        flattened = _flatten_eyes(center_entry) if per_target else center_entry
        center_h4 = self.mono.run_pool2_to_h4_compact(flattened)
        # Do not apply bias, ReLU, or dec_conv2b before transport.
        preactivation = F.conv2d(
            self.mono._upsample(center_h4),
            self.mono.dec_conv2a.weight[:, :96],
            bias=None,
            padding=1,
        )
        if per_target:
            center_h4 = _unflatten_eyes(center_h4, batch)
            preactivation = _unflatten_eyes(preactivation, batch)
        return center_h4, preactivation, preactivation

    def _fuse_eye_h2(
        self, pool1: Tensor, returned_transfer: Tensor, gate_h2: Tensor
    ) -> Tensor:
        local = F.conv2d(
            pool1, self.mono.dec_conv2a.weight[:, 96:],
            bias=self.mono.dec_conv2a.bias, padding=1,
        )
        activated = F.relu(local + returned_transfer * gate_h2)
        return F.relu(self.mono.dec_conv2b(activated), inplace=True)

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        result = super().forward(*args, **kwargs)
        if isinstance(result, tuple):
            output, debug = result
            debug = dict(debug)
            debug["path"] = "centered-trunk-h4-h2-pa"
            debug["transfer_semantics"] = "signed-preactivation-without-bias"
            return output, debug
        return result


class CompactH4H2CenteredTrunkStereoOIDN(H4H2CenteredTrunkStereoOIDN):
    """Compressed H4-to-H2 transport variant with ``C_t < 64``."""

    def __init__(
        self,
        mono: Optional[OIDNBalancedUNet] = None,
        *,
        transfer_channels: int = 16,
    ):
        if not 1 <= int(transfer_channels) < 64:
            raise ValueError("compact transfer_channels must be in [1,63]")
        super().__init__(mono, transfer_channels=int(transfer_channels))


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
CenteredTrunkOIDN = CenteredTrunkStereoOIDN
H4H2CenteredTrunkOIDN = H4H2CenteredTrunkStereoOIDN
CompactH4H2CenteredTrunkOIDN = CompactH4H2CenteredTrunkStereoOIDN
CombinedStereoOIDN = ComposedStereoOIDN


__all__ = [
    "AdapterStereoOIDN",
    "CROSS_EYE_MODE_OPTIONS",
    "CenteredFeatureStereoOIDN",
    "CenteredStereoOIDN",
    "CenteredTrunkOIDN",
    "CenteredTrunkStereoOIDN",
    "H4H2CenteredTrunkOIDN",
    "H4H2CenteredTrunkStereoOIDN",
    "PreActivationH4H2CenteredTrunkStereoOIDN",
    "CompactH4H2CenteredTrunkOIDN",
    "CompactH4H2CenteredTrunkStereoOIDN",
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
