"""Standalone paired Stereo-EpiNAFNet and reproducible model factory."""

from dataclasses import asdict, dataclass, replace

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .affinity_head import StereoAffinityKernelHead
from .epinaf_blocks import LayerNorm2d, SimpleGate, validate_cross_eye_mode
from .epipolar_attention import GeometryGuidedEpipolarAttention
from .epipolar_geometry import GEOMETRY_SCHEMA, EpipolarGeometry


MODEL_ID = "stereo-epinaf-affinity-v1"


@dataclass(frozen=True)
class EpiNAFConfig:
    widths: tuple[int, int, int, int] = (32, 48, 64, 96)
    enc_blocks: tuple[int, int, int, int] = (1, 2, 2, 2)
    dec_blocks: tuple[int, int, int] = (1, 1, 1)
    epipolar_enc_scales: tuple[int, ...] = (4, 8, 16)
    epipolar_dec_scales: tuple[int, ...] = (4,)
    window_radius: int = 2
    embed_dim: int = 8
    use_residual: bool = True
    activation_checkpointing: bool = False
    num_heads: int = 4
    step: float = 1.0
    geo_hidden: int = 16
    hidden_channels: int = 48
    residual_bound: float = 0.25
    preset: str = "balanced"
    tlc_patch_size: tuple[int, int] | None = None
    fp32_attention_sampling: bool = False

    @classmethod
    def from_preset(cls, name):
        if name == "balanced":
            return cls()
        if name == "fast":
            return cls(widths=(24, 32, 48, 64), enc_blocks=(1, 1, 2, 2), epipolar_dec_scales=(), preset=name)
        raise ValueError(f"unknown EpiNAF preset {name!r}; expected 'balanced' or 'fast'")

    def config_to_dict(self):
        return asdict(self)

    @classmethod
    def from_config_dict(cls, values):
        values = dict(values)
        for key in ("widths", "enc_blocks", "dec_blocks", "epipolar_enc_scales", "epipolar_dec_scales", "tlc_patch_size"):
            if values.get(key) is not None:
                values[key] = tuple(values[key])
        return replace(cls.from_preset(values.get("preset", "balanced")), **values)


def _box_average_axis(value, size, axis):
    """Centered box integral along one axis, normalized over in-bounds area."""
    if size == 1:
        return value
    value = value.transpose(axis, -1)
    length = value.shape[-1]
    centers = torch.arange(length, device=value.device)
    start = centers - size // 2
    end = start + size
    left, right = start.clamp(0, length), end.clamp(0, length)
    integral = F.pad(value.cumsum(dim=-1), (1, 0))
    total = integral.index_select(-1, right) - integral.index_select(-1, left)
    count = right - left
    if size % 2 == 0:
        # A centered even-width box covers half a pixel at either end. Average
        # the two neighboring integer integrals, including their support areas.
        left_next, right_next = (start + 1).clamp(0, length), (end + 1).clamp(0, length)
        total = total + (integral.index_select(-1, right_next) - integral.index_select(-1, left_next))
        count = count + (right_next - left_next)
    return (total / count).transpose(axis, -1)


class NAFBlock(nn.Module):
    def __init__(self, channels, scale=2):
        super().__init__()
        self.scale = scale
        self.tlc_window: tuple[int, int] | None = None
        self.norm1 = LayerNorm2d(channels)
        self.expand = nn.Conv2d(channels, 2 * channels, 1)
        self.depthwise = nn.Conv2d(2 * channels, 2 * channels, 3, padding=1, groups=2 * channels)
        self.gate = SimpleGate()
        self.channel_attention = nn.Conv2d(channels, channels, 1)
        self.project = nn.Conv2d(channels, channels, 1)
        self.norm2 = LayerNorm2d(channels)
        self.ffn_in = nn.Conv2d(channels, 2 * channels, 1)
        self.ffn_out = nn.Conv2d(channels, channels, 1)
        self.beta = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def _channel_pool(self, features):
        h, w = features.shape[-2:]
        if self.tlc_window is None:
            return features.mean(dim=(2, 3), keepdim=True)
        kh, kw = self.tlc_window
        if h <= kh and w <= kw:
            return features.mean(dim=(2, 3), keepdim=True)
        pooled = _box_average_axis(features.float(), min(w, kw), -1)
        return _box_average_axis(pooled, min(h, kh), -2).to(features.dtype)

    def forward(self, value):
        features = self.gate(self.depthwise(self.expand(self.norm1(value))))
        channel_weight = self.channel_attention(self._channel_pool(features))
        update = self.project(features * channel_weight)
        value = value + self.beta.to(value.dtype) * update
        update = self.ffn_out(self.gate(self.ffn_in(self.norm2(value))))
        return value + self.gamma.to(value.dtype) * update


class StereoEpiNAFNet(nn.Module):
    model_id = MODEL_ID
    encoder_scales = (2, 4, 8, 16)
    decoder_scales = (8, 4, 2)

    def __init__(self, config: EpiNAFConfig | None = None):
        super().__init__()
        self.config = config = config if config is not None else EpiNAFConfig()
        if len(config.widths) != 4 or any(type(width) is not int or width < 1 for width in config.widths):
            raise ValueError("expected four positive integer widths")
        if (
            len(config.enc_blocks) != 4 or len(config.dec_blocks) != 3
            or any(type(count) is not int or count < 0 for count in (*config.enc_blocks, *config.dec_blocks))
        ):
            raise ValueError("expected four encoder and three decoder block counts, all nonnegative integers")
        for scales, supported in ((config.epipolar_enc_scales, self.encoder_scales), (config.epipolar_dec_scales, self.decoder_scales)):
            if len(set(scales)) != len(scales) or any(scale not in supported for scale in scales):
                raise ValueError(f"attention scales must be unique and drawn from {supported}")
        self.activation_checkpointing = config.activation_checkpointing
        self.attention_scales = tuple(sorted(set(config.epipolar_enc_scales) | set(config.epipolar_dec_scales)))
        widths = config.widths
        self.unshuffle = nn.PixelUnshuffle(2)
        self.stem = nn.Conv2d(36, widths[0], 3, padding=1)
        self.encoders = nn.ModuleList(
            nn.Sequential(*(NAFBlock(width, scale) for _ in range(count)))
            for width, count, scale in zip(widths, config.enc_blocks, self.encoder_scales)
        )
        self.downsamplers = nn.ModuleList(nn.Conv2d(a, b, 2, stride=2) for a, b in zip(widths, widths[1:]))
        self.upsamplers = nn.ModuleList(
            nn.Sequential(nn.Conv2d(a, 4 * b, 1), nn.PixelShuffle(2))
            for a, b in zip(reversed(widths[1:]), reversed(widths[:-1]))
        )
        self.decoders = nn.ModuleList(
            nn.Sequential(*(NAFBlock(width, scale) for _ in range(count)))
            for width, count, scale in zip(reversed(widths[:-1]), config.dec_blocks, self.decoder_scales)
        )
        scale_width = dict(zip(self.encoder_scales, widths))

        def attention(scales):
            return nn.ModuleDict({
                str(scale): GeometryGuidedEpipolarAttention(
                    scale_width[scale], num_heads=config.num_heads, window_radius=config.window_radius,
                    step=config.step, geo_hidden=config.geo_hidden,
                    fp32_sampling=config.fp32_attention_sampling,
                )
                for scale in scales
            })

        self.encoder_attention = attention(config.epipolar_enc_scales)
        self.decoder_attention = attention(config.epipolar_dec_scales)
        self.affinity_head = StereoAffinityKernelHead(
            widths[0], embed_dim=config.embed_dim, hidden_channels=config.hidden_channels,
            use_residual=config.use_residual, residual_bound=config.residual_bound,
        )
        self.set_tlc_patch_size(config.tlc_patch_size)

    def set_tlc_patch_size(self, patch_size: tuple[int, int] | None):
        """Set the training viewport used for local inference pooling."""
        if patch_size is not None:
            patch_size = tuple(patch_size)
            if len(patch_size) != 2 or any(type(size) is not int or size < 1 for size in patch_size):
                raise ValueError("TLC patch size must contain two positive integers")
        self.config = replace(self.config, tlc_patch_size=patch_size)
        for stages in (self.encoders, self.decoders):
            for stage in stages:
                for block in stage:
                    block.tlc_window = (
                        tuple(max(1, size // block.scale) for size in patch_size)
                        if patch_size is not None else None
                    )

    def _run(self, module, *args, **kwargs):
        if self.activation_checkpointing and self.training and torch.is_grad_enabled():
            return checkpoint(module, *args, use_reentrant=False, **kwargs)
        return module(*args, **kwargs)

    def _validate_geometry(self, geometry, value):
        b, _, _, h, w = value.shape
        if not isinstance(geometry, EpipolarGeometry) or geometry.schema != GEOMETRY_SCHEMA:
            raise ValueError(f"stereo mode requires {GEOMETRY_SCHEMA} geometry")
        if geometry.image_size != (h, w):
            raise ValueError("geometry image size does not match the input")
        for scale in (1, *self.attention_scales):
            if scale not in geometry.levels:
                raise ValueError(f"geometry is missing scale {scale}")
            level = geometry.levels[scale]
            grid_shape = (b, 2, h // scale, w // scale, 2)
            map_shape = (b, 2, 1, h // scale, w // scale)
            expected = {
                "grid": grid_shape, "epipolar_dir": grid_shape, "valid": map_shape,
                "target_depth": map_shape, "predicted_other_depth": map_shape,
                "other_depth": map_shape, "other_surface_valid": map_shape,
            }
            if level.reflection_grid is not None or level.reflection_valid is not None:
                expected.update(reflection_grid=grid_shape, reflection_valid=map_shape)
            for name, shape in expected.items():
                field = getattr(level, name)
                if field is None or field.shape != shape or field.device != value.device or field.dtype != torch.float32:
                    raise ValueError(f"scale {scale} {name} must be FP32 with shape {shape} on the input device")

    def forward(self, value, geometry=None, *, return_debug=False, cross_eye_mode="stereo"):
        validate_cross_eye_mode(cross_eye_mode)
        if value.ndim != 5 or value.shape[1:3] != (2, 9) or not value.shape[0]:
            raise ValueError("value must be [B,2,9,H,W]")
        h, w = value.shape[-2:]
        if min(h, w) < 16 or h % 16 or w % 16:
            raise ValueError("image dimensions must be positive multiples of 16")
        levels = {}
        normals = {}
        source_valids = {}
        pair_shape = value.shape[:2]
        # Sanitize before the stem so non-finite pixels in one eye cannot poison
        # shared backbone parameters via convolution, spatial mean, or backward().
        raw_finite = torch.isfinite(value)
        clean_value = torch.where(raw_finite, value, 0.0)
        input_pixel_valid = raw_finite.all(dim=2, keepdim=True)
        if cross_eye_mode == "stereo":
            self._validate_geometry(geometry, value)
            levels = geometry.levels
            world_normals = clean_value[:, :, 6:9].float().flatten(0, 1) * 2.0 - 1.0
            world_normals = torch.where(input_pixel_valid.flatten(0, 1), world_normals, 0.0)
            invalid_map = (~input_pixel_valid).float().flatten(0, 1)
            for scale in self.attention_scales:
                normals[scale] = F.interpolate(
                    world_normals, size=(h // scale, w // scale), mode="nearest-exact",
                ).unflatten(0, pair_shape)
                # A downsampled source cell is valid only if all full-res pixels in
                # its block were finite, preventing corrupt-eye bias leakage.
                source_valids[scale] = (
                    F.max_pool2d(invalid_map, kernel_size=scale, stride=scale) == 0.0
                ).unflatten(0, pair_shape)
        debug = {"encoder_attention": {}, "decoder_attention": {}}

        def attend(features, modules, scale, path):
            if str(scale) not in modules:
                return features
            result = self._run(
                modules[str(scale)], features.unflatten(0, pair_shape), levels.get(scale),
                normals=normals.get(scale), source_valid=source_valids.get(scale),
                cross_eye_mode=cross_eye_mode, return_debug=return_debug,
            )
            if return_debug:
                result, debug[path][scale] = result
            return result.flatten(0, 1)

        raw_unshuffled = self.unshuffle(clean_value.flatten(0, 1))
        features = self.stem(raw_unshuffled)
        skips = []
        for index, (scale, encoder) in enumerate(zip(self.encoder_scales, self.encoders)):
            features = self._run(encoder, features)
            features = attend(features, self.encoder_attention, scale, "encoder_attention")
            if index < len(self.downsamplers):
                skips.append(features)
                features = self.downsamplers[index](features)
        for scale, upsample, decoder, skip in zip(self.decoder_scales, self.upsamplers, self.decoders, reversed(skips)):
            features = self._run(decoder, upsample(features) + skip)
            features = attend(features, self.decoder_attention, scale, "decoder_attention")
        output = self._run(
            self.affinity_head, features.unflatten(0, pair_shape), clean_value, levels.get(1),
            cross_eye_mode=cross_eye_mode, raw_finite=raw_finite, raw_unshuffled=raw_unshuffled,
        )
        return (output, debug) if return_debug else output


def build_epinaf_model(preset="balanced", *, seed=None, **overrides) -> StereoEpiNAFNet:
    """Build an independent model without consulting the official OIDN registry."""
    config = replace(EpiNAFConfig.from_preset(preset), **overrides)
    if seed is None:
        return StereoEpiNAFNet(config)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return StereoEpiNAFNet(config)
