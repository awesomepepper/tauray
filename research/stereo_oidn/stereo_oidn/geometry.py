"""Geometry contracts shared by the stereo OIDN research paths.

All sampling grids use the :func:`torch.nn.functional.grid_sample` convention:
``[..., 0]`` is normalized x, ``[..., 1]`` is normalized y, and
``align_corners=False``.  A grid indexed by target eye stores the coordinate in
the *other* eye from which that target pixel gathers.

The renderer can provide exact maps at one or more resolutions.  A field may
therefore be either a tensor or a mapping keyed by an integer divisor (``8``),
``"8"``, ``"h8"`` or ``"1/8"``.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any, Mapping, Optional, Sequence, Tuple

import torch
from torch import Tensor
import torch.nn.functional as F


GridField = Optional[Tensor | Mapping[Any, Tensor]]


@dataclass(frozen=True)
class StereoPadInfo:
    """Right/bottom padding metadata for an aligned stereo core call."""

    original_size: Tuple[int, int]
    padded_size: Tuple[int, int]

    @property
    def padding(self) -> Tuple[int, int]:
        return (
            self.padded_size[0] - self.original_size[0],
            self.padded_size[1] - self.original_size[1],
        )

    @property
    def is_aligned(self) -> bool:
        return self.original_size == self.padded_size


@dataclass
class GeometryBundle:
    """Per-frame stereo correspondence data.

    Tensor shapes use a leading ``[B, 2, ...]`` eye layout.

    ``target_to_source_grid``
        Target-eye pixel to other-eye source coordinate, ``[B,2,H,W,2]``.
    ``target_to_source_mask``
        Hard or soft validity, ``[B,2,1,H,W]``.
    ``eye_to_center_grid``
        Exact centered-space gather grids.  For each eye, a centered target
        pixel stores a coordinate in that eye.
    ``center_to_eye_grid``
        Exact return grids.  For each eye target pixel, stores a coordinate in
        centered space.
    ``eye_to_center_splat``
        Forward maps used by depth-aware splatting.  Each eye source pixel
        stores its destination coordinate in centered space.
    ``depth``
        Positive depth used for the centered z winner, ``[B,2,1,H,W]``.
    ``stereo_safe_mask``
        Optional renderer-owned allow mask, ``[B,2,1,H,W]``.  Zero always
        disables stereo transfer, independently of a learned gate override.
    ``risk_mask``
        Optional renderer-owned deny mask, ``[B,2,1,H,W]``.  One always
        disables stereo transfer.  This is the intended hook for unreliable
        low-roughness reflection, transmission, disocclusion, and similar
        view-dependent transport.
    """

    target_to_source_grid: GridField = None
    target_to_source_mask: GridField = None
    eye_to_center_grid: GridField = None
    eye_to_center_mask: GridField = None
    center_to_eye_grid: GridField = None
    center_to_eye_mask: GridField = None
    eye_to_center_splat: GridField = None
    eye_to_center_splat_mask: GridField = None
    depth: GridField = None
    gate_features: GridField = None
    stereo_safe_mask: GridField = None
    risk_mask: GridField = None

    def clone(self) -> "GeometryBundle":
        """Deep-clone tensor fields, including dynamically attached metadata."""

        field_names = {field.name for field in fields(self)}
        result = GeometryBundle(
            **{
                name: _clone_geometry_value(getattr(self, name))
                for name in field_names
            }
        )
        for name, value in self.__dict__.items():
            if name not in field_names:
                setattr(result, name, _clone_geometry_value(value))
        return result

    def swapped(self) -> "GeometryBundle":
        """Return the geometry accompanying a left/right input swap."""

        field_names = {field.name for field in fields(self)}
        result = GeometryBundle(
            **{
                name: _swap_geometry_value(getattr(self, name))
                for name in field_names
            }
        )
        for name, value in self.__dict__.items():
            if name not in field_names:
                setattr(result, name, _swap_geometry_value(value))
        return result

    @classmethod
    def identity(
        cls,
        batch: int,
        height: int,
        width: int,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float32,
        depth: float = 1.0,
    ) -> "GeometryBundle":
        """Create identity maps with every correspondence valid."""

        grid = identity_grid(batch, height, width, device=device, dtype=dtype)
        eye_grid = grid[:, None].expand(-1, 2, -1, -1, -1).clone()
        mask = torch.ones(
            batch, 2, 1, height, width, device=device, dtype=dtype
        )
        depth_tensor = torch.full_like(mask, depth)
        return cls(
            target_to_source_grid=eye_grid,
            target_to_source_mask=mask,
            eye_to_center_grid=eye_grid.clone(),
            eye_to_center_mask=mask.clone(),
            center_to_eye_grid=eye_grid.clone(),
            center_to_eye_mask=mask.clone(),
            eye_to_center_splat=eye_grid.clone(),
            eye_to_center_splat_mask=mask.clone(),
            depth=depth_tensor,
            stereo_safe_mask=mask.clone(),
            risk_mask=torch.zeros_like(mask),
        )

    @classmethod
    def invalid(
        cls,
        batch: int,
        height: int,
        width: int,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> "GeometryBundle":
        """Create identity coordinates whose validity masks are all zero."""

        bundle = cls.identity(
            batch, height, width, device=device, dtype=dtype
        )
        zero = torch.zeros(
            batch, 2, 1, height, width, device=device, dtype=dtype
        )
        bundle.target_to_source_mask = zero
        bundle.eye_to_center_mask = zero.clone()
        bundle.center_to_eye_mask = zero.clone()
        bundle.eye_to_center_splat_mask = zero.clone()
        bundle.stereo_safe_mask = zero.clone()
        return bundle


def validate_stereo_tensor(value: Tensor, channels: Optional[int] = None) -> None:
    """Validate the common ``[B,2,C,H,W]`` stereo tensor contract."""

    if value.ndim != 5:
        raise ValueError(
            f"expected a [B,2,C,H,W] tensor, received shape {tuple(value.shape)}"
        )
    if value.shape[1] != 2:
        raise ValueError(f"expected exactly two eyes, received {value.shape[1]}")
    if channels is not None and value.shape[2] != channels:
        raise ValueError(
            f"expected {channels} channels, received {value.shape[2]}"
        )


def swap_eye_tensor(value: Tensor) -> Tensor:
    """Swap the eye dimension of a geometry or image tensor."""

    if value.ndim < 2 or value.shape[1] != 2:
        raise ValueError(
            "eye-swappable tensors must have an eye dimension of length two"
        )
    return value.flip(1)


def identity_grid(
    batch: int,
    height: int,
    width: int,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Return an ``align_corners=False`` identity grid."""

    if height <= 0 or width <= 0:
        raise ValueError("grid dimensions must be positive")
    y = (torch.arange(height, device=device, dtype=dtype) + 0.5) * (
        2.0 / height
    ) - 1.0
    x = (torch.arange(width, device=device, dtype=dtype) + 0.5) * (
        2.0 / width
    ) - 1.0
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    grid = torch.stack((xx, yy), dim=-1)
    return grid.unsqueeze(0).expand(batch, -1, -1, -1).clone()


def get_geometry_field(
    geometry: GeometryBundle | Mapping[str, Any] | None,
    name: str,
    *,
    scale: Optional[int] = None,
) -> Optional[Tensor]:
    """Read a possibly multi-resolution field from a geometry object."""

    if geometry is None:
        return None
    if isinstance(geometry, Mapping):
        value = geometry.get(name)
    else:
        value = getattr(geometry, name, None)
    if value is None:
        return None
    if isinstance(value, Tensor):
        return value
    if not isinstance(value, Mapping):
        raise TypeError(f"geometry field {name!r} must be a tensor or mapping")
    if scale is None:
        for key in (1, "1", "h1", "1/1"):
            if key in value:
                return value[key]
        if len(value) == 1:
            return next(iter(value.values()))
        raise KeyError(f"geometry field {name!r} requires an explicit scale")
    candidates = (scale, str(scale), f"h{scale}", f"1/{scale}")
    for key in candidates:
        if key in value:
            return value[key]
    raise KeyError(
        f"geometry field {name!r} has no entry for scale 1/{scale}"
    )


def resize_grid(grid: Tensor, size: Tuple[int, int]) -> Tensor:
    """Resize a normalized sampling/forward grid without changing coordinates."""

    if grid.ndim == 4 and grid.shape[-1] == 2:
        if grid.shape[1:3] == size:
            return grid
        channels = grid.permute(0, 3, 1, 2)
        channels = F.interpolate(
            channels, size=size, mode="bilinear", align_corners=False
        )
        return channels.permute(0, 2, 3, 1)
    if grid.ndim == 5 and grid.shape[1] == 2 and grid.shape[-1] == 2:
        batch = grid.shape[0]
        flat = grid.reshape(batch * 2, *grid.shape[2:])
        flat = resize_grid(flat, size)
        return flat.reshape(batch, 2, size[0], size[1], 2)
    raise ValueError(
        "grid must have shape [B,H,W,2] or [B,2,H,W,2], got "
        f"{tuple(grid.shape)}"
    )


def resize_mask(mask: Tensor, size: Tuple[int, int]) -> Tensor:
    """Resize an eye mask with nearest-neighbour semantics."""

    if mask.ndim == 4:
        if mask.shape[-2:] == size:
            return mask
        return F.interpolate(mask.float(), size=size, mode="nearest").to(mask.dtype)
    if mask.ndim == 5 and mask.shape[1] == 2:
        batch, eyes, channels = mask.shape[:3]
        flat = mask.reshape(batch * eyes, channels, *mask.shape[-2:])
        flat = resize_mask(flat, size)
        return flat.reshape(batch, eyes, channels, *size)
    raise ValueError(
        "mask must have shape [B,C,H,W] or [B,2,C,H,W], got "
        f"{tuple(mask.shape)}"
    )


def resize_depth(depth: Tensor, size: Tuple[int, int]) -> Tensor:
    """Resize depth without averaging foreground and background surfaces."""

    return resize_mask(depth, size)


_GRID_FIELD_NAMES = frozenset(
    {
        "target_to_source_grid",
        "eye_to_center_grid",
        "center_to_eye_grid",
        "eye_to_center_splat",
    }
)
_CONSERVATIVE_FIELD_NAMES = frozenset(
    {
        "target_to_source_mask",
        "eye_to_center_mask",
        "center_to_eye_mask",
        "eye_to_center_splat_mask",
        "stereo_safe_mask",
        "target_to_source_tap_validity",
    }
)
_AVERAGE_FIELD_NAMES = frozenset(
    {
        "gate_features",
        "target_to_source_confidence",
        "target_to_source_coverage",
        "target_to_source_tap_weights",
    }
)


def _clone_geometry_value(value: Any) -> Any:
    if isinstance(value, Tensor):
        return value.clone()
    if isinstance(value, Mapping):
        return {key: _clone_geometry_value(item) for key, item in value.items()}
    return value


def _swap_geometry_value(value: Any) -> Any:
    if isinstance(value, Tensor):
        if value.ndim >= 2 and value.shape[1] == 2:
            return value.flip(1)
        return value.clone()
    if isinstance(value, Mapping):
        return {key: _swap_geometry_value(item) for key, item in value.items()}
    return value


def _scale_from_key(key: Any) -> Optional[int]:
    if isinstance(key, int):
        return key if key > 0 else None
    text = str(key)
    if text.startswith("h"):
        text = text[1:]
    elif text.startswith("1/"):
        text = text[2:]
    try:
        scale = int(text)
    except ValueError:
        return None
    return scale if scale > 0 else None


def _grid_size(grid: Tensor) -> Tuple[int, int]:
    if grid.ndim == 4 and grid.shape[-1] == 2:
        return int(grid.shape[1]), int(grid.shape[2])
    if grid.ndim == 5 and grid.shape[1] == 2 and grid.shape[-1] == 2:
        return int(grid.shape[2]), int(grid.shape[3])
    raise ValueError(f"grid field has invalid shape {tuple(grid.shape)}")


def _field_size(value: Tensor, *, grid: bool) -> Tuple[int, int]:
    return _grid_size(value) if grid else (int(value.shape[-2]), int(value.shape[-1]))


def _pad_channel_field(
    value: Tensor, size: Tuple[int, int], fill: float
) -> Tensor:
    old_h, old_w = value.shape[-2:]
    new_h, new_w = size
    if new_h < old_h or new_w < old_w:
        raise ValueError("padding target cannot be smaller than the field")
    if (old_h, old_w) == size:
        return value.clone()
    return F.pad(
        value,
        (0, new_w - old_w, 0, new_h - old_h),
        mode="constant",
        value=fill,
    )


def _pad_and_remap_grid(grid: Tensor, size: Tuple[int, int]) -> Tensor:
    """Pad a target-domain grid and remap valid coordinates to a larger source."""

    old_h, old_w = _grid_size(grid)
    new_h, new_w = size
    if new_h < old_h or new_w < old_w:
        raise ValueError("padding target cannot be smaller than the grid")
    if (old_h, old_w) == size:
        return grid.clone()

    finite_and_inside = torch.isfinite(grid).all(dim=-1, keepdim=True) & (
        grid.abs() <= 1.0
    ).all(dim=-1, keepdim=True)
    scale = grid.new_tensor((old_w / new_w, old_h / new_h))
    remapped = (grid + 1.0) * scale - 1.0
    remapped = torch.where(finite_and_inside, remapped, grid)
    if grid.ndim == 5:
        output = grid.new_full(
            (grid.shape[0], grid.shape[1], new_h, new_w, 2), 2.0
        )
        output[:, :, :old_h, :old_w] = remapped
    else:
        output = grid.new_full((grid.shape[0], new_h, new_w, 2), 2.0)
        output[:, :old_h, :old_w] = remapped
    return output


def _padded_field_value(
    name: str,
    value: Tensor,
    original_size: Tuple[int, int],
    padded_size: Tuple[int, int],
    *,
    scale: Optional[int] = None,
) -> Tensor:
    is_grid = name in _GRID_FIELD_NAMES
    current_size = _field_size(value, grid=is_grid)
    if scale is None:
        if current_size != original_size:
            return value.clone()
        target_size = padded_size
    else:
        target_size = (
            (padded_size[0] + scale - 1) // scale,
            (padded_size[1] + scale - 1) // scale,
        )
        expected_original = (
            (original_size[0] + scale - 1) // scale,
            (original_size[1] + scale - 1) // scale,
        )
        if current_size != expected_original:
            return value.clone()

    if is_grid:
        return _pad_and_remap_grid(value, target_size)
    if name == "risk_mask":
        fill = 1.0
    elif name == "depth":
        fill = float("inf") if value.is_floating_point() else 0.0
    else:
        fill = 0.0
    return _pad_channel_field(value, target_size, fill)


def _pad_geometry_value(
    name: str,
    value: Any,
    original_size: Tuple[int, int],
    padded_size: Tuple[int, int],
) -> Any:
    if isinstance(value, Tensor):
        return _padded_field_value(name, value, original_size, padded_size)
    if isinstance(value, Mapping):
        result: dict[Any, Any] = {}
        for key, item in value.items():
            if not isinstance(item, Tensor):
                result[key] = _clone_geometry_value(item)
                continue
            result[key] = _padded_field_value(
                name,
                item,
                original_size,
                padded_size,
                scale=_scale_from_key(key),
            )
        return result
    return value


def pad_geometry_bundle(
    geometry: Optional[GeometryBundle],
    original_size: Tuple[int, int],
    padded_size: Tuple[int, int],
) -> Optional[GeometryBundle]:
    """Clone and right/bottom-pad a geometry bundle without mutating it."""

    if geometry is None:
        return None
    field_names = {field.name for field in fields(geometry)}
    result = GeometryBundle(
        **{
            name: _pad_geometry_value(
                name, getattr(geometry, name), original_size, padded_size
            )
            for name in field_names
        }
    )
    for name, value in geometry.__dict__.items():
        if name not in field_names:
            setattr(
                result,
                name,
                _pad_geometry_value(name, value, original_size, padded_size),
            )
    return result


def pad_stereo_to_alignment(
    value: Tensor,
    geometry: Optional[GeometryBundle],
    *,
    alignment: int = 16,
) -> Tuple[Tensor, Optional[GeometryBundle], StereoPadInfo]:
    """Clone/pad stereo input and geometry to an aligned core resolution.

    Padding is added only at the right and bottom.  Valid normalized grid
    coordinates are converted from the original source extent to the padded
    source extent under ``align_corners=False``.  Invalid coordinates remain
    invalid, and every newly introduced target pixel is invalid.
    """

    validate_stereo_tensor(value)
    if alignment <= 0:
        raise ValueError("alignment must be positive")
    original = (int(value.shape[-2]), int(value.shape[-1]))
    padded = tuple(
        ((extent + alignment - 1) // alignment) * alignment
        for extent in original
    )
    info = StereoPadInfo(original, (int(padded[0]), int(padded[1])))
    padded_value = _pad_channel_field(value, info.padded_size, 0.0)
    padded_geometry = pad_geometry_bundle(
        geometry, info.original_size, info.padded_size
    )
    return padded_value, padded_geometry, info


def crop_stereo_tensor(value: Tensor, pad: StereoPadInfo) -> Tensor:
    """Crop a channel-first tensor back to its pre-padding resolution."""

    if value.shape[-2:] != pad.padded_size:
        raise ValueError(
            f"tensor has spatial size {tuple(value.shape[-2:])}, expected "
            f"{pad.padded_size}"
        )
    height, width = pad.original_size
    return value[..., :height, :width]


def crop_top_level_debug(
    debug: Mapping[str, Any], pad: StereoPadInfo
) -> dict[str, Any]:
    """Crop only full-resolution tensor entries in a top-level debug mapping."""

    result: dict[str, Any] = {}
    for name, value in debug.items():
        if isinstance(value, Tensor) and value.shape[-2:] == pad.padded_size:
            result[name] = value[..., : pad.original_size[0], : pad.original_size[1]]
        else:
            result[name] = value
    return result


def _flatten_channel_field(value: Tensor) -> Tuple[Tensor, Tuple[int, ...]]:
    if value.ndim == 4:
        return value, tuple(value.shape)
    if value.ndim == 5 and value.shape[1] == 2:
        shape = tuple(value.shape)
        return value.reshape(shape[0] * shape[1], shape[2], *shape[-2:]), shape
    raise ValueError(f"channel field has invalid shape {tuple(value.shape)}")


def _restore_channel_field(
    value: Tensor, original_shape: Tuple[int, ...], size: Tuple[int, int]
) -> Tensor:
    if len(original_shape) == 4:
        return value
    return value.reshape(original_shape[0], original_shape[1], original_shape[2], *size)


def _pool_to_size(value: Tensor, size: Tuple[int, int], mode: str) -> Tensor:
    """Pool to ``size`` while keeping aligned pyramids ONNX-exportable.

    Training inputs are padded to a multiple of 16 before the geometry
    pyramid is built, so its H/2, H/4, H/8 and H/16 levels are exact integer
    reductions.  Fixed-kernel pooling exports cleanly to ONNX, whereas
    PyTorch's adaptive max-pool exporter cannot recover the input size from
    this traced geometry path.  The adaptive fallback preserves the original
    ceil-partition semantics for callers that materialize an unpadded odd
    resolution directly.
    """

    input_size = tuple(int(dim) for dim in value.shape[-2:])
    output_size = tuple(int(dim) for dim in size)
    if input_size == output_size:
        return value.clone()

    if (
        output_size[0] > 0
        and output_size[1] > 0
        and input_size[0] % output_size[0] == 0
        and input_size[1] % output_size[1] == 0
    ):
        kernel = (
            input_size[0] // output_size[0],
            input_size[1] // output_size[1],
        )
        if mode == "max":
            return F.max_pool2d(value, kernel_size=kernel, stride=kernel)
        if mode == "average":
            return F.avg_pool2d(value, kernel_size=kernel, stride=kernel)
        raise ValueError(f"unsupported pooling mode {mode!r}")

    if mode == "max":
        return F.adaptive_max_pool2d(value, output_size)
    if mode == "average":
        return F.adaptive_avg_pool2d(value, output_size)
    raise ValueError(f"unsupported pooling mode {mode!r}")


def _conservative_resize(value: Tensor, size: Tuple[int, int]) -> Tensor:
    flat, shape = _flatten_channel_field(value)
    invalid = 1.0 - flat.float().clamp(0.0, 1.0)
    resized = 1.0 - _pool_to_size(invalid, size, "max")
    return _restore_channel_field(resized.to(value.dtype), shape, size)


def _maximum_resize(value: Tensor, size: Tuple[int, int]) -> Tensor:
    flat, shape = _flatten_channel_field(value)
    resized = _pool_to_size(flat.float(), size, "max")
    return _restore_channel_field(resized.to(value.dtype), shape, size)


def _average_resize(value: Tensor, size: Tuple[int, int]) -> Tensor:
    flat, shape = _flatten_channel_field(value)
    resized = _pool_to_size(flat.float(), size, "average")
    return _restore_channel_field(resized.to(value.dtype), shape, size)


def _pyramid_field(name: str, value: Tensor, size: Tuple[int, int]) -> Tensor:
    if name in _GRID_FIELD_NAMES:
        return resize_grid(value, size).clone()
    if name in _CONSERVATIVE_FIELD_NAMES:
        return _conservative_resize(value, size)
    if name == "risk_mask":
        return _maximum_resize(value, size)
    if name == "depth":
        return resize_depth(value, size).clone()
    if name in _AVERAGE_FIELD_NAMES:
        return _average_resize(value, size)
    return _average_resize(value, size)


def _scale_one(value: Any) -> Optional[Tensor]:
    if isinstance(value, Tensor):
        return value
    if not isinstance(value, Mapping):
        return None
    for key in (1, "1", "h1", "1/1"):
        item = value.get(key)
        if isinstance(item, Tensor):
            return item
    if len(value) == 1:
        item = next(iter(value.values()))
        return item if isinstance(item, Tensor) else None
    return None


def materialize_geometry_pyramid(
    geometry: GeometryBundle,
    scales: Sequence[int] = (1, 2, 4, 8, 16),
) -> GeometryBundle:
    """Clone geometry and materialize conservative multi-resolution fields.

    Grid coordinates stay normalized and are resized only in their target
    domain.  Validity/safety use conservative min pooling, risk uses max,
    depth uses nearest-neighbour, and confidence/gating features use averages.
    Odd dimensions use ceil division at every requested scale.
    """

    normalized_scales = tuple(dict.fromkeys(int(scale) for scale in scales))
    if not normalized_scales or any(scale <= 0 for scale in normalized_scales):
        raise ValueError("pyramid scales must be positive")

    field_names = {field.name for field in fields(geometry)}
    items = dict(geometry.__dict__)
    base_values = {
        name: _scale_one(items.get(name))
        for name in items
    }
    full_size: Optional[Tuple[int, int]] = None
    for name in (
        "target_to_source_mask",
        "target_to_source_grid",
        "depth",
        "stereo_safe_mask",
        *items.keys(),
    ):
        base = base_values.get(name)
        if base is None:
            continue
        full_size = _field_size(base, grid=name in _GRID_FIELD_NAMES)
        break
    if full_size is None:
        return geometry.clone()

    result = GeometryBundle()
    for name, value in items.items():
        base = base_values[name]
        if base is None:
            materialized: Any = _clone_geometry_value(value)
        else:
            base_size = _field_size(base, grid=name in _GRID_FIELD_NAMES)
            if base_size != full_size:
                materialized = _clone_geometry_value(value)
            else:
                materialized = {
                    scale: _pyramid_field(
                        name,
                        base,
                        (
                            (full_size[0] + scale - 1) // scale,
                            (full_size[1] + scale - 1) // scale,
                        ),
                    )
                    for scale in normalized_scales
                }
        setattr(result, name, materialized)
    for name in field_names:
        if name not in items:
            setattr(result, name, None)
    return result


def grid_inside_mask(grid: Tensor, dtype: Optional[torch.dtype] = None) -> Tensor:
    """Return ``[B,1,H,W]`` finite/in-bounds validity for a sampling grid."""

    if grid.ndim != 4 or grid.shape[-1] != 2:
        raise ValueError("grid_inside_mask expects [B,H,W,2]")
    finite = torch.isfinite(grid).all(dim=-1)
    inside = (grid.abs() <= 1.0).all(dim=-1)
    result = (finite & inside).unsqueeze(1)
    return result.to(dtype=dtype or grid.dtype)


__all__ = [
    "GeometryBundle",
    "StereoPadInfo",
    "crop_stereo_tensor",
    "crop_top_level_debug",
    "get_geometry_field",
    "grid_inside_mask",
    "identity_grid",
    "materialize_geometry_pyramid",
    "pad_geometry_bundle",
    "pad_stereo_to_alignment",
    "resize_depth",
    "resize_grid",
    "resize_mask",
    "swap_eye_tensor",
    "validate_stereo_tensor",
]
