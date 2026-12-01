"""Direct other-eye projection from positive view Z or captured Vulkan NDC Z."""

from dataclasses import dataclass, fields, replace
from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor


GEOMETRY_SCHEMA = "epipolar-direct-v1"


@dataclass(frozen=True)
class EpipolarLevel:
    """FP32 geometry at one resolution, indexed by target eye."""

    grid: Tensor                    # [B,2,H,W,2], align_corners=False, invalid at 2
    epipolar_dir: Tensor            # [B,2,H,W,2], one pixel toward increasing target depth
    valid: Tensor                   # [B,2,1,H,W], target surface and projection support
    target_depth: Tensor            # Positive target-view Z, zero where no surface exists
    predicted_other_depth: Tensor   # Positive source-view Z at valid projected points
    other_depth: Tensor             # Source-eye surface depth, indexed on the source lattice
    other_surface_valid: Tensor     # Source-eye surface mask, independent of projection
    reflection_grid: Tensor | None = None
    reflection_valid: Tensor | None = None


@dataclass(frozen=True)
class EpipolarGeometry:
    levels: dict[int, EpipolarLevel]
    image_size: tuple[int, int]
    schema: str = GEOMETRY_SCHEMA

    def swapped(self):
        return self._map_tensors(lambda value: value.flip(1))

    def to(self, device):
        return self._map_tensors(lambda value: value.to(device=device, dtype=torch.float32))

    def to_loss_geometry(self, *, relative_tolerance=0.02, absolute_tolerance=1e-4) -> dict[str, Tensor]:
        """Return full-resolution grid and conservative 4-tap mask for binocular loss."""
        if 1 not in self.levels:
            raise ValueError("to_loss_geometry requires full-resolution scale 1 in EpipolarGeometry")
        level = self.levels[1]
        valid = conservative_direct_valid(
            level, relative_tolerance=relative_tolerance, absolute_tolerance=absolute_tolerance,
        )
        grid = torch.where(valid.movedim(2, -1), level.grid, 2.0)
        return {
            "target_to_source_grid": grid,
            "target_to_source_mask": valid.float(),
        }

    def _map_tensors(self, transform):
        return replace(self, levels={
            scale: replace(level, **{
                field.name: transform(value)
                for field in fields(level)
                if (value := getattr(level, field.name)) is not None
            })
            for scale, level in self.levels.items()
        })


def _image_size(depth):
    if depth.ndim != 5 or depth.shape[1:3] != (2, 1) or not depth.shape[0]:
        raise ValueError("depth must be [B,2,1,H,W]")
    height, width = depth.shape[-2:]
    if min(height, width) < 16 or height % 16 or width % 16:
        raise ValueError("image dimensions must be positive multiples of 16")
    return height, width


def _capture_matrices(depth, cameras):
    if depth.shape[0] != 1:
        raise ValueError("capture adapters accept one recorded camera pair")

    def read(name):
        matrices = []
        for eye in ("left", "right"):
            flat = torch.as_tensor(cameras[eye][name], device=depth.device, dtype=torch.float32)
            if flat.shape != (16,):
                raise ValueError(f"{name} must be a recorded column-major 16-element array")
            matrices.append(flat.reshape(4, 4).T)
        return torch.stack(matrices)[None]

    projection, ip, pose = (read(name) for name in ("projection", "inverse_projection", "inverse_view"))
    identity = torch.eye(4, device=depth.device)
    if not torch.allclose(projection @ ip, identity.expand_as(ip), atol=2e-4, rtol=1e-4):
        raise ValueError("recorded projection and inverse_projection disagree")
    return ip, pose


def _validate_crop_box(image_size, box):
    h, w = image_size
    top, left, ch, cw = box
    if (
        any(type(value) is not int for value in (*image_size, *box))
        or min(top, left) < 0 or min(ch, cw) < 16 or ch % 16 or cw % 16
        or top + ch > h or left + cw > w
    ):
        raise ValueError("crop must fit inside the image with positive dimensions divisible by 16")


def _viewport_transform(projection, inverse_projection, image_size, box):
    """Reindex a viewport on the same pixel lattice, also allowing padding."""
    h, w = image_size
    top, left, ch, cw = box
    sx, sy = w / cw, h / ch
    tx, ty = (w - cw - 2 * left) / cw, -(h - ch - 2 * top) / ch
    a = projection.new_tensor(((sx, 0, 0, tx), (0, sy, 0, ty), (0, 0, 1, 0), (0, 0, 0, 1)))
    inverse_a = a.new_tensor((
        (1 / sx, 0, 0, -tx / sx), (0, 1 / sy, 0, -ty / sy), (0, 0, 1, 0), (0, 0, 0, 1),
    ))
    with torch.autocast(device_type=projection.device.type, enabled=False):
        return a @ projection, inverse_projection @ inverse_a


def crop_projection_matrix(
    projection: Tensor, inverse_projection: Tensor, image_size: tuple[int, int],
    box: tuple[int, int, int, int],
) -> tuple[Tensor, Tensor]:
    """Change the principal point and NDC scale for an integer pixel crop."""
    _validate_crop_box(image_size, box)
    if (
        projection.shape[-2:] != (4, 4) or projection.shape != inverse_projection.shape
        or projection.dtype != torch.float32 or inverse_projection.dtype != torch.float32
        or projection.device != inverse_projection.device
    ):
        raise ValueError("projection and inverse_projection must be matching FP32 [...,4,4] matrices")
    return _viewport_transform(projection, inverse_projection, image_size, box)


def crop_stereo_cameras(
    inverse_projections: Tensor, image_size: tuple[int, int],
    boxes: Sequence[tuple[int, int, int, int]],
) -> Tensor:
    """Crop each eye independently, preserving its view pose and forward axis."""
    if inverse_projections.ndim == 3:
        inverse_projections = inverse_projections.unsqueeze(0)
    if (
        inverse_projections.ndim != 4 or inverse_projections.shape[1:] != (2, 4, 4)
        or not inverse_projections.shape[0] or len(boxes) != 2
        or inverse_projections.dtype != torch.float32
    ):
        raise ValueError("expected FP32 [B,2,4,4] inverse projections and one box per eye")
    with torch.autocast(device_type=inverse_projections.device.type, enabled=False):
        projection = torch.linalg.inv(inverse_projections)
        cropped = [
            crop_projection_matrix(projection[:, eye], inverse_projections[:, eye], image_size, box)
            for eye, box in enumerate(boxes)
        ]
        p, ip = (torch.stack(matrices, dim=1) for matrices in zip(*cropped))
        identity = torch.eye(4, device=p.device).expand_as(p)
        row = p.new_tensor((0, 0, -1, 0)).expand_as(p[..., 3, :])
        if not torch.allclose(p @ ip, identity, atol=2e-4, rtol=1e-4):
            raise ValueError("cropped projection and inverse projection disagree")
        if not torch.allclose(p[..., 3, :], row, atol=1e-5):
            raise ValueError("expected perspective projections with view forward -Z")
        return ip


@torch.no_grad()
def estimate_crop_disparity(
    view_depth: Tensor, inverse_projections: Tensor, inverse_views: Tensor,
    box_eye0: tuple[int, int, int, int], *, anchor_eye=0,
) -> float:
    """Median in-frame other-eye shift of coarse positive-depth samples, in pixels."""
    if view_depth.ndim == 4:
        view_depth = view_depth.unsqueeze(0)
    if view_depth.ndim != 5 or view_depth.shape[:3] != (1, 2, 1) or anchor_eye not in (0, 1):
        raise ValueError("disparity estimation requires one stereo depth pair and anchor eye 0 or 1")
    if inverse_projections.ndim == 3:
        inverse_projections = inverse_projections.unsqueeze(0)
    if inverse_views.ndim == 3:
        inverse_views = inverse_views.unsqueeze(0)
    h, w = view_depth.shape[-2:]
    _validate_crop_box((h, w), box_eye0)
    top, left, ch, cw = box_eye0
    ys, xs = slice(top, top + ch, 8), slice(left, left + cw, 8)
    eye = slice(anchor_eye, anchor_eye + 1)
    with torch.autocast(device_type=view_depth.device.type, enabled=False):
        ip, ray_to_clip, camera_clip = _camera_transforms(view_depth, inverse_projections, inverse_views)
        x, y = _ndc_axes(h, w, view_depth.device)
        x, y = x[xs], y[ys]
        coefficients = ip[:, eye, :3, (0, 1, 3)]
        ray = (
            coefficients[..., 0, None, None] * x + coefficients[..., 1, None, None] * y
            + coefficients[..., 2, None, None]
        )
        ray = ray / -ray[:, :, 2:3]
        depth = view_depth[:, eye, :, ys, xs].float()
        surface = (depth > 0) & torch.isfinite(depth)
        clip_ray = (ray_to_clip[:, eye] @ ray.flatten(-2)).reshape(1, 1, 4, *depth.shape[-2:])
        clip = torch.addcmul(camera_clip[:, eye], clip_ray, torch.where(surface, depth, 0.0))
        grid, valid, _ = _project(clip, surface)
        dx = ((grid[..., 0] - x) * (w / 2))[valid[:, :, 0]]
        return dx.quantile(0.5).item() if dx.numel() >= 16 else 0.0


def _camera_transforms(depth, ip, pose):
    expected = (depth.shape[0], 2, 4, 4)
    for camera in (ip, pose):
        if camera.shape != expected or camera.device != depth.device or not torch.isfinite(camera).all():
            raise ValueError(f"camera matrices must be finite {expected} on the depth device")
    ip, pose = ip.float(), pose.float()
    projection, inverse_info = torch.linalg.inv_ex(ip)
    perspective = projection.new_tensor((0, 0, -1, 0)).expand_as(projection[..., 3, :])
    if (inverse_info != 0).any() or not torch.allclose(projection[..., 3, :], perspective, atol=1e-5):
        raise ValueError("expected invertible perspective projections with view forward -Z")
    rotation, origin = pose[..., :3, :3], pose[..., :3, 3]
    inverse_rotation = rotation.transpose(-1, -2).flip(1)
    identity = torch.eye(3, device=depth.device).expand_as(rotation)
    if (
        not torch.allclose(pose[..., 3, :], pose.new_tensor((0, 0, 0, 1)).expand_as(pose[..., 3, :]), atol=1e-4)
        or not torch.allclose(rotation.transpose(-1, -2) @ rotation, identity, atol=1e-4)
        or not torch.allclose(torch.linalg.det(rotation), torch.ones_like(origin[..., 0]), atol=1e-4)
    ):
        raise ValueError("camera poses must be proper rigid transforms")
    other_projection = projection.flip(1)
    view_rotation = inverse_rotation @ rotation
    view_translation = inverse_rotation @ (origin - origin.flip(1)).unsqueeze(-1)
    # Clip mapping for X_target = ray * depth. The translation is the
    # target camera origin q projected into the other eye.
    ray_to_clip = other_projection[..., :, :3] @ view_rotation
    camera_clip = other_projection[..., :, :3] @ view_translation + other_projection[..., :, 3:4]
    return ip, ray_to_clip, camera_clip.unsqueeze(-1)


def _ndc_axes(height, width, device):
    x = (torch.arange(width, device=device, dtype=torch.float32) + .5) * (2 / width) - 1
    y = 1 - (torch.arange(height, device=device, dtype=torch.float32) + .5) * (2 / height)
    return x, y[:, None]


def _project(clip, surface):
    w = clip[:, :, 3:4]
    ndc = clip[:, :, :3] / torch.where(w > 0, w, 1.0)
    x, y, z = ndc.unbind(2)
    valid = surface & torch.isfinite(w) & (w > 0)
    valid &= ((x.abs() <= 1) & (y.abs() <= 1) & (z >= 0) & (z <= 1)).unsqueeze(2)
    grid = torch.stack((x, -y), dim=-1)
    return torch.where(valid.movedim(2, -1), grid, 2.0), valid, w


def _build(
    view_depth, ip, pose, surface_valid, scales, reflection_hit_dist,
    epipolar_dir_scales=None,
):
    height, width = _image_size(view_depth)
    scales = tuple(scales)
    if not scales or any(type(s) is not int or s < 1 or height % s or width % s for s in scales):
        raise ValueError("every scale must be a positive integer dividing both image dimensions")
    dir_scales = set(scales if epipolar_dir_scales is None else epipolar_dir_scales)
    for name, value in (("surface_valid", surface_valid), ("reflection_hit_dist", reflection_hit_dist)):
        if value is not None and (value.shape != view_depth.shape or value.device != view_depth.device):
            raise ValueError(f"{name} must match the depth shape and device")
    ip, ray_to_clip, camera_clip = _camera_transforms(view_depth, ip, pose)
    depth = view_depth.float()
    surface = (depth > 0) & torch.isfinite(depth)
    if surface_valid is not None:
        if not ((surface_valid >= 0) & (surface_valid <= 1)).all():
            raise ValueError("surface_valid must be finite and in [0,1]")
        surface &= surface_valid > .5
    depth = torch.where(surface, depth, 0.0)
    # Any point at a finite clip Z gives the same ray direction after
    # dividing by -view Z, so use clip Z=0 and omit homogeneous W.
    ray_coefficients = ip[..., :3, (0, 1, 3)]
    clip_coefficients = ray_to_clip @ ray_coefficients
    coefficients = torch.cat((clip_coefficients, ray_coefficients[..., 2:3, :]), dim=-2)
    levels = {}
    for scale in scales:
        h, w = height // scale, width // scale

        def down(value):
            if scale == 1:
                return value
            return F.interpolate(value.flatten(0, 1), size=(h, w), mode="nearest-exact").unflatten(0, depth.shape[:2])

        level_depth = down(depth)
        surface_ok = level_depth > 0
        x, y = _ndc_axes(h, w, depth.device)
        axes = coefficients[..., 0, None, None] * x + coefficients[..., 1, None, None] * y
        clip_ray, ray_z = (axes + coefficients[..., 2, None, None]).split((4, 1), dim=2)
        clip_ray = clip_ray / -ray_z
        clip = torch.addcmul(camera_clip, clip_ray, level_depth)
        grid, valid, other_z = _project(clip, surface_ok)

        if scale in dir_scales:
            # q_w * p_xy - p_w * q_xy = depth * (q_w * ray_xy - ray_w * q_xy).
            # Zero direction marks a degenerate epipolar derivative (e.g. coincident
            # cameras or pixel at epipole) so consumers mask noncentral offsets.
            tangent = camera_clip[:, :, 3:4] * clip_ray[:, :, :2] - clip_ray[:, :, 3:4] * camera_clip[:, :, :2]
            pixel_scale = depth.new_tensor((w / 2, -h / 2)).view(1, 1, 2, 1, 1)
            tangent = tangent * pixel_scale
            length = torch.linalg.vector_norm(tangent, dim=2, keepdim=True)
            w_squared = torch.where(valid, other_z, 1.0).square()
            magnitude = length * level_depth / w_squared
            direction = torch.where(
                valid & (magnitude >= 1e-6) & torch.isfinite(length),
                tangent / length.clamp_min(torch.finfo(torch.float32).tiny),
                0.0,
            )
            direction = (direction * depth.new_tensor((2 / w, 2 / h)).view(1, 1, 2, 1, 1)).movedim(2, -1)
        else:
            direction = grid.new_zeros(grid.shape)

        reflection_grid = reflection_valid = None
        if reflection_hit_dist is not None:
            # Metric hit distance along the unit viewing ray increments positive
            # view Z by distance * (-unit_ray.z) = distance / ||ray_unit_z||.
            ray_xyz = (
                ray_coefficients[..., 0, None, None] * x
                + ray_coefficients[..., 1, None, None] * y
                + ray_coefficients[..., 2, None, None]
            ) / -ray_z
            cos_theta = torch.linalg.vector_norm(ray_xyz, dim=2, keepdim=True).reciprocal()
            distance = down(reflection_hit_dist.float())
            reflected_surface = surface_ok & torch.isfinite(distance) & (distance > 0)
            virtual_depth = level_depth + torch.where(reflected_surface, distance * cos_theta, 0.0)
            reflection_clip = torch.addcmul(camera_clip, clip_ray, virtual_depth)
            reflection_grid, reflection_valid, _ = _project(reflection_clip, reflected_surface)
            reflection_valid = reflection_valid.float()

        # Keep real surface depth even if the point projects off the other eye:
        # that real surface can still be sampled by the opposite-eye ray.
        levels[scale] = EpipolarLevel(
            grid, direction, valid.float(), level_depth, torch.where(valid, other_z, 0.0),
            level_depth.flip(1), surface_ok.flip(1).float(), reflection_grid, reflection_valid,
        )
    return EpipolarGeometry(levels, (height, width))


@torch.no_grad()
def build_epipolar_geometry(
    view_depth: Tensor, inverse_projections: Tensor, inverse_views: Tensor, *,
    surface_valid=None, scales=(1, 4, 8, 16), reflection_hit_dist=None,
    epipolar_dir_scales=None,
) -> EpipolarGeometry:
    """Project pixel-center rays using batched column-vector camera matrices.

    ``reflection_hit_dist``, if supplied, is positive metric distance along the
    unit viewing ray from the primary surface hit.
    """
    with torch.autocast(device_type=view_depth.device.type, enabled=False):
        return _build(
            view_depth, inverse_projections, inverse_views, surface_valid,
            scales, reflection_hit_dist, epipolar_dir_scales,
        )


@torch.no_grad()
def epipolar_geometry_from_capture(
    view_depth: Tensor, cameras, *, surface_valid=None, scales=(1, 4, 8, 16),
    reflection_hit_dist=None, epipolar_dir_scales=None,
) -> EpipolarGeometry:
    _image_size(view_depth)
    with torch.autocast(device_type=view_depth.device.type, enabled=False):
        ip, pose = _capture_matrices(view_depth, cameras)
        return _build(
            view_depth, ip, pose, surface_valid, scales, reflection_hit_dist, epipolar_dir_scales,
        )


@torch.no_grad()
def epipolar_geometry_from_ndc_capture(
    ndc_depth: Tensor, cameras, *, scales=(1, 4, 8, 16), reflection_hit_dist=None,
    epipolar_dir_scales=None,
) -> EpipolarGeometry:
    """Convert captured hardware depth, excluding sky at Vulkan NDC Z = 1."""
    height, width = _image_size(ndc_depth)
    with torch.autocast(device_type=ndc_depth.device.type, enabled=False):
        ip, pose = _capture_matrices(ndc_depth, cameras)
        depth = ndc_depth.float()
        valid = (depth >= 0) & (depth < 1)
        x, y = _ndc_axes(height, width, depth.device)
        row = ip[:, :, 3:4]
        view_w = (
            row[..., 0, None, None] * x + row[..., 1, None, None] * y
            + row[..., 2, None, None] * torch.where(valid, depth, 0.0) + row[..., 3, None, None]
        )
        # From the perspective row, the unprojected homogeneous view Z is -1.
        valid &= torch.isfinite(view_w) & (view_w > 0)
        view_depth = torch.where(valid, torch.where(valid, view_w, 1.0).reciprocal(), 0.0)
        return _build(view_depth, ip, pose, None, scales, reflection_hit_dist, epipolar_dir_scales)


def _grid_in_bounds(grid):
    # The comparison also excludes NaN and infinities.
    return (grid.abs() <= 1).all(dim=-1)


def conservative_direct_valid(
    level: EpipolarLevel, *, source_valid: Tensor | None = None,
    relative_tolerance=0.02, absolute_tolerance=1e-4,
) -> Tensor:
    """Per-tap bilinear depth, surface, and optional source-input validity check.

    Matches warp_concat.direct_geometry: every bilinear tap with weight > 1e-6
    must lie on a valid source surface within the depth tolerance and pixel-center
    bounds, preventing occluder color bleeding across depth discontinuities.
    Returns [B,2,1,H,W] bool.
    """
    b, _, _, h, w = level.valid.shape
    grid = level.grid.float().flatten(0, 1)
    predicted = level.predicted_other_depth.float().flatten(0, 1)[:, 0]
    other_z = level.other_depth.float().flatten(0, 1)[:, 0].reshape(b * 2, -1)
    other_ok = (
        (level.other_surface_valid.float().flatten(0, 1)[:, 0] > .5)
        & (level.other_depth.float().flatten(0, 1)[:, 0] > 0)
        & torch.isfinite(level.other_depth.float().flatten(0, 1)[:, 0])
    )
    if source_valid is not None:
        other_ok = other_ok & (source_valid.flip(1).flatten(0, 1)[:, 0] > .5)
    other_ok = other_ok.reshape(b * 2, -1)

    valid = (
        (level.valid.float().flatten(0, 1)[:, 0] > .5)
        & torch.isfinite(grid).all(dim=-1)
        & (predicted > 0)
        & torch.isfinite(predicted)
    )
    px = (grid[..., 0] + 1.0) * (w * 0.5) - 0.5
    py = (grid[..., 1] + 1.0) * (h * 0.5) - 0.5
    valid &= (px >= -1e-4) & (px <= w - 1 + 1e-4) & (py >= -1e-4) & (py <= h - 1 + 1e-4)
    px = px.nan_to_num().clamp(0.0, w - 1)
    py = py.nan_to_num().clamp(0.0, h - 1)
    x0 = px.floor().long()
    y0 = py.floor().long()
    fx = px - x0
    fy = py - y0
    tolerance = absolute_tolerance + relative_tolerance * predicted.abs()
    for ox, oy, weight in (
        (0, 0, (1.0 - fx) * (1.0 - fy)),
        (1, 0, fx * (1.0 - fy)),
        (0, 1, (1.0 - fx) * fy),
        (1, 1, fx * fy),
    ):
        xi = (x0 + ox).clamp_max(w - 1)
        yi = (y0 + oy).clamp_max(h - 1)
        index = (yi * w + xi).reshape(b * 2, -1)
        tap_z = other_z.gather(1, index).reshape(b * 2, h, w)
        tap_ok = other_ok.gather(1, index).reshape(b * 2, h, w)
        valid &= (weight <= 1e-6) | (tap_ok & ((tap_z - predicted).abs() <= tolerance))
    return valid.reshape(b, 2, 1, h, w)


def _sample(source, grid, mode):
    return F.grid_sample(source, grid, mode=mode, padding_mode="border", align_corners=False)


def _sample_finite_bilinear(source, grid):
    """Reject candidates with any non-finite support and keep gradients finite."""
    finite = torch.isfinite(source).all(dim=1, keepdim=True)
    prepared = torch.cat((torch.where(finite, source, 0.0), finite.to(source.dtype)), dim=1)
    sampled = _sample(prepared, grid, "bilinear")
    return sampled[:, :-1], sampled[:, -1:] >= 1.0 - 1e-6
