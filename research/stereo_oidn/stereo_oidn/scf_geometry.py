"""Independent geometry for SCF-OIDN, never relaxed legacy PA masks.

Inputs are positive *view-space Z distance*, not hardware/NDC depth, and
column-vector camera matrices. A virtual center camera must be specified.
Only perspective projections with view forward -Z are supported in v1.
Visibility is a soft network input; it never determines projection validity.
"""
from dataclasses import dataclass

import torch
from torch import Tensor
import torch.nn.functional as F


@dataclass(frozen=True)
class SCFLevel:
    grid: Tensor                 # [B,2,H,W,2], align_corners=False
    valid: Tensor                # [B,2,1,H,W], geometry only
    center_depth: Tensor         # positive center-camera Z distance
    visibility: Tensor           # optional cross-eye confidence, NOT a veto


@dataclass(frozen=True)
class SCFGeometry:
    levels: dict[int, SCFLevel]
    image_size: tuple[int, int]
    schema: str = "scf-physical-center-v1"
    center_size: tuple[int, int] | None = None

    def swapped(self):
        return SCFGeometry({s: SCFLevel(*(getattr(v, k).flip(1) for k in
                            ('grid', 'valid', 'center_depth', 'visibility')))
                            for s, v in self.levels.items()}, self.image_size, self.schema, self.center_size)

    def to(self, device):
        # Geometry intentionally stays FP32 even under mixed precision.
        return SCFGeometry({s: SCFLevel(*(getattr(v, k).to(device=device, dtype=torch.float32)
                            for k in ('grid', 'valid', 'center_depth', 'visibility')))
                            for s, v in self.levels.items()}, self.image_size, self.schema, self.center_size)


def midpoint_camera(projections: Tensor, inverse_views: Tensor):
    """Explicit symmetric virtual-camera convention, not a captured camera.

    Average projection matrices and eye origins; project the average camera
    rotation onto SO(3). Nearly opposite eye orientations are rejected.
    Returns center projection and world-to-center view, both [B,4,4].
    """
    if projections.shape != inverse_views.shape or projections.ndim != 4 or projections.shape[1:] != (2, 4, 4):
        raise ValueError('expected camera matrices [B,2,4,4]')
    if not torch.isfinite(projections).all() or not torch.isfinite(inverse_views).all():
        raise ValueError('non-finite camera matrices')
    rotations = inverse_views[..., :3, :3].float()
    eye = torch.eye(3, device=rotations.device)
    if not torch.allclose(rotations.transpose(-1, -2) @ rotations, eye.expand_as(rotations), atol=1e-4):
        raise ValueError('camera poses must be rigid transforms')
    if not torch.allclose(torch.linalg.det(rotations), torch.ones_like(rotations[..., 0, 0]), atol=1e-4):
        raise ValueError('camera rotations must be proper')
    u, singular, vh = torch.linalg.svd(rotations.mean(1))
    if (singular.min(-1).values < .1).any():
        raise ValueError('ambiguous midpoint rotation')
    correction = torch.eye(3, device=u.device).expand(len(u), -1, -1).clone()
    correction[:, -1, -1] = torch.linalg.det(u @ vh)
    pose = torch.eye(4, device=u.device).expand(len(u), -1, -1).clone()
    pose[:, :3, :3] = u @ correction @ vh
    pose[:, :3, 3] = inverse_views[:, :, :3, 3].float().mean(1)
    return projections.float().mean(1), torch.linalg.inv(pose)


def geometry_from_capture(view_depth: Tensor, cameras: dict, *, visibility=None,
                          surface_valid=None, scales=(2, 4), canvas_padding=(0, 0), clip_to_canvas=True) -> SCFGeometry:
    """Single recorded stereo pair -> geometry, using actual capture matrices.

    cameras is the capture-manifest {'left': ..., 'right': ...} camera record;
    its 16-element matrices are column-major. A plan/replay file is not needed.
    view_depth must come from the processed geometry/sample NPZ (linear Z),
    not from raw hardware-depth AOVs. Batch dimension is required and must be 1.
    """
    if view_depth.shape[0] != 1:
        raise ValueError('geometry_from_capture accepts one camera pair at a time')
    def matrices(name):
        pairs = []
        for eye in ('left', 'right'):
            data = torch.as_tensor(cameras[eye][name], device=view_depth.device, dtype=torch.float32)
            if data.shape != (16,):
                raise ValueError(f'{name} must be a recorded column-major 16-element array')
            pairs.append(data.reshape(4, 4).T)
        return torch.stack(pairs)[None]
    projection, ip, pose = matrices('projection'), matrices('inverse_projection'), matrices('inverse_view')
    identity = torch.eye(4, device=view_depth.device).expand_as(projection)
    if not torch.allclose(projection @ ip, identity, atol=2e-4, rtol=1e-4):
        raise ValueError('recorded projection and inverse_projection disagree')
    cp, cv = midpoint_camera(projection, pose)
    return build_scf_geometry(view_depth, ip, pose, cp, cv,
                              visibility=visibility, surface_valid=surface_valid, scales=scales,
                              canvas_padding=canvas_padding, clip_to_canvas=clip_to_canvas)


@torch.no_grad()
def geometry_from_ndc_capture(ndc_depth: Tensor, cameras: dict, *, visibility=None, scales=(2, 4), canvas_padding=(0, 0), clip_to_canvas=True) -> SCFGeometry:
    """Preferred raw-capture adapter: excludes sky/background at NDC depth 1.

    The raw depth AOV is Vulkan NDC Z in [0,1), not the processed NPZ linear
    depth. Reconstruct view distance using the recorded inverse projection.
    No cross-eye visibility test enters source validity.
    """
    if ndc_depth.ndim != 5 or ndc_depth.shape[:3] != (1, 2, 1):
        raise ValueError('raw capture adapter needs NDC depth [1,2,1,H,W]')
    _, _, _, h, w = ndc_depth.shape
    device = ndc_depth.device
    ip = torch.stack([torch.as_tensor(cameras[e]['inverse_projection'], device=device,
                     dtype=torch.float32).reshape(4, 4).T for e in ('left', 'right')])[None]
    with torch.autocast(device_type=device.type, enabled=False):
        y, x = torch.meshgrid(torch.arange(h, device=device, dtype=torch.float32),
                              torch.arange(w, device=device, dtype=torch.float32), indexing='ij')
        xy = torch.stack(((x+.5)*2/w-1, 1-(y+.5)*2/h)).expand(1, 2, -1, -1, -1)
        d = ndc_depth.float()
        valid = torch.isfinite(d) & (d >= 0) & (d < 1)
        clip = torch.cat((xy, torch.where(valid, d, 0), torch.ones_like(d)), 2)
        view = torch.einsum('beij,bejhw->beihw', ip, clip)
        denominator = view[:, :, 3:4]
        valid &= torch.isfinite(view).all(2, keepdim=True) & (denominator.abs() > 1e-8)
        linear = -view[:, :, 2:3] / torch.where(denominator.abs() > 1e-8, denominator, 1)
        linear = torch.where(valid & (linear > 0), linear, 0)
    return geometry_from_capture(linear, cameras, visibility=visibility,
                                 surface_valid=valid.float(), scales=scales,
                                 canvas_padding=canvas_padding, clip_to_canvas=clip_to_canvas)


@torch.no_grad()
def build_scf_geometry(view_depth: Tensor, inverse_projections: Tensor,
                       inverse_views: Tensor, center_projection: Tensor,
                       center_view: Tensor, *, visibility: Tensor | None = None,
                       surface_valid: Tensor | None = None, scales=(2, 4), canvas_padding=(0, 0), clip_to_canvas=True) -> SCFGeometry:
    """Build H2/H4 maps directly from depth and cameras, including monocular areas.

    surface_valid, if supplied, denotes an actual source surface/depth validity
    (e.g. background exclusion), NEVER cross-eye correspondence or PA safe masks.
    Feature-level rays use feature-pixel centers; nearest-exact source depths
    avoid averaging two surfaces across a depth edge. No ground truth is used.
    Existing PA sentinel grids are deliberately not accepted by this API.
    """
    if view_depth.ndim != 5 or view_depth.shape[1:3] != (2, 1):
        raise ValueError('view_depth must be [B,2,1,H,W]')
    b, _, _, h, w = view_depth.shape
    if h % 16 or w % 16 or min(h, w) < 16:
        raise ValueError('SCF v1 requires full image dimensions divisible by 16')
    device = view_depth.device
    def camera(x, shape):
        if x.shape != shape or x.device != device or not torch.isfinite(x).all():
            raise ValueError(f'invalid camera: expected finite {shape} on {device}')
        return x.float()
    ip = camera(inverse_projections, (b, 2, 4, 4))
    iv = camera(inverse_views, (b, 2, 4, 4))
    cp = camera(center_projection, (b, 4, 4))
    py, px = canvas_padding
    if any(not isinstance(v, int) or v < 0 or v % 16 for v in (py, px)):
        raise ValueError('canvas padding must be nonnegative multiples of 16')
    ch, cw = h + 2*py, w + 2*px
    # Opt-in WideCanvas: preserve legacy default projection and schema.
    if py or px:
        cp = cp.clone()
        cp[:, 0] *= w/cw
        cp[:, 1] *= h/ch
    cv = camera(center_view, (b, 4, 4))
    projections = torch.linalg.inv(ip)
    for p in (projections.flatten(0, 1), cp):
        expected = p.new_tensor([0., 0., -1., 0.]).expand(len(p), -1)
        if not torch.allclose(p[:, 3], expected, atol=1e-5):
            raise ValueError('SCF v1 requires perspective view-forward-minus-Z cameras')
    for name, v in (('visibility', visibility), ('surface_valid', surface_valid)):
        if v is not None and (v.shape != view_depth.shape or v.device != device or not torch.isfinite(v).all() or (v < 0).any() or (v > 1).any()):
            raise ValueError(f'{name} must be finite [0,1] with depth shape/device')
    depth_ok = torch.isfinite(view_depth) & (view_depth > 0)
    if surface_valid is not None:
        depth_ok &= surface_valid > 0
    visibility = torch.zeros_like(view_depth) if visibility is None else visibility
    levels = {}
    with torch.autocast(device_type=device.type, enabled=False):
        for scale in scales:
            sh, sw = h // scale, w // scale
            def down(x):
                return F.interpolate(x.float().flatten(0, 1), size=(sh, sw), mode='nearest-exact').reshape(b, 2, 1, sh, sw)
            depth = down(torch.where(depth_ok, view_depth, 0))
            valid = down(depth_ok)[:, :, 0] > 0
            y, x = torch.meshgrid(torch.arange(sh, device=device, dtype=torch.float32),
                                  torch.arange(sw, device=device, dtype=torch.float32), indexing='ij')
            clip = torch.stack(((x + .5) * 2 / sw - 1, 1 - (y + .5) * 2 / sh,
                                torch.full_like(x, .5), torch.ones_like(x)))
            ray4 = torch.einsum('beij,jhw->beihw', ip, clip)
            divisor = ray4[:, :, 3:4]
            valid &= (divisor[:, :, 0].abs() > 1e-8)
            ray = ray4[:, :, :3] / torch.where(divisor.abs() > 1e-8, divisor, 1)
            rz = -ray[:, :, 2:3]
            valid &= rz[:, :, 0] > 1e-8
            position = ray * depth / rz.clamp_min(1e-8)
            world = torch.einsum('beij,bejhw->beihw', iv, torch.cat((position, torch.ones_like(depth)), 2))
            center = torch.einsum('bij,bejhw->beihw', cv, world)
            projected = torch.einsum('bij,bejhw->beihw', cp, center)
            denom = projected[:, :, 3:4]
            ndc = projected[:, :, :3] / torch.where(denom.abs() > 1e-8, denom, 1)
            z = -center[:, :, 2:3]
            valid &= torch.isfinite(ndc).all(2) & (denom[:, :, 0] > 1e-8) & (z[:, :, 0] > 0)
            valid &= (ndc[:, :, 2] >= 0) & (ndc[:, :, 2] <= 1)
            if clip_to_canvas:
                valid &= (ndc[:, :, :2].abs() <= 1).all(2)
            grid = torch.stack((ndc[:, :, 0], -ndc[:, :, 1]), -1)
            grid = torch.where(valid[..., None], grid, 2.)
            levels[scale] = SCFLevel(grid, valid[:, :, None].float(),
                                    torch.where(valid[:, :, None], z, 0.), down(visibility))
    if py or px:
        return SCFGeometry(levels, (h, w), 'scf-wide-canvas-v2', (ch, cw))
    return SCFGeometry(levels, (h, w))
