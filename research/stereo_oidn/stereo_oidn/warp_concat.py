"""WC-OIDN: direct source-to-target gather, 19 input channels, 3 outputs.

An official initialized UNet is supplied explicitly. No center path or private
weights per eye. Geometry is renderer-derived, independent of reference RGB.
"""
import copy
import torch
from torch import nn
import torch.nn.functional as F

MODEL_ID = 'warp-concat-oidn'
GEOMETRY_SCHEMA = 'direct-eye-gather-depth-taps-v1'


@torch.compiler.disable
def warp_inputs(value, grid, mask):
    b, e, c, h, w = value.shape
    if e != 2 or c != 9 or grid.shape != (b, 2, h, w, 2) or mask.shape != (b, 2, 1, h, w):
        raise ValueError('WC expects paired nine-channel inputs and full-resolution direct-eye geometry')
    with torch.autocast(device_type=value.device.type, enabled=False):
        valid = (mask.float() > 0) & torch.isfinite(grid).all(-1).unsqueeze(2)
        safe = torch.where(valid.movedim(2, -1), grid.float(), 2.)
        source = value.flip(1).float().flatten(0, 1)
        warped = F.grid_sample(source, safe.flatten(0, 1), mode='bilinear',
                               padding_mode='zeros', align_corners=False).reshape(b, 2, 9, h, w)
        warped = torch.where(valid, warped, 0.)
    return torch.cat((value, warped.to(value.dtype), valid.to(value.dtype)), dim=2)


class WarpConcatOIDN(nn.Module):
    model_id = MODEL_ID
    def __init__(self, official):
        super().__init__()
        self.network = copy.deepcopy(official)
        assert official.enc_conv0.weight.shape == (32, 9, 3, 3)
        assert official.dec_conv1a.weight.shape == (64, 73, 3, 3)
        for name, old_count, new_count in (('enc_conv0', 9, 19), ('dec_conv1a', 73, 83)):
            old = getattr(official, name)
            layer = nn.Conv2d(new_count, old.out_channels, 3, padding=1,
                              device=old.weight.device, dtype=old.weight.dtype)
            with torch.no_grad():
                layer.weight.zero_()
                layer.weight[:, :old_count].copy_(old.weight)
                layer.bias.copy_(old.bias)
            setattr(self.network, name, layer)
        # The repository's equivalent Balanced UNet validates input metadata;
        # the upstream training UNet does not have this attribute.
        if hasattr(self.network, 'in_channels'):
            self.network.in_channels = 19
        assert sum(p.numel() for p in self.parameters()) - sum(p.numel() for p in official.parameters()) == 8640

    def forward(self, value, geometry):
        joined = warp_inputs(value, geometry['grid'], geometry['mask'])
        out = self.network(joined.flatten(0, 1))
        return out.reshape(value.shape[0], 2, 3, *value.shape[-2:])


@torch.no_grad()
def direct_geometry(ndc_depth, cameras, relative_tolerance=.02, absolute_tolerance=1e-4):
    """Conservative bilinear gather: every nonzero tap must pass source Z test.

    Raw Vulkan NDC depth [2,1,H,W], camera matrices column-major, Y-up NDC.
    Tolerance is fixed before testing, in source-camera linear depth, not NDC.
    Background/sky and invalid projections have no source contribution.
    """
    assert ndc_depth.ndim == 4 and ndc_depth.shape[:2] == (2, 1)
    d = ndc_depth.float(); _, _, h, w = d.shape
    def mats(key):
        return torch.stack([torch.as_tensor(cameras[e][key], device=d.device, dtype=torch.float32).reshape(4, 4).T
                            for e in ('left', 'right')])
    proj, ip, pose = mats('projection'), mats('inverse_projection'), mats('inverse_view')
    assert torch.allclose(proj @ ip, torch.eye(4, device=d.device).expand(2, 4, 4), atol=2e-4, rtol=1e-4)
    view = torch.linalg.inv(pose)
    yy, xx = torch.meshgrid(torch.arange(h, device=d.device, dtype=torch.float32),
                            torch.arange(w, device=d.device, dtype=torch.float32), indexing='ij')
    xy = torch.stack(((xx+.5)*2/w-1, 1-(yy+.5)*2/h))[None].expand(2, -1, -1, -1)
    ok = torch.isfinite(d) & (d >= 0) & (d < 1)
    clip = torch.cat((xy, torch.where(ok, d, 0.), torch.ones_like(d)), 1)
    vp = torch.einsum('eij,ejhw->eihw', ip, clip)
    denom = vp[:, 3:4]; ok &= torch.isfinite(vp).all(1, keepdim=True) & (denom.abs() > 1e-8)
    vp = vp / torch.where(denom.abs() > 1e-8, denom, 1.)
    z = -vp[:, 2:3]; ok &= z > 0
    world = torch.einsum('eij,ejhw->eihw', pose, vp)
    source = torch.einsum('eij,ejhw->eihw', view.flip(0), world)
    projected = torch.einsum('eij,ejhw->eihw', proj.flip(0), source)
    den = projected[:, 3:4]
    xy_src = projected[:, :2] / torch.where(den.abs() > 1e-8, den, 1.)
    grid = torch.stack((xy_src[:, 0], -xy_src[:, 1]), -1)
    predicted_z = -source[:, 2]
    valid = ok[:, 0] & torch.isfinite(projected).all(1) & (den[:, 0] > 1e-8) & (predicted_z > 0)
    px = (grid[..., 0]+1)*w*.5-.5; py = (grid[..., 1]+1)*h*.5-.5
    valid &= (px >= -1e-4) & (px <= w-1+1e-4) & (py >= -1e-4) & (py <= h-1+1e-4)
    px = px.nan_to_num().clamp(0, w-1); py = py.nan_to_num().clamp(0, h-1)
    x0 = px.floor().long(); y0 = py.floor().long(); fx = px-x0; fy = py-y0
    source_z, source_ok = z.flip(0)[:, 0].reshape(2, -1), ok.flip(0)[:, 0].reshape(2, -1)
    tolerance = absolute_tolerance + relative_tolerance * predicted_z.abs()
    for ox, oy, weight in ((0,0,(1-fx)*(1-fy)), (1,0,fx*(1-fy)), (0,1,(1-fx)*fy), (1,1,fx*fy)):
        xi, yi = (x0+ox).clamp(max=w-1), (y0+oy).clamp(max=h-1)
        index = (yi*w+xi).reshape(2, -1)
        tap_z = source_z.gather(1, index).reshape(2, h, w)
        tap_ok = source_ok.gather(1, index).reshape(2, h, w)
        valid &= (weight <= 1e-6) | (tap_ok & ((tap_z-predicted_z).abs() <= tolerance))
    grid = torch.where(valid[..., None], grid, 2.)
    return dict(grid=grid.contiguous(), mask=valid[:, None].float())
