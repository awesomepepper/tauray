"""Stereo-CenterFusion OIDN (SCF-OIDN).

StereoFG-inspired source importance / concatenation fusion / eye-space decode;
not a reproduction of its temporal frame-generation network. One center trunk,
no private full-depth eye trunks, and no legacy PA cross-eye hard vetoes.
"""
import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .models import StereoModelBase, H4H2CenteredTrunkStereoOIDN
from .scf_geometry import SCFGeometry

MODEL_ID = 'centered-trunk-h4-h2-scf-wide-splat'


@torch.compiler.disable
def importance_splat(features: Tensor, grid: Tensor, valid: Tensor, logits: Tensor, output_size=None):
    """Differentiable FP32 normalized soft splat, without a hard Z cutoff.

    valid is projection/surface validity only. Support is geometric coverage,
    independent of importance. Invalid values are sanitized *before* reduction,
    so a NaN in an excluded source cannot contaminate valid destinations.
    """
    n, c, h, w = features.shape
    oh, ow = (h, w) if output_size is None else output_size
    if grid.shape != (n, h, w, 2) or valid.shape != (n, 1, h, w) or logits.shape != valid.shape:
        raise ValueError('incompatible soft splat shapes')
    with torch.autocast(device_type=features.device.type, enabled=False):
        f, g, m, score = features.float(), grid.float(), valid.float(), logits.float()
        active = (m[:, 0] > 0) & torch.isfinite(m[:, 0]) & torch.isfinite(g).all(-1)
        active &= torch.isfinite(f).all(1) & torch.isfinite(score[:, 0])
        g = torch.where(active[..., None], g, torch.zeros_like(g))
        # Coordinates far outside the image have no support; clamp before int conversion.
        active &= (g.abs() <= 2).all(-1)
        g = g.clamp(-2, 2)
        x = ((g[..., 0] + 1) * ow - 1) * .5
        y = ((g[..., 1] + 1) * oh - 1) * .5
        x0, y0 = x.floor(), y.floor()
        fx, fy = x - x0, y - y0
        vf = torch.where(active[:, None], f, 0).permute(0, 2, 3, 1).reshape(-1, c)
        importance = torch.exp(torch.where(active, score[:, 0], 0).clamp(-12, 12)).reshape(-1)
        batch = torch.arange(n, device=f.device)[:, None, None] * (oh * ow)
        numerator = f.new_zeros((n * oh * ow, c))
        denominator = f.new_zeros(n * oh * ow)
        coverage = f.new_zeros(n * oh * ow)
        for ox, oy, bw in ((0, 0, (1-fx)*(1-fy)), (1, 0, fx*(1-fy)),
                           (0, 1, (1-fx)*fy), (1, 1, fx*fy)):
            px, py = x0.long() + ox, y0.long() + oy
            inside = active & (px >= 0) & (px < ow) & (py >= 0) & (py < oh)
            index = (batch + py.clamp(0, oh-1)*ow + px.clamp(0, ow-1)).reshape(-1)
            geom = torch.where(inside, bw * m[:, 0].nan_to_num().clamp(0, 1), 0).reshape(-1)
            weight = geom * importance
            numerator.index_add_(0, index, vf * weight[:, None])
            denominator.index_add_(0, index, weight)
            coverage.index_add_(0, index, geom)
        out = numerator / denominator.clamp_min(1e-12)[:, None]
        return out.reshape(n, oh, ow, c).permute(0, 3, 1, 2), coverage.reshape(n, 1, oh, ow).clamp(0, 1)


class SymmetricConcatFusion(nn.Module):
    """Learned concatenation fusion, symmetrized to avoid a privileged eye.

    Zero-final residual initialization starts with support-normalized average.
    Unlike PA this is not a learned scalar blend of already-splatted features.
    """
    def __init__(self):
        super().__init__()
        self.residual = nn.Sequential(nn.Conv2d(98, 48, 3, padding=1), nn.ReLU(),
                                      nn.Conv2d(48, 48, 3, padding=1))
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def forward(self, routed, support):
        left, right = routed[:, 0], routed[:, 1]
        sl, sr = support[:, 0], support[:, 1]
        # Empty support must not turn into 0/0 when 1e-8 underflows in FP16.
        with torch.autocast(device_type=routed.device.type, enabled=False):
            base = ((left.float() * sl.float() + right.float() * sr.float()) /
                    (sl.float() + sr.float()).clamp_min(1e-8)).to(routed.dtype)
        lr = torch.cat((left, right, sl, sr), 1)
        rl = torch.cat((right, left, sr, sl), 1)
        residual = .5 * (self.residual(lr) + self.residual(rl))
        coverage = (sl + sr).clamp(0, 1)
        return (base + residual) * (coverage > 0), coverage


class StereoCenterFusionOIDN(H4H2CenteredTrunkStereoOIDN):
    """H4 center fusion -> single official trunk -> H2 eye-space concat decode."""
    def __init__(self, mono=None):
        StereoModelBase.__init__(self, mono)
        self.source_importance = nn.Sequential(nn.Conv2d(4, 16, 1), nn.ReLU(), nn.Conv2d(16, 1, 1))
        nn.init.zeros_(self.source_importance[-1].weight)
        nn.init.zeros_(self.source_importance[-1].bias)
        self.center_fusion = SymmetricConcatFusion()

    def forward(self, value, geometry=None, *, return_debug=False, route_mode='splat'):
        if route_mode != 'splat':
            raise ValueError('SCF-OIDN requires splat routing')
        if not isinstance(geometry, SCFGeometry) or geometry.schema != 'scf-wide-canvas-v2':
            raise ValueError('SCF-OIDN needs SCFGeometry rebuilt from depth/cameras; legacy PA masks/grids are not accepted')
        if tuple(value.shape[-2:]) != geometry.image_size or any(s % 16 for s in geometry.image_size):
            raise ValueError('SCF geometry/image size mismatch or unaligned input')
        front = self._encode_front(value)
        features, local = front['pool2'], front['pool1']
        b, e, c, h, w = features.shape
        ch, cw = geometry.center_size or geometry.image_size
        if ch % 16 or cw % 16:
            raise ValueError('central canvas must align to 16')
        source = geometry.levels[4]
        # Preserve the old importance conditioning coordinates at common points.
        # Only routing canvas changes; no inadvertent coordinate-input rescaling.
        ratio = source.grid.new_tensor((cw/geometry.image_size[1], ch/geometry.image_size[0]))
        importance_grid = source.grid * ratio
        # Source-space geometry conditioning. Visibility is an input, never a multiplier.
        inputs = torch.cat((torch.log1p(source.center_depth.clamp_min(0))/16,
                            source.visibility, importance_grid.movedim(-1, 2).clamp(-1, 1)), 2)
        logits = 12 * torch.tanh(self.source_importance(inputs.flatten(0, 1).to(features.dtype)))
        routed, support = importance_splat(features.flatten(0, 1), source.grid.flatten(0, 1),
                                          source.valid.flatten(0, 1), logits, (ch//4, cw//4))
        routed = routed.reshape(b, 2, c, ch//4, cw//4).to(features.dtype)
        support = support.reshape(b, 2, 1, ch//4, cw//4).to(features.dtype)
        center, coverage = self.center_fusion(routed, support)
        # Exactly ONE central trunk call with B, not B*2.
        center_h4 = self.mono.run_pool2_to_h4_compact(center)
        center_h2 = self.mono._upsample(center_h4)  # 96 channels, no eye-specific conv yet
        target = geometry.levels[2]
        returned, return_support = [], []
        with torch.autocast(device_type=value.device.type, enabled=False):
            cov_h2 = F.interpolate(coverage.float(), size=center_h2.shape[-2:], mode='nearest')
            for eye in range(2):
                g = target.grid[:, eye].float()
                mask = target.valid[:, eye].float()
                s = F.grid_sample(cov_h2, g, align_corners=False) * mask
                r = F.grid_sample(center_h2.float(), g, align_corners=False)
                returned.append(r * mask * (s > 0))
                return_support.append(s)
        returned = torch.stack(returned, 1).to(local.dtype)
        # StereoFG-style native-eye concatenation, using the complete official
        # dec_conv2a + dec_conv2b rather than PA's pre-warp convolution split.
        joined = torch.cat((returned, local), 2).flatten(0, 1)
        decoded = F.relu(self.mono.dec_conv2b(F.relu(self.mono.dec_conv2a(joined))))
        output, _ = self._decode_h2(decoded.reshape(b, 2, *decoded.shape[1:]), front, return_debug=False)
        if not return_debug:
            return output
        return output, dict(path='scf-oidn-v1', source_importance=logits.reshape(b, 2, 1, h, w),
                            source_valid=source.valid, center_support=coverage,
                            returned_support=torch.stack(return_support, 1), center_feature=center,
                            center_trunk_batch=b, private_deep_trunks=0)
