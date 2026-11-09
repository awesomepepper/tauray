"""SCF H4->H4: gather before upsampling, with unchanged learned modules.

Supports the original SCF geometry and the isolated WideCanvas implementation.
The same H4 grid/validity is used for source splatting and eye-space gathering.
No H2 geometry is consumed. This is not an inverse or lossless warp.
"""
import torch
from torch.nn import functional as F

from .scf_model import StereoCenterFusionOIDN, importance_splat
from .scf_geometry import SCFGeometry

MODEL_ID = "centered-trunk-h4-h4-scf-splat"


class H4ReturnStereoCenterFusionOIDN(StereoCenterFusionOIDN):
    def _fuse_native_h4(self, returned_h4, local_pool2):
        """Default identity; experimental subclasses may add a native H4 skip."""
        return returned_h4

    def forward(self, value, geometry=None, *, return_debug=False, route_mode="splat"):
        if route_mode != "splat":
            raise ValueError("SCF-H4->H4 requires splat routing")
        if not isinstance(geometry, SCFGeometry) or geometry.schema not in (
            "scf-physical-center-v1", "scf-wide-canvas-v2"
        ):
            raise ValueError("SCF-H4->H4 requires physical SCF geometry")
        if tuple(value.shape[-2:]) != geometry.image_size or any(
            s % 16 for s in geometry.image_size
        ):
            raise ValueError("SCF geometry/image size mismatch or unaligned input")
        front = self._encode_front(value)
        features, local = front["pool2"], front["pool1"]
        b, eyes, channels, h, w = features.shape
        ch, cw = getattr(geometry, "center_size", None) or geometry.image_size
        if ch % 16 or cw % 16:
            raise ValueError("Central canvas must align to 16")
        source = geometry.levels[4]
        ratio = source.grid.new_tensor(
            (cw / geometry.image_size[1], ch / geometry.image_size[0])
        )
        importance_grid = source.grid * ratio
        inputs = torch.cat(
            (torch.log1p(source.center_depth.clamp_min(0)) / 16,
             source.visibility, importance_grid.movedim(-1, 2).clamp(-1, 1)), 2
        )
        logits = 12 * torch.tanh(
            self.source_importance(inputs.flatten(0, 1).to(features.dtype))
        )
        kwargs = ({"output_size": (ch // 4, cw // 4)}
                  if geometry.schema == "scf-wide-canvas-v2" else {})
        routed, support = importance_splat(
            features.flatten(0, 1), source.grid.flatten(0, 1),
            source.valid.flatten(0, 1), logits, **kwargs
        )
        routed = routed.reshape(b, 2, channels, ch // 4, cw // 4).to(features.dtype)
        support = support.reshape(b, 2, 1, ch // 4, cw // 4).to(features.dtype)
        center, coverage = self.center_fusion(routed, support)
        center_h4 = self.mono.run_pool2_to_h4_compact(center)
        returned, return_support = [], []
        with torch.autocast(device_type=value.device.type, enabled=False):
            for eye in range(2):
                g = source.grid[:, eye].float()
                mask = source.valid[:, eye].float()
                s = F.grid_sample(coverage.float(), g, align_corners=False) * mask
                r = F.grid_sample(center_h4.float(), g, align_corners=False)
                returned.append(r * mask * (s > 0))
                return_support.append(s)
        # Only changed ordering: native-eye H4 gather -> existing upsample -> H2.
        returned_h4 = torch.stack(returned, 1).to(local.dtype)
        returned_h4 = self._fuse_native_h4(returned_h4, features)
        returned_h2 = self.mono._upsample(returned_h4.flatten(0, 1))
        returned_h2 = returned_h2.reshape(b, 2, 96, *local.shape[-2:])
        joined = torch.cat((returned_h2, local), 2).flatten(0, 1)
        decoded = F.relu(self.mono.dec_conv2b(F.relu(self.mono.dec_conv2a(joined))))
        output, _ = self._decode_h2(
            decoded.reshape(b, 2, *decoded.shape[1:]), front, return_debug=False
        )
        if not return_debug:
            return output
        return output, dict(
            path="scf-h4-return-v1", source_importance=logits.reshape(b, 2, 1, h, w),
            source_valid=source.valid, center_support=coverage,
            returned_support=torch.stack(return_support, 1),
            center_feature=center, center_trunk_batch=b, private_deep_trunks=0,
            source_scale=4, return_scale=4, upsample_space="native-eye",
        )
