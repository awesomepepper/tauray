"""H8 LocalSkip guided-head width/depth ablations; original GS32 unchanged.

These trainable heads do not use the GS32-specific optimized inference kernel.
Each starts from the SAME trained native-tail H8 parent, not another ablation.
"""
import torch
from torch import nn
from torch.nn import functional as F
from .scf_guided_subpixel import H8LocalGuidedSubpixelOIDN, from_local_checkpoint_network as copy_parent

MODEL_IDS = {
    'wide64': 'centered-trunk-h8-h8-scf-local-direct-guided-wide64-splat',
    'deep64-32': 'centered-trunk-h8-h8-scf-local-direct-guided-deep64-32-splat',
}


class GuidedHeadVariant(nn.Module):
    def __init__(self, variant):
        super().__init__()
        if variant not in MODEL_IDS:
            raise ValueError(f'Unknown guided head: {variant}')
        self.variant = variant
        self.conv = nn.Conv2d(100, 64, 3, padding=1)
        if variant == 'deep64-32':
            self.refine = nn.Conv2d(64, 32, 3, padding=1)
        self.project = nn.Conv2d(32 if variant == 'deep64-32' else 64, 12, 1)

    def forward(self, h2, raw):
        if (h2.ndim != 4 or raw.ndim != 4 or h2.shape[1] != 64 or raw.shape[1] != 9
                or h2.shape[0] != raw.shape[0]
                or tuple(2*v for v in h2.shape[-2:]) != raw.shape[-2:]):
            raise ValueError('Expected H2x64 and aligned native-eye Hx9 input')
        x = F.relu(self.conv(torch.cat((h2, F.pixel_unshuffle(raw, 2)), 1)))
        if self.variant == 'deep64-32':
            x = F.relu(self.refine(x))
        return F.pixel_shuffle(self.project(x), 2)


class H8LocalGuidedVariantOIDN(H8LocalGuidedSubpixelOIDN):
    def __init__(self, variant, activation_checkpointing=True):
        super().__init__(activation_checkpointing)
        self.mono.guided_head = GuidedHeadVariant(variant)
        self.variant = variant
        self.model_id = MODEL_IDS[variant]

    def forward(self, *args, **kwargs):
        result = super().forward(*args, **kwargs)
        if kwargs.get('return_debug', False):
            result[1].update(path=self.model_id, output_head=self.variant)
        return result


def from_local_checkpoint_network(source, *, variant, seed=20261105):
    if getattr(source, 'centering_scale', None) != 8:
        raise ValueError('These ablations require the native-tail H8 LocalSkip parent')
    baseline, record = copy_parent(source, seed=seed)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = H8LocalGuidedVariantOIDN(variant)
    old = baseline.state_dict()
    state = net.state_dict()
    prefix = 'mono.guided_head.'
    common = {k for k in state if not k.startswith(prefix)}
    if common != {k for k in old if not k.startswith(prefix)}:
        raise ValueError('Unexpected non-head architecture change')
    for key in common:
        if state[key].shape != old[key].shape:
            raise ValueError(f'Shape mismatch: {key}')
        state[key] = old[key].detach().cpu().float().clone()
    net.load_state_dict(state, strict=True)
    record.update(model_id=net.model_id, variant=variant, copied_tensors=len(common),
                  new=sorted(k for k in state if k.startswith(prefix)),
                  initialization_source='same trained native-tail H8 LocalSkip-Direct parent')
    return net, record
