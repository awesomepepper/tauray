"""H8 LocalSkip output-head ablations with narrow full-resolution refinement.

Only the native-eye H2->output tail changes. Both heads output signed PU RGB,
share weights between eyes, and require training; GS32 inference kernels do
not apply to them. The inherited H8 geometry and shared trunk are unchanged.
"""
import torch
from torch import nn
from torch.nn import functional as F
from .scf_guided_subpixel import H8LocalGuidedSubpixelOIDN
from .scf_guided_subpixel import from_local_checkpoint_network as copy_parent

MODEL_IDS = {
    'hybrid16': 'centered-trunk-h8-h8-scf-local-direct-hybrid16-splat',
    'full32': 'centered-trunk-h8-h8-scf-local-direct-full32-splat',
}


@torch.no_grad()
def init_icnr_x2_(conv):
    """Initialize Conv->(ReLU)->PixelShuffle2 as Conv->(ReLU)->NN resize.

    PyTorch shuffle order is 4*c+phase, so repeat each output filter four
    consecutive times. Bias must also agree across phases. Parameters remain
    independent/trainable afterwards; this is not weight tying or a blur.
    """
    if conv.groups != 1 or conv.out_channels % 4:
        raise ValueError('ICNR x2 requires groups=1 and output channels divisible by 4')
    base = torch.empty_like(conv.weight[::4])
    nn.init.kaiming_normal_(base, mode='fan_in', nonlinearity='relu')
    conv.weight.copy_(base.repeat_interleave(4, dim=0))
    if conv.bias is not None:
        conv.bias.zero_()


class ReconstructionHead(nn.Module):
    def __init__(self, variant):
        super().__init__()
        if variant not in MODEL_IDS:
            raise ValueError(f'Unknown reconstruction head: {variant}')
        self.variant = variant
        if variant == 'hybrid16':
            self.conv = nn.Conv2d(100, 64, 3, padding=1)
            self.refine = nn.Conv2d(25, 16, 3, padding=1)
            self.project = nn.Conv2d(16, 3, 3, padding=1)
            init_icnr_x2_(self.conv)
        else:
            self.conv = nn.Conv2d(73, 32, 3, padding=1)
            self.refine = nn.Conv2d(32, 32, 3, padding=1)
            self.project = nn.Conv2d(32, 3, 3, padding=1)

    def forward(self, h2, raw):
        if (h2.ndim != 4 or raw.ndim != 4 or h2.shape[1] != 64 or raw.shape[1] != 9
                or h2.shape[0] != raw.shape[0]
                or tuple(2*v for v in h2.shape[-2:]) != raw.shape[-2:]):
            raise ValueError('Expected H2x64 and aligned native-eye Hx9 input')
        if self.variant == 'hybrid16':
            x = torch.cat((h2, F.pixel_unshuffle(raw, 2)), 1)
            x = F.pixel_shuffle(F.relu(self.conv(x)), 2)
            x = torch.cat((x, raw), 1)
        else:
            x = torch.cat((F.interpolate(h2, scale_factor=2, mode='nearest'), raw), 1)
            x = F.relu(self.conv(x))
        return self.project(F.relu(self.refine(x)))


class H8LocalReconstructionOIDN(H8LocalGuidedSubpixelOIDN):
    def __init__(self, variant, activation_checkpointing=True):
        super().__init__(activation_checkpointing)
        self.mono.guided_head = ReconstructionHead(variant)
        self.variant = variant
        self.model_id = MODEL_IDS[variant]

    def forward(self, *args, **kwargs):
        result = super().forward(*args, **kwargs)
        if kwargs.get('return_debug', False):
            result[1].update(path=self.model_id, output_head=self.variant)
        return result


def from_local_checkpoint_network(source, *, variant, seed=20261105):
    """Same trained native-tail parent for every head; never chain ablations."""
    if getattr(source, 'centering_scale', None) != 8:
        raise ValueError('These heads require the native-tail H8 LocalSkip parent')
    baseline, record = copy_parent(source, seed=seed)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = H8LocalReconstructionOIDN(variant)
    old, state = baseline.state_dict(), net.state_dict()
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
    if variant == 'hybrid16':
        record['upsample_initialization'] = {
            'method': 'ICNR', 'layer': 'mono.guided_head.conv', 'scale': 2,
            'base_initializer': 'kaiming_normal_fan_in_relu',
            'phase_order': '4*c+phase', 'bias': 'zero',
            'weight_tying_after_initialization': False,
        }
    return net, record
