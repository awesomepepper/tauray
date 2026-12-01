"""H8/H16 LocalSkip-Direct with a shared native-eye guided subpixel head.

Architectural experiment, NOT equivalent to the original full-resolution tail.
Inputs/outputs retain OIDN PU semantics. New heads require training before any
quality claim; inherited weights alone do not make these trained denoisers.
"""
import torch
from torch import nn
from torch.nn import functional as F
from .models import OIDNBalancedUNet
from .scf_h8_localskip_model import H8LocalSkipDirectOIDN
from .scf_h16_localskip_model import H16LocalSkipDirectOIDN

MODEL_IDS = {8: 'centered-trunk-h8-h8-scf-local-direct-guided-subpixel-splat',
             16: 'centered-trunk-h16-h16-scf-local-direct-guided-subpixel-splat'}


class GuidedSubpixelHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(100, 32, 3, padding=1)
        self.project = nn.Conv2d(32, 12, 1)

    def forward(self, h2, raw):
        if (h2.ndim != 4 or raw.ndim != 4 or h2.shape[1] != 64 or raw.shape[1] != 9
                or h2.shape[0] != raw.shape[0]
                or tuple(2*v for v in h2.shape[-2:]) != raw.shape[-2:]):
            raise ValueError('Expected H2x64 and aligned native-eye Hx9 input')
        # PyTorch ordering: channel*4 + dy*2 + dx. No averaging or loss of
        # native subpixel phases; no final ReLU before the usual PU inverse.
        x = torch.cat((h2, F.pixel_unshuffle(raw, 2)), 1)
        return F.pixel_shuffle(self.project(F.relu(self.conv(x))), 2)


class GuidedSubpixelUNet(OIDNBalancedUNet):
    def __init__(self):
        super().__init__()
        for name in ('dec_conv1a', 'dec_conv1b', 'dec_conv0'):
            delattr(self, name)
        self.guided_head = GuidedSubpixelHead()

    def decode_h2_to_output_compact(self, h2, raw_input):
        return self.guided_head(h2, raw_input)

    def decode_h2_to_output(self, h2, raw_input):
        return self.guided_head(h2, raw_input), {'h2': h2, 'head': 'guided-subpixel'}


class H8LocalGuidedSubpixelOIDN(H8LocalSkipDirectOIDN):
    model_id = MODEL_IDS[8]

    def __init__(self, activation_checkpointing=True):
        super().__init__(GuidedSubpixelUNet(), activation_checkpointing)

    def forward(self, *args, **kwargs):
        result = super().forward(*args, **kwargs)
        if kwargs.get('return_debug', False):
            result[1].update(path=self.model_id, output_head='guided-subpixel-100-32-12')
        return result


class H16LocalGuidedSubpixelOIDN(H16LocalSkipDirectOIDN):
    model_id = MODEL_IDS[16]

    def __init__(self, activation_checkpointing=True):
        super().__init__(GuidedSubpixelUNet(), activation_checkpointing)

    def forward(self, *args, **kwargs):
        result = super().forward(*args, **kwargs)
        if kwargs.get('return_debug', False):
            result[1].update(path=self.model_id, output_head='guided-subpixel-100-32-12')
        return result


def from_local_checkpoint_network(source, *, seed=20261105):
    """Copy every compatible tensor strictly; replace only the six tail tensors.

Accepts a loaded LocalSkip-Direct network (also from frozen experiment code).
Returns an independent CPU FP32 network, not a resume/optimizer conversion.
"""
    scale = getattr(source, 'centering_scale', None)
    if scale not in MODEL_IDS or getattr(source, 'branching_scale', None) != scale or not hasattr(source, 'local_fusion'):
        raise ValueError('Expected H8/H16 LocalSkip-Direct baseline')
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = (H8LocalGuidedSubpixelOIDN if scale == 8 else H16LocalGuidedSubpixelOIDN)()
    old = source.state_dict()
    removed = {f'mono.{layer}.{field}' for layer in ('dec_conv1a','dec_conv1b','dec_conv0') for field in ('weight','bias')}
    added = {f'mono.guided_head.{layer}.{field}' for layer in ('conv','project') for field in ('weight','bias')}
    state = net.state_dict()
    if set(old)-set(state) != removed or set(state)-set(old) != added:
        raise ValueError('Unexpected source architecture or checkpoint keys')
    for key in set(state)-added:
        if old[key].shape != state[key].shape:raise ValueError(f'Shape mismatch: {key}')
        state[key] = old[key].detach().cpu().float().clone()
    net.load_state_dict(state, strict=True)
    return net, dict(model_id=net.model_id, copied_tensors=len(state)-len(added),
                     removed=sorted(removed), new=sorted(added), head_seed=seed,
                     head_trained=False, performance_only=True)
