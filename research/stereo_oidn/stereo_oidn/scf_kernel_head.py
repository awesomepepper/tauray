"""H8 LocalSkip-Direct, replacing only H2 -> RGB by a shared K5 kernel head."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .models import OIDNBalancedUNet
from .scf_h8_localskip_model import H8LocalSkipDirectOIDN
from .kernel5 import apply_kernel5

MODEL_ID = 'centered-trunk-h8-h8-scf-local-direct-kernel5-splat'
HEAD_SEED = 20261111


class KernelHead5(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Conv2d(100, 32, 3, padding=1)
        self.project = nn.Conv2d(32, 64, 1)
        self.refine = nn.Conv2d(25, 16, 1)
        self.logits = nn.Conv2d(16, 25, 1)
        for layer in (self.encode, self.refine):
            nn.init.kaiming_normal_(layer.weight, nonlinearity='relu')
            nn.init.zeros_(layer.bias)
        with torch.no_grad():
            base = torch.empty(16, 32, 1, 1)
            nn.init.kaiming_normal_(base, nonlinearity='linear')
            self.project.weight.copy_(base.repeat_interleave(4, dim=0))
            self.project.bias.zero_()
            nn.init.normal_(self.logits.weight, std=1e-3)
            self.logits.bias.zero_()
            self.logits.bias[12] = math.log(24)

    def predict_logits(self, h2, raw):
        if h2.shape[:2] != (raw.shape[0], 64) or raw.shape[1] != 9 or tuple(2*v for v in h2.shape[-2:]) != raw.shape[-2:]:
            raise ValueError('Expected aligned H2x64 and full-resolution native-eye 9 channels')
        code = F.pixel_shuffle(self.project(F.relu(self.encode(torch.cat((h2, F.pixel_unshuffle(raw, 2)), 1)))), 2)
        return self.logits(F.relu(self.refine(torch.cat((code, raw), 1))))

    def forward(self, h2, raw):
        return apply_kernel5(self.predict_logits(h2, raw), raw[:, :3])


class KernelUNet(OIDNBalancedUNet):
    def __init__(self):
        super().__init__()
        for name in ('dec_conv1a', 'dec_conv1b', 'dec_conv0'):
            delattr(self, name)
        self.kernel_head = KernelHead5()

    def decode_h2_to_output_compact(self, h2, raw_input):
        return self.kernel_head(h2, raw_input)

    def decode_h2_to_output(self, h2, raw_input):
        return self.kernel_head(h2, raw_input), {'h2': h2, 'head': 'kernel5'}


class H8LocalKernel5OIDN(H8LocalSkipDirectOIDN):
    model_id = MODEL_ID

    def __init__(self, activation_checkpointing=True):
        super().__init__(KernelUNet(), activation_checkpointing)


def from_parent_state(old, seed=HEAD_SEED):
    """Strict 38 retained tensors; exactly six removed, eight independently new."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = H8LocalKernel5OIDN()
    state = net.state_dict()
    removed = {f'mono.{layer}.{field}' for layer in ('dec_conv1a', 'dec_conv1b', 'dec_conv0') for field in ('weight', 'bias')}
    added = {f'mono.kernel_head.{layer}.{field}' for layer in ('encode', 'project', 'refine', 'logits') for field in ('weight', 'bias')}
    assert set(old)-set(state) == removed
    assert set(state)-set(old) == added
    for key in set(state)-added:
        assert state[key].shape == old[key].shape, key
        state[key] = old[key].detach().cpu().clone()
    net.load_state_dict(state, strict=True)
    assert all(torch.equal(net.state_dict()[k], old[k].cpu()) for k in set(state)-added)
    assert all(p.requires_grad for p in net.parameters())
    return net, dict(model_id=MODEL_ID, copied=sorted(set(state)-added), removed=sorted(removed),
                     new=sorted(added), head_seed=seed, all_trainable=True)
