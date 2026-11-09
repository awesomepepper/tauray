"""Portable constructors for server experiments, separate from the legacy ABC CLI.

Inputs are already preprocessed PU-domain [B,2,9,H,W]. This module does not
silently choose exposure, read data, load checkpoints, or launch training.
"""
from pathlib import Path
import torch
from torch import nn
from .models import OIDNBalancedUNet, PreActivationH4H2CenteredTrunkStereoOIDN, CompactH4H2CenteredTrunkStereoOIDN
from .scf_model import StereoCenterFusionOIDN
from .scf_h4_model import H4ReturnStereoCenterFusionOIDN
from .scf_h4_localskip_model import H4LocalSkipDirectOIDN, H4LocalSkipResidualOIDN
from .scf_h2_model import H2StereoCenterFusionOIDN
from .scf_h1_model import H1StereoCenterFusionOIDN
from .scf_h8_model import H8StereoCenterFusionOIDN
from .scf_2slot_model import TwoSlotStereoCenterFusionOIDN, build_official_two_slot
from .oidn_weights import apply_official_mono_weights
from .geometry import GeometryBundle, materialize_geometry_pyramid

MODEL_IDS = {
    'mono-ft': 'mono',
    'pa': 'centered-trunk-h4-h2-pa-splat',
    'c': 'centered-trunk-h4-h2-compact-splat',
    'pa-v': 'centered-trunk-h4-h2-pa-v-splat',
    'pa-w': 'centered-trunk-h4-h2-pa-w-splat',
    'pa-vw': 'centered-trunk-h4-h2-pa-vw-splat',
    'scf': 'centered-trunk-h4-h2-scf-splat',
    'scf-h4': 'centered-trunk-h4-h4-scf-splat',
    'scf-h4-local-direct': 'centered-trunk-h4-h4-scf-local-direct-splat',
    'scf-h4-local-residual': 'centered-trunk-h4-h4-scf-local-residual-splat',
    'scf-h2': 'centered-trunk-h2-h2-scf-splat',
    'scf-h1': 'centered-trunk-h1-h1-scf-splat',
    'scf-h8': 'centered-trunk-h8-h8-scf-splat',
    'scf-2slot': 'centered-trunk-h4-h4-scf-2slot-wide-splat',
    'wc': 'warp-concat-oidn',
    'dc6': 'direct-concat-6ch-oidn',
}

class ServerPair(nn.Module):
    def __init__(self, kind, network, initialization):
        super().__init__()
        self.kind, self.network, self.initialization = kind, network, initialization
        self.model_id = MODEL_IDS[kind]

    def forward(self, value, geometry=None):
        if value.ndim != 5 or value.shape[1:3] != (2, 9):
            raise ValueError('Expected [B,2,9,H,W] preprocessed paired input')
        if any(s % 16 for s in value.shape[-2:]):
            raise ValueError('Pad each eye to a multiple of 16 before calling the model')
        if self.kind == 'mono-ft':
            y = self.network(value.flatten(0, 1))
            return y.reshape(value.shape[0], 2, 3, *value.shape[-2:])
        if self.kind in ('pa', 'c', 'pa-v', 'pa-w', 'pa-vw'):
            if isinstance(geometry, dict):
                geometry = GeometryBundle(**geometry)
            if not isinstance(geometry, GeometryBundle):
                raise TypeError('PA/C require their own GeometryBundle, not SCF or WC geometry')
            geometry = materialize_geometry_pyramid(geometry, scales=(1,2,4,8,16))
        if self.kind in ('scf', 'scf-h4', 'scf-h2', 'scf-h1', 'scf-h8', 'scf-2slot', 'scf-h4-local-direct', 'scf-h4-local-residual') and isinstance(geometry, dict):
            from .scf_geometry import SCFGeometry, SCFLevel
            scales = (1,) if self.kind == 'scf-h1' else (2,) if self.kind == 'scf-h2' else ((4,) if self.kind in ('scf-h4', 'scf-2slot') else (2,4))
            if self.kind == 'scf-h8': scales = (8,)
            if self.kind in ('scf-h4-local-direct', 'scf-h4-local-residual'): scales = (4,)
            levels = {s: SCFLevel(*(geometry[f'{s}_{k}'] for k in
                      ('grid', 'valid', 'center_depth', 'visibility'))) for s in scales}
            geometry = SCFGeometry(levels, tuple(value.shape[-2:]))
        return self.network(value, geometry)

def build_server_model(kind, *, weights=None, random_init=False, seed=20260919):
    """Official-init by default; random initialization requires explicit opt-in.

    Geometry contracts and checkpoint key layouts stay distinct. Loading an old
    checkpoint must use strict=True; no automatic prefix stripping is done.
    """
    if kind not in MODEL_IDS:
        inverse = {v:k for k,v in MODEL_IDS.items()}
        if kind not in inverse: raise ValueError(f'Unknown server model {kind!r}')
        kind = inverse[kind]
    if random_init and weights is not None:
        raise ValueError('Choose official weights or explicit random_init, not both')
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        if kind == 'scf-2slot':
            if random_init:
                network, info = TwoSlotStereoCenterFusionOIDN(), {'random_init': True}
            else:
                network, info = build_official_two_slot(weights)
        elif kind in ('mono-ft','wc','dc6'):
            from .warp_concat import WarpConcatOIDN
            from .direct_concat import DirectConcat6OIDN
            mono = OIDNBalancedUNet()
            info = {'random_init': True} if random_init else apply_official_mono_weights(mono, weights)
            network = {'mono-ft': lambda: mono, 'wc': lambda: WarpConcatOIDN(mono),
                       'dc6': lambda: DirectConcat6OIDN(mono)}[kind]()
        else:
            factories = {'pa': PreActivationH4H2CenteredTrunkStereoOIDN,
                         'c': CompactH4H2CenteredTrunkStereoOIDN,
                         'scf': StereoCenterFusionOIDN,
                         'scf-h2': H2StereoCenterFusionOIDN,
                         'scf-h1': H1StereoCenterFusionOIDN,
                         'scf-h8': H8StereoCenterFusionOIDN,
                         'scf-h4': H4ReturnStereoCenterFusionOIDN}
            factories.update({'scf-h4-local-direct': H4LocalSkipDirectOIDN,
                              'scf-h4-local-residual': H4LocalSkipResidualOIDN})
            if kind in factories:
                network = factories[kind]()
            else:
                from .pa_variants import PAAblation
                network = PAAblation(kind)
            info = {'random_init': True} if random_init else apply_official_mono_weights(network, weights)
    return ServerPair(kind, network, info)

def main():
    import argparse, json
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=list(MODEL_IDS), required=True)
    parser.add_argument('--weights', type=Path)
    parser.add_argument('--random-init', action='store_true')
    args=parser.parse_args()
    net=build_server_model(args.model, weights=args.weights, random_init=args.random_init)
    print(json.dumps(dict(model_id=net.model_id, parameters=sum(p.numel() for p in net.parameters()),
                         initialization=net.initialization, source=__file__), indent=2))

if __name__ == '__main__': main()
