"""Subprocess-only parity worker: isolates frozen and integrated import graphs."""
import sys, hashlib, json
from pathlib import Path
import torch

torch.set_num_threads(2)
mode,kind,weights=sys.argv[1:]
repo=Path(__file__).resolve().parents[3]
snap=repo/'research/server_experiments/snapshots'
base=snap/'stereo-oidn-official-six-20260919'
torch.manual_seed(20260919)
if mode=='integrated':
    sys.path.insert(0,str(repo/'research/stereo_oidn'))
    from stereo_oidn.server_models import build_server_model
    pair=build_server_model(kind,weights=weights)
    net=pair.network
else:
    code=(snap/'stereo-oidn-scf-20261008/code') if kind=='scf' else base/'code'
    sys.path.insert(0,str(code))
    from stereo_oidn.oidn_weights import apply_official_mono_weights
    if kind in ('mono-ft','wc','dc6'):
        sys.path.insert(0,str(base/'upstream/training'))
        from model import UNet
        import tza
        mono=UNet(9,3)
        archive=tza.Reader(weights)
        assert set(archive._table)==set(mono.state_dict())
        mono.load_state_dict({k:torch.from_numpy(archive[k][0].copy()).float()
                              for k in mono.state_dict()},strict=True)
        if kind=='wc':
            sys.path.insert(0,str(snap/'stereo-oidn-warp-concat-20261010/code'))
            from warp_concat import WarpConcatOIDN
            net=WarpConcatOIDN(mono)
        elif kind=='dc6':
            sys.path.insert(0,str(snap/'stereo-oidn-dc6-20261012/code'))
            from direct_concat import DirectConcat6OIDN
            net=DirectConcat6OIDN(mono)
        else:net=mono
    else:
        if kind=='scf':
            from stereo_oidn.scf_model import StereoCenterFusionOIDN
            net=StereoCenterFusionOIDN()
        elif kind in ('pa-v','pa-w','pa-vw'):
            sys.path.insert(0,str(snap/'stereo-oidn-pa-ablation-20261007/code'))
            from pa_variants import PAAblation
            net=PAAblation(kind)
        else:
            from stereo_oidn.models import PreActivationH4H2CenteredTrunkStereoOIDN,CompactH4H2CenteredTrunkStereoOIDN
            net={'pa':PreActivationH4H2CenteredTrunkStereoOIDN,'c':CompactH4H2CenteredTrunkStereoOIDN}[kind]()
        apply_official_mono_weights(net,weights)

def digest(state):
    h=hashlib.sha256()
    for k,v in sorted(state.items()):h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

initial=digest(net.state_dict())
torch.manual_seed(42)
x=torch.rand(1,2,9,32,32)
def grid(h,w):
    y,z=torch.meshgrid(torch.arange(h),torch.arange(w),indexing='ij')
    return torch.stack(((z+.5)*2/w-1,(y+.5)*2/h-1),-1).float()[None,None].repeat(1,2,1,1,1)
if kind=='scf':
    from stereo_oidn.scf_geometry import SCFGeometry,SCFLevel
    g=SCFGeometry({s:SCFLevel(grid(32//s,32//s),*[torch.ones(1,2,1,32//s,32//s)]*3) for s in (2,4)},(32,32))
elif kind=='wc':g={'grid':grid(32,32),'mask':torch.ones(1,2,1,32,32)}
elif kind in ('mono-ft','dc6'):g=None
else:
    from stereo_oidn.geometry import GeometryBundle,materialize_geometry_pyramid
    kw={k:torch.ones(1,2,1,32,32) for k in ('depth','eye_to_center_splat_mask','center_to_eye_mask','stereo_safe_mask','risk_mask')}
    kw['risk_mask'].zero_();kw.update(eye_to_center_splat=grid(32,32),center_to_eye_grid=grid(32,32))
    g=materialize_geometry_pyramid(GeometryBundle(**kw),scales=(1,2,4,8,16))
if mode=='integrated':out=pair(x,g)
elif kind=='mono-ft':out=net(x.flatten(0,1)).reshape(1,2,3,32,32)
else:out=net(x,g)
loss=(out-torch.rand_like(out)).square().mean()
opt=torch.optim.Adam(net.parameters(),lr=5e-5);loss.backward();opt.step()
assert torch.isfinite(out).all() and all(torch.isfinite(p).all() for p in net.parameters())
print(json.dumps(dict(initial=initial,output=digest({'output':out}),updated=digest(net.state_dict()),loss=float(loss.detach()))))
