"""Independent PT baseline; no registration under existing mono-ft-on/off IDs."""
import hashlib,importlib.util,json,sys
from pathlib import Path
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
REGISTRY=json.loads((HERE/'registry.json').read_text())
PACKAGE=Path(REGISTRY['package'])
core_path=Path(REGISTRY['shared_core'])
spec=importlib.util.spec_from_file_location('mono_ft_pt_official_core',core_path)
official=importlib.util.module_from_spec(spec);spec.loader.exec_module(official)
read=official.read;write=official.write;sha=official.sha;record=official.record

def verify_package():
    checked={}
    for line in (PACKAGE/'SHA256SUMS').read_text().splitlines():
        digest,relative=line.split(maxsplit=1);relative=relative.lstrip('*')
        path=PACKAGE/relative
        assert path.resolve().is_relative_to(PACKAGE.resolve()),relative
        assert sha(path)==digest,path
        checked[relative]=digest
    manifest=read(PACKAGE/'MANIFEST.json')
    for rec in manifest['files']:
        p=PACKAGE/rec['path'];assert sha(p)==rec['sha256'] and p.stat().st_size==rec['bytes'],p
    assert sha(REGISTRY['weights']['path'])==REGISTRY['weights']['sha256']
    return checked

def strict_restore(net,saved):
    cfg=saved['config']
    assert cfg==read(PACKAGE/'metadata/config.json')
    assert cfg['name']=='mono-ft-pt' and cfg['kind']=='mono-ft' and cfg['model_id']=='mono'
    assert saved['epoch']==400 and saved['step']==48000
    assert saved['initial_sha256']==REGISTRY['initial_sha256']
    # No prefix rewriting, discarded tensors, or fallback to strict=False.
    net.load_state_dict(saved['model_state'],strict=True)
    assert official.state_hash(net)==saved['model_sha256']==REGISTRY['model_sha256']
    return net

def load_baseline(name='mono-ft-pt',device='cpu',dtype=torch.float32):
    if name!=REGISTRY['baseline_id']:raise KeyError(f'Independent baseline ID required: {name}')
    verify_package()
    net=official.PairNetwork('mono-ft')
    initialization=read(PACKAGE/'metadata/initialization.json')
    assert initialization['official']['exact_load'] and initialization['official']['official_tensor_count']==32
    assert sha(official.WEIGHT)==initialization['official']['source']['sha256']
    assert official.state_hash(net)==initialization['initial_sha256']==REGISTRY['initial_sha256']
    saved=torch.load(REGISTRY['weights']['path'],map_location='cpu',weights_only=True)
    strict_restore(net,saved)
    return net.eval().to(device=device,dtype=dtype)

def prepare_input(noisy_linear,albedo,normal,device='cpu',dtype=torch.float32):
    """Build [1,2,9,H,W] from linear RAW and original AOVs, never a PU cache.

    Reference/target and cached training exposure are deliberately not arguments.
    The CPU FP32 path supports contract tests; GPU evaluation uses FP16 inputs.
    """
    if noisy_linear.dtype!=np.float32:
        raise ValueError('Expected linear float32 noisy input; FP16 training PU caches are not evaluation inputs')
    if noisy_linear.ndim!=4 or noisy_linear.shape[:2]!=(2,3):raise ValueError('Expected two RGB eyes')
    if albedo.shape!=noisy_linear.shape or normal.shape!=noisy_linear.shape:raise ValueError('AOV shape mismatch')
    for a in (noisy_linear,albedo,normal):
        if not np.isfinite(a).all():raise ValueError('Non-finite input')
    if noisy_linear.min()<0:raise ValueError('PT evaluation requires nonnegative linear radiance')
    exposure,eyes=official.pair_exposure(noisy_linear)
    noisy=torch.from_numpy(noisy_linear).to(device=device,dtype=torch.float32)
    alb=torch.as_tensor(np.clip(albedo,0,1),device=device,dtype=torch.float32)
    nrm=torch.as_tensor(np.clip(normal,-1,1)*.5+.5,device=device,dtype=torch.float32)
    pu=official.PUTransferFunction().forward(noisy*exposure)  # no training-only clamp(max=1)
    x=torch.cat((pu,alb,nrm),1).unsqueeze(0).to(dtype=dtype)
    return x,exposure,eyes

@torch.inference_mode()
def infer(net,x,exposure):
    with torch.autocast('cuda',dtype=torch.float16,enabled=x.device.type=='cuda'):
        pred=net(x,None)
    output=official.PUTransferFunction().inverse(pred[0].float().clamp(min=0))/exposure
    if not torch.isfinite(output).all():raise ValueError('Non-finite prediction')
    return output
