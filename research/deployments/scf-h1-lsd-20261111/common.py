import os,sys,json,math,time,hashlib,random,argparse,importlib.util
from pathlib import Path
RUN=Path(os.environ.get('H1_LSD_RUN','/ssd7/syq/stereo-oidn-migration/outputs/scf-h1-lsd-on-20261111'))
ROOT=Path('/ssd7/syq/stereo-oidn-migration')
DEPLOY=ROOT/'repo/research/deployments/rtx4090'
PARENT=ROOT/'repo/research/deployments/rtx4090-h1/on'
sys.path.insert(0,str(RUN/'code'))
from stereo_oidn.scf_h1_localskip_model import H1LocalSkipDirectOIDN,MODEL_ID
from stereo_oidn.oidn_weights import apply_official_mono_weights,validate_official_initialization_record
import torch
import numpy as np
spec=importlib.util.spec_from_file_location('h1_parent_common',RUN/'parent_common.py')
parent=importlib.util.module_from_spec(spec);sys.modules[spec.name]=parent;spec.loader.exec_module(parent)
base=parent.base
read=base.read;write=base.write;sha=base.sha;record=base.record;state_hash=base.state_hash;save=parent.save
Dataset=parent.Dataset;to_device=parent.to_device;load_geometry=parent.load_geometry;cohort=parent.cohort
CHECKPOINT=PARENT/'results/scf-h1-on/attempts/1793812104248581116/checkpoints/epoch-2000.pth'
PARENT_SHA='ee9d69aefeca5d5e4ef6cb0f0ab2d2ebabedff6d6f944c7141566d0f7fb1f719'
class Pair(torch.nn.Module):
    def __init__(self,baseline=False):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(20260919)
            if baseline:
                assert sha(CHECKPOINT)==PARENT_SHA
                saved=torch.load(CHECKPOINT,map_location='cpu',weights_only=True)
                assert saved['epoch']==2000 and saved['config']['reuse']=='on'
                from stereo_oidn.scf_h1_model import H1StereoCenterFusionOIDN
                self.network=H1StereoCenterFusionOIDN()
                self.network.load_state_dict({k.removeprefix('network.'):v for k,v in saved['model_state'].items()},strict=True)
                self.initialization={'baseline':True,'checkpoint_sha256':PARENT_SHA}
            else:
                self.network=H1LocalSkipDirectOIDN()
                self.initialization=apply_official_mono_weights(self.network,parent.WEIGHT)
                validate_official_initialization_record(self.initialization,model_id=MODEL_ID)
                assert all(p.requires_grad for p in self.network.parameters())
    def forward(self,x,g):return self.network(x,parent.geometry_bundle(g,tuple(x.shape[-2:])))
def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
def rng_state(device):
    n=np.random.get_state()
    return dict(cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(device),python_rng=random.getstate(),numpy_rng=(n[0],torch.from_numpy(n[1].astype(np.int64)),n[2],n[3],n[4]))
def restore_rng(r,device):
    torch.set_rng_state(r['cpu_rng']);torch.cuda.set_rng_state(r['cuda_rng'],device);random.setstate(r['python_rng'])
    n=r['numpy_rng'];np.random.set_state((n[0],n[1].numpy().astype(np.uint32),n[2],n[3],n[4]))
def equal(a,b):
    if torch.is_tensor(a):return torch.is_tensor(b) and torch.equal(a.cpu(),b.cpu())
    if isinstance(a,dict):return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)):return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return a==b

def source_audit():
    a=read(RUN/'audits/sources.json')
    for p,h in a['files'].items():assert sha(p)==h,p
    return a
