import os,sys,json,math,time,hashlib,random,argparse,importlib.util
from pathlib import Path
RUN=Path(os.environ.get('H8_KERNEL_RUN','/ssd7/syq/stereo-oidn-migration/outputs/h8-kernel5-on-20261111'))
ROOT=Path('/ssd7/syq/stereo-oidn-migration')
DEPLOY=ROOT/'repo/research/deployments/rtx4090'
PARENT=DEPLOY/'data2/syq/stereo-oidn-scf-h8-localskip-direct-20261101/on'
sys.path.insert(0,str(RUN/'code'))
from stereo_oidn.scf_kernel_head import from_parent_state,MODEL_ID
import torch
import numpy as np
spec=importlib.util.spec_from_file_location('kernel_parent_common',RUN/'parent_common.py')
parent=importlib.util.module_from_spec(spec);sys.modules[spec.name]=parent;spec.loader.exec_module(parent)
base=parent.base
read=base.read;write=base.write;sha=base.sha;record=base.record;state_hash=base.state_hash;save=parent.save
Dataset=parent.Dataset;to_device=parent.to_device;load_geometry=parent.load_geometry;cohort=parent.cohort
CHECKPOINT=PARENT/'results/scf-h8-local-direct-on/attempts/1793585447124424120/checkpoints/epoch-2000.pth'
PARENT_SHA='67702b844fed0b484cf867fbf0c6d2bae4c2fe431dcd57a90f35478e76a8b8b7'
class Pair(torch.nn.Module):
    def __init__(self,baseline=False):
        super().__init__()
        assert sha(CHECKPOINT)==PARENT_SHA
        saved=torch.load(CHECKPOINT,map_location='cpu',weights_only=True)
        assert saved['epoch']==2000 and saved['config']['reuse']=='on'
        old={k.removeprefix('network.'):v for k,v in saved['model_state'].items()}
        if baseline:
            from stereo_oidn.scf_h8_localskip_model import H8LocalSkipDirectOIDN
            self.network=H8LocalSkipDirectOIDN();self.network.load_state_dict(old,strict=True)
            self.initialization={'baseline':True,'parent_sha256':PARENT_SHA}
        else:
            self.network,self.initialization=from_parent_state(old)
            self.initialization.update(parent_sha256=PARENT_SHA,parent=str(CHECKPOINT))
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
