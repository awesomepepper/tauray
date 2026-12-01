import os,sys,json,hashlib,math,time,shutil,argparse
from pathlib import Path
OUT=Path(__file__).resolve().parent
CONFIG=json.loads((OUT/'config.json').read_text())
SCALE=CONFIG['source_scale'];REUSE=CONFIG['reuse']
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE','0')
os.environ.setdefault('TMPDIR',str(OUT/'tmp'))
os.environ.setdefault('XDG_CACHE_HOME',str(OUT/'cache'))
os.environ.setdefault('TORCHINDUCTOR_CACHE_DIR',str(OUT/'cache/inductor'))
BASE=Path('/ssd7/syq/stereo-oidn-migration/repo/research/deployments/rtx4090/data2/syq/stereo-oidn-official-six-20260919')
PY='/ssd7/syq/stereo-oidn-migration/environment/rtx4090/bin/python'
CACHE=Path(CONFIG['geometry_cache'])
WEIGHT=Path('/ssd7/syq/stereo-oidn-migration/repo/research/deployments/rtx4090/data2/syq/weights/oidn-2.5.1/rt_hdr_calb_cnrm.tza')
sys.path.insert(0,str(OUT/'code'))
from stereo_oidn.scf_h1_model import H1StereoCenterFusionOIDN as StereoCenterFusionOIDN,MODEL_ID
from stereo_oidn.scf_geometry import SCFGeometry,SCFLevel,geometry_from_ndc_capture
from stereo_oidn.oidn_weights import apply_official_mono_weights,validate_official_initialization_record
sys.path.insert(0,str(BASE))
import core as base
import numpy as np
import torch
read=base.read;write=base.write;sha=base.sha;record=base.record;state_hash=base.state_hash
CANVAS_PADDING=tuple(CONFIG['canvas_padding_yx'])
def geometry_bundle(g, image_size):
    h,w=image_size
    py,px=CANVAS_PADDING
    if (h,w)==(1680,1760):py,px=px,py
    elif (h,w)!=(1760,1680):raise ValueError('unexpected full-frame size')
    levels={s:SCFLevel(*(g[f'{s}_{k}'] for k in ('grid','valid','center_depth','visibility'))) for s in (SCALE,)}
    return SCFGeometry(levels,tuple(image_size),schema='scf-wide-canvas-v2',center_size=(h+2*py,w+2*px))
def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f'.{os.getpid()}.tmp');torch.save(value,tmp);tmp.replace(path)
def source_audit():
    a=read(OUT/'audits/approved.json');assert a['complete']
    for p,h in a['files'].items():assert sha(p)==h,p
def cohort(layer):
    if layer=='kitchen':return BASE/f'config/test-{REUSE}.json',BASE/'evaluation-hdr-20260923'/REUSE
    if layer=='oldnoise':return BASE/'evaluation-train-spot-20260923'/REUSE/'manifest.json',BASE/'evaluation-train-spot-20260923'/REUSE
    return BASE/'three-layer-spot-20260923/manifests'/f'{layer}-{REUSE}.json',BASE/'three-layer-spot-20260923/evaluation'/layer/REUSE
class Pair(torch.nn.Module):
    def __init__(self):
        super().__init__();torch.manual_seed(20260919)
        self.network=StereoCenterFusionOIDN()
        self.initialization=apply_official_mono_weights(self.network,WEIGHT)
        validate_official_initialization_record(self.initialization,model_id=MODEL_ID)
    def forward(self,x,g):
        return self.network(x,geometry_bundle(g,tuple(x.shape[-2:])))
def load_geometry(sample,index,flags=(False,False,False)):
    directory=CACHE/index[sample['id']]['key'];vf,hf,tr=flags;out={}
    for scale in (SCALE,):
        for field in ('grid','valid','center_depth','visibility'):
            k=f'{scale}_{field}';a=np.load(directory/(k+'.npy'),mmap_mode='r')
            a=base.spatial(a,vf,hf,tr,field=='grid').copy()
            if field=='grid':
                if hf:a[...,0]*=-1
                if vf:a[...,1]*=-1
                if tr:a=a[...,::-1].copy()
            out[k]=torch.from_numpy(np.ascontiguousarray(a))
    return out
class Dataset(torch.utils.data.Dataset):
    def __init__(self,smoke=False):
        self.samples=read(BASE/f'config/train-{REUSE}.json')['samples']
        assert len(self.samples)==192 and all(s['reuse']==REUSE for s in self.samples)
        if smoke:self.samples=self.samples[:8]
        self.index=read(OUT/'geometry-index.json')['samples']
        self._epoch=torch.tensor([1],dtype=torch.int64).share_memory_()
    @property
    def epoch(self):return int(self._epoch[0])
    @epoch.setter
    def epoch(self,x):self._epoch[0]=x
    def __len__(self):return len(self.samples)
    def __getitem__(self,i):
        s=self.samples[i];d=base.CACHE/'states'/s['capture_scene']
        gen=torch.Generator().manual_seed(20260919+self.epoch*100000+i)
        color=torch.randperm(3,generator=gen).tolist();normal=torch.randperm(3,generator=gen).tolist()
        channels=color+[c+3 for c in color]+[c+6 for c in normal]
        x=np.array(np.load(d/(s['id']+'.npy'),mmap_mode='r')[:,channels],copy=True)
        y=np.array(np.load(d/'target.npy',mmap_mode='r')[:,color],copy=True)
        flags=tuple(torch.rand((),generator=gen).item()<.5 for _ in range(3))
        x=base.spatial(x,*flags);y=base.spatial(y,*flags)
        if torch.rand((),generator=gen).item()<.01:x[:,:3]=0;y[:]=0
        return dict(input=torch.from_numpy(np.ascontiguousarray(x)),target=torch.from_numpy(np.ascontiguousarray(y)),
                    geometry=load_geometry(s,self.index,flags),id=s['id'])
def to_device(batch,device):
    return batch['input'].to(device,non_blocking=True),batch['target'].to(device,non_blocking=True),{
        k:v.to(device,non_blocking=True).float() for k,v in batch['geometry'].items()}
