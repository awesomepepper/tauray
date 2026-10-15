"""Independent WC/DC6 PT experiment; old experiments are read-only dependencies."""
import os,sys,json,time,math,hashlib,shutil,argparse
from pathlib import Path
OUT=Path(__file__).resolve().parent
PT=Path('/data2/syq/stereo-oidn-pt-input-20260924')
BASE=Path('/data2/syq/stereo-oidn-official-six-20260919')
WC=Path('/data2/syq/stereo-oidn-warp-concat-20261010')
DC=Path('/data2/syq/stereo-oidn-dc6-20261012')
CACHE=Path('/data1/syq/stereo-oidn-warp-concat-20261010/geometry')
PY='/data3/syq/mono-oidn-official-20260918/env/bin/python'
for k,v in dict(NUMPY_MADVISE_HUGEPAGE='0',PYTHONDONTWRITEBYTECODE='1',TMPDIR=str(OUT/'tmp'),
    XDG_CACHE_HOME=str(OUT/'cache'),TORCHINDUCTOR_CACHE_DIR=str(OUT/'cache/inductor')).items():os.environ.setdefault(k,v)
sys.path.insert(0,str(PT))
import pt_common as pt
base=pt.official
np,torch=pt.np,pt.torch
read,write,sha,record,state_hash=base.read,base.write,base.sha,base.record,base.state_hash
official_loss=base.official_loss
sys.path.insert(0,str(OUT/'code'))
from warp_concat import WarpConcatOIDN, direct_geometry, warp_inputs
from direct_concat import DirectConcat6OIDN
KINDS={'wc':WarpConcatOIDN,'dc6':DirectConcat6OIDN}
class WCPair(WarpConcatOIDN):
    def __init__(self):
        mono,info=base.build_model('mono-ft');super().__init__(mono)
        self.initialization=dict(official=info,model_id=self.model_id,extra_parameters=8640,extra_connections='zero',all_trainable=True)
class DC6Pair(DirectConcat6OIDN):
    def __init__(self):
        mono,info=base.build_model('mono-ft');super().__init__(mono)
        self.initialization=dict(official=info,model_id=self.model_id,extra_parameters=8643,initialization='mean-eye equivalent; duplicated RGB heads',all_trainable=True)
MODEL_REGISTRY={WarpConcatOIDN.model_id:WCPair,DirectConcat6OIDN.model_id:DC6Pair}
def Pair(kind):return {'wc':WCPair,'dc6':DC6Pair}[kind]()
def save_atomic(p,value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+'.tmp');torch.save(value,tmp);tmp.replace(p)
def audit():
    pt.verify_sources()
    a=read(OUT/'audits/approved.json');assert a['complete']
    for p,h in a['files'].items():assert sha(p)==h,p
def load_geometry(state,flags=(False,False,False)):
    d=Path(read(OUT/'geometry-index.json')['states'][state]['ready']['path']).parent
    out={};vf,hf,tr=flags
    for field in ('grid','mask'):
        a=base.spatial(np.load(d/(field+'.npy'),mmap_mode='r'),*flags,grid=field=='grid').copy()
        if field=='grid':
            if hf:a[...,0]*=-1
            if vf:a[...,1]*=-1
            if tr:a=a[...,::-1].copy()
        out[field]=torch.from_numpy(np.ascontiguousarray(a))
    return out
class Dataset(torch.utils.data.Dataset):
    def __init__(self,kind,smoke=False):
        self.kind=kind;self.samples=read(PT/'config/train.json')['samples']
        self.indices=[0,1,4,9,800,801,804,809] if smoke else list(range(len(self.samples)))
        assert len(self.samples)==960
        self._epoch=torch.tensor([1],dtype=torch.int64).share_memory_()
    @property
    def epoch(self):return int(self._epoch[0])
    @epoch.setter
    def epoch(self,v):self._epoch[0]=v
    def __len__(self):return len(self.indices)
    def __getitem__(self,i):
        index=self.indices[i];s=self.samples[index]
        meta=read(pt.DATA/'cache'/s['state']/'state.json')
        color=np.load(s['color_cache'],mmap_mode='r');aux=np.load(meta['aux_cache'],mmap_mode='r')
        if aux.shape[1]==9:aux=aux[:,3:9]
        x=np.concatenate([color,aux],axis=1);y=np.load(meta['target_cache'],mmap_mode='r')
        gen=torch.Generator().manual_seed(20260924+self.epoch*100000+index)
        cp=torch.randperm(3,generator=gen).tolist();np_=torch.randperm(3,generator=gen).tolist()
        x=x[:,cp+[c+3 for c in cp]+[c+6 for c in np_]].copy();y=np.array(y[:,cp],copy=True)
        flags=tuple(torch.rand((),generator=gen).item()<.5 for _ in range(3))
        x=np.ascontiguousarray(base.spatial(x,*flags));y=np.ascontiguousarray(base.spatial(y,*flags))
        if torch.rand((),generator=gen).item()<.01:x[:,:3]=0;y[:]=0
        g=load_geometry(s['state'],flags) if self.kind=='wc' else {}
        return dict(input=torch.from_numpy(x),target=torch.from_numpy(y),geometry=g,id=s['id'])
def to_device(batch,dev):
    return batch['input'].to(dev,non_blocking=True),batch['target'].to(dev,non_blocking=True),{
        k:v.to(dev,non_blocking=True).float() for k,v in batch['geometry'].items()}

