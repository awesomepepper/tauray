"""Official UNetLarge, official initialization/loss and unchanged paired full-frame data."""
import os,sys,json,math,time,hashlib,shutil,argparse
from pathlib import Path
ROOT=Path(__file__).resolve().parent
BASE=Path('/data2/syq/stereo-oidn-official-six-20260919')
EXPORT=Path('/data2/syq/stereo-oidn-native-ft-20261021')
sys.path.insert(0,str(BASE))
import core as base
import numpy as np
import torch
import tza
from model import UNetLarge
read=base.read;write=base.write;sha=base.sha;record=base.record;state_hash=base.state_hash

def save(p,value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+f'.{os.getpid()}.tmp');torch.save(value,tmp);tmp.replace(p)

class Pair(torch.nn.Module):
    def __init__(self):
        super().__init__();torch.manual_seed(20260919)
        self.network=UNetLarge(9,3)
        info=read(EXPORT/'export-audit.json')['embedded_weights']['rt_hdr_calb_cnrm_large']
        assert sha(info['path'])==info['sha256']
        a=tza.Reader(info['path']);state=self.network.state_dict();assert set(a._table)==set(state)
        loaded={}
        for k,v in state.items():
            arr,layout=a[k];assert tuple(arr.shape)==tuple(v.shape) and np.isfinite(arr).all()
            assert layout==('oihw' if v.ndim==4 else 'x')
            loaded[k]=torch.from_numpy(arr.copy()).to(v.dtype)
        self.network.load_state_dict(loaded,strict=True)
        assert all(torch.equal(v,loaded[k]) for k,v in self.network.state_dict().items())
        assert all(p.requires_grad for p in self.parameters())
        self.initialization=dict(**info,exact_load=True,architecture='official UNetLarge(9,3)',
                                 imported_model=str(Path(sys.modules['model'].__file__).resolve()))
    def forward(self,x):
        y=self.network(x.flatten(0,1));return y.reshape(x.shape[0],2,*y.shape[1:])

class Dataset(torch.utils.data.Dataset):
    def __init__(self,smoke=False):
        self.samples=read(BASE/'config/train-off.json')['samples']
        assert len(self.samples)==192 and all(s['reuse']=='off' for s in self.samples)
        if smoke:self.samples=self.samples[:8]
        self._epoch=torch.tensor([1],dtype=torch.int64).share_memory_()
    @property
    def epoch(self):return int(self._epoch[0])
    @epoch.setter
    def epoch(self,x):self._epoch[0]=x
    def __len__(self):return len(self.samples)
    def __getitem__(self,i):
        # Exactly the same RNG draws/order as base.PairedDataset; omit unused geometry only.
        s=self.samples[i];d=base.CACHE/'states'/s['capture_scene']
        gen=torch.Generator().manual_seed(20260919+self.epoch*100000+i)
        color=torch.randperm(3,generator=gen).tolist();normal=torch.randperm(3,generator=gen).tolist()
        channels=color+[c+3 for c in color]+[c+6 for c in normal]
        x=np.array(np.load(d/(s['id']+'.npy'),mmap_mode='r')[:,channels],copy=True)
        y=np.array(np.load(d/'target.npy',mmap_mode='r')[:,color],copy=True)
        flags=tuple(torch.rand((),generator=gen).item()<.5 for _ in range(3))
        x=base.spatial(x,*flags);y=base.spatial(y,*flags)
        if torch.rand((),generator=gen).item()<.01:x[:,:3]=0;y[:]=0
        return dict(input=torch.from_numpy(np.ascontiguousarray(x)),target=torch.from_numpy(np.ascontiguousarray(y)),id=s['id'])

def source_audit():
    a=read(ROOT/'approved.json');assert a['complete']
    for p,digest in a['files'].items():assert sha(p)==digest,p

def prepare(world=2):
    assert world in (1,2)
    p=ROOT/'config/high-ft-off.json';assert not p.exists()
    cfg=read(BASE/'config/mono-ft-off.json')
    cfg.update(name='high-ft-off',model_id='official-unet-large',kind='high-ft',world_size=world,
               per_rank_pair_batch=8//world,gradient_accumulation=8//world,
               output=str(ROOT/'results/high-ft-off'),precision='mixed, official PU and loss; no geometry',
               initialization=record(EXPORT/'weights/rt_hdr_calb_cnrm_large.tza'),
               source_mono_config=record(BASE/'config/mono-ft-off.json'),
               train_manifest=record(BASE/'config/train-off.json'),test_manifest=record(BASE/'config/test-off.json'))
    write(p,cfg)
    for name in ('tmp','cache','logs'):(ROOT/name).mkdir(exist_ok=True)
    print(json.dumps(cfg,indent=2))
if __name__=='__main__':prepare(int(sys.argv[1]) if len(sys.argv)>1 else 2)
