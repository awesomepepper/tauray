import os, sys, json, time, math, hashlib, shutil, argparse
from pathlib import Path
OUT = Path(__file__).resolve().parent
BASE = Path('/data2/syq/stereo-oidn-official-six-20260919')
CACHE = Path('/data1/syq/stereo-oidn-warp-concat-20261010/geometry')
PY = '/data3/syq/mono-oidn-official-20260918/env/bin/python'
os.environ.setdefault('TMPDIR', str(OUT/'tmp'))
os.environ.setdefault('XDG_CACHE_HOME', str(OUT/'cache'))
os.environ.setdefault('TORCHINDUCTOR_CACHE_DIR', str(OUT/'cache/inductor'))
sys.path.insert(0, str(BASE))
import core as base
import numpy as np
import torch
sys.path.insert(0, str(OUT/'code'))
from warp_concat import WarpConcatOIDN, MODEL_ID, GEOMETRY_SCHEMA, direct_geometry, warp_inputs
read, write, sha, record, state_hash = base.read, base.write, base.sha, base.record, base.state_hash
official_loss = base.official_loss

def save_atomic(p, value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+'.tmp');torch.save(value,tmp);tmp.replace(p)

def check_base_source():
    import importlib.util
    spec=importlib.util.spec_from_file_location('wc_frozen_base_trainer',BASE/'train.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module.check_source(True)

def audit():
    check_base_source()
    a=read(OUT/'audits/approved.json');assert a['complete']
    for p,h in a['files'].items():assert sha(p)==h,p

class Pair(WarpConcatOIDN):
    def __init__(self):
        mono, info=base.build_model('mono-ft')
        super().__init__(mono)
        self.initialization=dict(official=info,model_id=MODEL_ID,extra_parameters=8640,
             extra_connections='zero',unchanged_biases=True,all_trainable=True)

MODEL_REGISTRY = {MODEL_ID: Pair}

def cohort(layer, mode):
    if layer=='kitchen': return BASE/'config'/f'test-{mode}.json', BASE/'evaluation-hdr-20260923'/mode
    if layer=='oldnoise':
        p=BASE/'evaluation-train-spot-20260923'/mode;return p/'manifest.json',p
    return BASE/'three-layer-spot-20260923/manifests'/f'{layer}-{mode}.json',BASE/'three-layer-spot-20260923/evaluation'/layer/mode

def load_geometry(sample, index, flags=(False,False,False)):
    d=CACHE/index[sample['id']]['key'];out={};vf,hf,tr=flags
    for field in ('grid','mask'):
        a=np.load(d/(field+'.npy'),mmap_mode='r')
        a=base.spatial(a,*flags,grid=field=='grid').copy()
        if field=='grid':
            if hf:a[...,0]*=-1
            if vf:a[...,1]*=-1
            if tr:a=a[...,::-1].copy()
        out[field]=torch.from_numpy(np.ascontiguousarray(a))
    return out

class Dataset(torch.utils.data.Dataset):
    def __init__(self,reuse,smoke=False):
        self.samples=read(BASE/'config'/f'train-{reuse}.json')['samples']
        if smoke:self.samples=self.samples[:8]
        self.index=read(OUT/'geometry-index.json')['samples']
        self._epoch=torch.tensor([1],dtype=torch.int64).share_memory_()
    @property
    def epoch(self):return int(self._epoch[0])
    @epoch.setter
    def epoch(self,v):self._epoch[0]=v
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

def to_device(batch,dev):
    return batch['input'].to(dev,non_blocking=True),batch['target'].to(dev,non_blocking=True),{
        k:v.to(dev,non_blocking=True).float() for k,v in batch['geometry'].items()}
