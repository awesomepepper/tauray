"""PT caches already contain exposure-normalized official PU FP16 colors.

No RAW reader, exposure multiplication, PU transform, or normal conversion here.
Only channels 3:9 of legacy nine-channel auxiliary archives are consumed.
"""
from pathlib import Path
import json
import numpy as np
import torch

class PTDataset(torch.utils.data.Dataset):
    def __init__(self,smoke=False):
        # Delay import to keep common's initialization acyclic.
        from common import RUN,base,load_geometry
        self.base=base;self.load_geometry=load_geometry
        manifest=json.loads((RUN/'pt-bindings.json').read_text())
        assert manifest['complete']
        self.samples=manifest['train']
        assert len(self.samples)==960 and all(s['split']=='train' and s['scene']!='kitchen' for s in self.samples)
        if smoke:
            chosen=[s for s in self.samples if s['state'] in ('bathroom-d1-p00','living-room-d1-p00')]
            assert len(chosen)==20
            self.samples=(chosen*3)[:48]
        self.index=json.loads((RUN/'geometry-index.json').read_text())['samples']
        self._epoch=torch.tensor([1],dtype=torch.int64).share_memory_()
    def __getstate__(self):
        d=dict(self.__dict__);d.pop('base');d.pop('load_geometry');return d
    def __setstate__(self,state):
        from common import base,load_geometry
        self.__dict__.update(state);self.base=base;self.load_geometry=load_geometry
    @property
    def epoch(self):return int(self._epoch[0])
    @epoch.setter
    def epoch(self,value):self._epoch[0]=value
    def __len__(self):return len(self.samples)
    def __getitem__(self,index):
        s=self.samples[index]
        color=np.load(s['color_cache'],mmap_mode='r')
        aux=np.load(s['aux_cache'],mmap_mode='r')
        if aux.shape[1]==9:aux=aux[:,3:9]
        assert color.shape==(2,3,1760,1680) and aux.shape==(2,6,1760,1680)
        x=np.concatenate((color,aux),axis=1)
        y=np.load(s['target_cache'],mmap_mode='r')
        gen=torch.Generator().manual_seed(20260924+self.epoch*100000+index)
        cp=torch.randperm(3,generator=gen).tolist();normal=torch.randperm(3,generator=gen).tolist()
        x=x[:,cp+[c+3 for c in cp]+[c+6 for c in normal]].copy();y=np.array(y[:,cp],copy=True)
        flags=tuple(torch.rand((),generator=gen).item()<.5 for _ in range(3))
        x=np.ascontiguousarray(self.base.spatial(x,*flags));y=np.ascontiguousarray(self.base.spatial(y,*flags))
        if torch.rand((),generator=gen).item()<.01:x[:,:3]=0;y[:]=0
        return dict(input=torch.from_numpy(x),target=torch.from_numpy(y),geometry=self.load_geometry(s,self.index,flags),id=s['id'])
