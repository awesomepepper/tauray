"""Eight distinct pairs per DDP update on three ranks: 3 + 3 + 2.

All ranks execute three forwards/backwards. Rank 2's last slot has zero
weight, preserving collective ordering without changing the effective batch.
DDP averages three gradients, so each real pair's loss is multiplied by 3/8.
"""
import torch
from torch.utils.data import Dataset,Sampler

class WeightedDataset(Dataset):
    def __init__(self,base):self.base=base
    def __len__(self):return len(self.base)
    @property
    def epoch(self):return self.base.epoch
    @epoch.setter
    def epoch(self,value):self.base.epoch=value
    def __getitem__(self,item):
        index,weight=item
        batch=self.base[index]
        batch['pair_weight']=float(weight)
        return batch

class EightPairThreeRankSampler(Sampler):
    def __init__(self,data,rank,seed):
        assert rank in (0,1,2) and len(data)%8==0
        self.size=len(data);self.rank=rank;self.seed=seed;self.epoch=0
    def set_epoch(self,epoch):self.epoch=epoch
    def __len__(self):return self.size//8*3
    def __iter__(self):
        gen=torch.Generator().manual_seed(self.seed+self.epoch)
        order=torch.randperm(self.size,generator=gen).tolist()
        for start in range(0,self.size,8):
            for micro in range(3):
                slot=micro*3+self.rank
                yield (order[start+slot],1.) if slot<8 else (order[start],0.)
