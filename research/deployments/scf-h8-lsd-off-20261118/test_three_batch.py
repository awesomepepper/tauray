"""CPU proof of epoch coverage and 3+3+2 gradient/Adam equivalence."""
from pathlib import Path
import copy,json,sys
sys.path.insert(0,str(Path(__file__).resolve().parent/'h8-lsd-off'))
import torch
from balanced_sampler import EightPairThreeRankSampler

torch.set_num_threads(2)
for epoch in (1,1014,1015):
    streams=[]
    for rank in range(3):
        s=EightPairThreeRankSampler(range(192),rank,20260919);s.set_epoch(epoch)
        streams.append(list(s));assert len(s)==72
    order=torch.randperm(192,generator=torch.Generator().manual_seed(20260919+epoch)).tolist()
    actual=[]
    for step in range(24):
        group=[]
        for micro in range(3):
            for rank in range(3):
                index,weight=streams[rank][step*3+micro]
                if weight:group.append(index)
        assert group==order[step*8:step*8+8]
        actual.extend(group)
    assert sorted(actual)==list(range(192))
    assert [sum(w for _,w in s) for s in streams]==[72,72,48]

torch.manual_seed(42)
ref=torch.nn.Sequential(torch.nn.Linear(4,7),torch.nn.Tanh(),torch.nn.Linear(7,2)).double()
distributed=copy.deepcopy(ref)
opt_ref=torch.optim.Adam(ref.parameters(),lr=1e-4)
opt_dist=torch.optim.Adam(distributed.parameters(),lr=1e-4)
x=torch.randn(16,4,dtype=torch.float64);y=torch.randn(16,2,dtype=torch.float64)
max_error=0.
for step in range(2):
    opt_ref.zero_grad();opt_dist.zero_grad()
    ((ref(x[step*8:step*8+8])-y[step*8:step*8+8])**2).mean().backward()
    ranks=[copy.deepcopy(distributed) for _ in range(3)]
    for rank,model in enumerate(ranks):
        for micro in range(3):
            slot=3*micro+rank;valid=slot<8;index=step*8+(slot if valid else 0)
            loss=((model(x[index:index+1])-y[index:index+1])**2).mean()
            (loss*(3/8)*float(valid)).backward()
    for i,(p,expected) in enumerate(zip(distributed.parameters(),ref.parameters())):
        p.grad=sum(list(m.parameters())[i].grad for m in ranks)/3
        max_error=max(max_error,float((p.grad-expected.grad).abs().max()))
        torch.testing.assert_close(p.grad,expected.grad,rtol=1e-12,atol=1e-12)
    opt_ref.step();opt_dist.step()
    for p,expected in zip(distributed.parameters(),ref.parameters()):torch.testing.assert_close(p,expected,rtol=1e-12,atol=1e-12)
report=dict(complete=True,coverage_pairs=192,optimizer_updates_per_epoch=24,
            pairs_per_update=[3,3,2],zero_weight_padding_pairs_per_epoch=24,
            max_gradient_error=max_error,adam_equivalent_two_updates=True)
dest=Path('/ssd3/syq/scf-h8-lsd-off-20261118/three-gpu-audit-20261126')
(dest/'batch-equivalence.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
