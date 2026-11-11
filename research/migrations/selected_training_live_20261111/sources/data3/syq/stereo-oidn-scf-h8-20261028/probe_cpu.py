"""Real full-frame official-loss optimizer probe; CUDA checked separately."""
from pathlib import Path
import sys,time
P=Path(__file__).resolve().parent;sys.path.insert(0,str(P/'on'))
from common import *
torch.set_num_threads(8);sample=Dataset()[0]
x=sample['input'][None].float();target=sample['target'][None].float()
g={k:v[None] for k,v in sample['geometry'].items()}
net=Pair().train();opt=torch.optim.Adam(net.parameters(),lr=2e-6);objective=base.official_loss();before=state_hash(net)
start=time.time();y=net(x,g);loss=objective(y.flatten(0,1),target.flatten(0,1))
print('CPU_FORWARD',float(loss.detach()),flush=True);loss.backward()
assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
opt.step();assert state_hash(net)!=before and torch.isfinite(loss)
write(P/'audits/cpu-fullframe.json',dict(complete=True,device='cpu',cuda_ddp_validated=False,
    sample=sample['id'],shape=list(x.shape),loss=float(loss.detach()),seconds=time.time()-start,
    official=net.initialization,parameters=sum(p.numel() for p in net.parameters())))
print('CPU_PASS',time.time()-start,flush=True)
