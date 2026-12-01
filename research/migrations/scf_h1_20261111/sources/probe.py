"""Full-frame memory/optimizer probe before two-rank smoke."""
import sys,time,json
from pathlib import Path
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P/'on'))
from common import *
torch.set_num_threads(4);torch.backends.cudnn.benchmark=True
device=torch.device('cuda:0');net=Pair().to(device).train()
directory=next(d for d in sorted((P/'on/geometry').iterdir()) if (d/'ready.json').exists())
g={f'1_{k}':torch.from_numpy(np.load(directory/f'1_{k}.npy'))[None].to(device) for k in ('grid','valid','center_depth','visibility')}
x=torch.rand(1,2,9,1760,1680,device=device);y=x[:,:,:3].clone()
objective=base.official_loss().to(device);opt=torch.optim.Adam(net.parameters(),lr=2e-6);scaler=torch.amp.GradScaler(init_scale=32.)
start=time.time()
with torch.autocast('cuda'):
    pred=net(x,g);loss=objective(pred.flatten(0,1),y.flatten(0,1))
print('FORWARD',float(loss.detach()),'gib',torch.cuda.max_memory_allocated()/2**30,flush=True)
scaler.scale(loss).backward();scaler.unscale_(opt)
assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
scaler.step(opt);scaler.update();torch.cuda.synchronize()
r=dict(complete=True,seconds=time.time()-start,peak_gib=torch.cuda.max_memory_allocated()/2**30,loss=float(loss.detach()),optimizer_updates=sorted({int(s['step']) for s in opt.state.values()}),shape=list(x.shape))
write(P/'audits/fullframe-probe.json',r);print(r,flush=True)
