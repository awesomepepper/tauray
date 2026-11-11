"""Diagnostic only: proposed larger official tile, not a formal training run."""
import time
from core import *
torch.set_num_threads(4)
d=CACHE/'states/bathroom-d1-p00'
s=read(ROOT/'config/train-off.json')['samples'][0]
tile=768;box=(256,256,tile,tile)
x=np.load(d/(s['id']+'.npy'),mmap_mode='r')[:,:,256:256+tile,256:256+tile]
y=np.load(d/'target.npy',mmap_mode='r')[:,:,256:256+tile,256:256+tile]
g=transform_geometry({k:np.load(d/(k+'.npy'),mmap_mode='r') for k in GEO_FIELDS},box,(False,False,False),tile)
result=[]
for kind in ['mono-ft','pa','c']:
    torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();model=PairNetwork(kind).cuda();objective=official_loss().cuda()
    xx=torch.from_numpy(x.copy()).cuda().unsqueeze(0).repeat(4,1,1,1,1)
    yy=torch.from_numpy(y.copy()).cuda().unsqueeze(0).repeat(4,1,1,1,1)
    gg={k:torch.from_numpy(v).cuda().unsqueeze(0).repeat(4,*([1]*v.ndim)) for k,v in g.items()}
    opt=torch.optim.Adam(model.parameters(),lr=2e-6);scaler=torch.amp.GradScaler();start=time.time()
    for i in range(2):
        opt.zero_grad()
        with torch.autocast('cuda'):
            pred=model(xx,gg);loss=objective(pred.flatten(0,1),yy.flatten(0,1))
        assert torch.isfinite(loss)
        scaler.scale(loss).backward();scaler.step(opt);scaler.update()
    torch.cuda.synchronize()
    row=dict(kind=kind,tile=tile,per_gpu_pairs=4,loss=float(loss.detach()),
        peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
        seconds=time.time()-start,optimizer_steps=sorted({int(v['step']) for v in opt.state.values()}))
    result.append(row);print('CROP PROBE',row,flush=True)
    del model,opt,scaler,pred,loss,xx,yy,gg;torch.cuda.empty_cache()
write(ROOT/'audits/crop-768-memory.json',dict(diagnostic_only=True,results=result))
