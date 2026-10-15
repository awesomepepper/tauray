"""Resume only the three reuse-on runs; keep approved training sources immutable."""
import sys,os,time,subprocess,fcntl,datetime,contextlib,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from core import *
sys.path.insert(0,str(ROOT))  # core also exposes upstream/training/train.py
from train import check_source
from run_pipeline import run

HERE=Path(__file__).resolve().parent
GPUS=['GPU-e2d175d1-1274-a896-ab0d-9d3323a1ade6','GPU-17b043b5-1d91-1224-f151-ae4faeffe4fc']
COMPLETED=['mono-ft-off','pa-off','c-off']
REMAINING=['mono-ft-on','pa-on','c-on']

def completed_check(name):
    d=ROOT/'results'/name;s=read(d/'status.json')
    assert s['stage']=='complete' and s['epoch']==2000 and s['step']==48000
    for rel,h in read(d/'source.json').items():assert sha(ROOT/rel)==h,rel
    cp=d/'checkpoints/epoch-2000.pth';obj=torch.load(cp,map_location='cpu',weights_only=True)
    net=PairNetwork(read(d/'config.json')['kind']);net.load_state_dict(obj['model_state'],strict=True)
    assert state_hash(net)==s['model_sha256']==obj['model_sha256']
    training=torch.load(d/'checkpoints/epoch-2000.training.pth',map_location='cpu',weights_only=True)
    assert training['epoch']==2000 and training['checkpoint']['sha256']==sha(cp)
    return dict(status=s,checkpoint=record(cp),training_state=record(d/'checkpoints/epoch-2000.training.pth'))

def gpu_check():
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    torch.set_num_threads(4);rank=int(os.environ['LOCAL_RANK']);dev=torch.device('cuda',rank)
    assert torch.cuda.device_count()==2
    torch.cuda.set_device(dev);dist.init_process_group('nccl',device_id=dev,timeout=datetime.timedelta(minutes=5))
    try:
        t=torch.tensor([rank+1.],device=dev);dist.all_reduce(t);assert t.item()==3
        net=PairNetwork('mono-ft').to(dev);initial=state_hash(net);model=DDP(net,device_ids=[rank])
        loss_fn=official_loss().to(dev);opt=torch.optim.Adam(model.parameters(),lr=2e-6);scaler=torch.amp.GradScaler()
        ds=PairedDataset('on');opt.zero_grad(set_to_none=True);losses=[]
        for step in range(2):
            for micro in range(4):
                b=torch.utils.data.default_collate([ds[rank*4+micro]])
                x,y,g=to_device(b,dev)
                with contextlib.nullcontext() if micro==3 else model.no_sync():
                    with torch.autocast('cuda'):
                        out=model(x,g);loss=loss_fn(out.flatten(0,1),y.flatten(0,1))
                    assert bool(torch.isfinite(loss))
                    scaler.scale(loss/4).backward()
                losses.append(float(loss.detach()));del b,x,y,g,out,loss
            scaler.step(opt);scaler.update();opt.zero_grad(set_to_none=True)
        assert all(bool(torch.isfinite(p).all()) for p in net.parameters())
        updates=sorted({int(s['step']) for s in opt.state.values()});assert updates and min(updates)>0
        digest=state_hash(net);assert digest!=initial
        rows=[None]*2;dist.all_gather_object(rows,dict(rank=rank,pid=os.getpid(),gpu_uuid=GPUS[rank],
            model_sha256=digest,updates=updates,losses=losses,python=sys.executable,gpu_name=torch.cuda.get_device_name(rank)))
        assert rows[0]['model_sha256']==rows[1]['model_sha256']
        if rank==0:write(HERE/'gpu-check.json',dict(complete=True,kind='mono-ft',reuse='on',compiled=False,global_pair_batch=8,rows=rows,unix=time.time()))
    finally:dist.destroy_process_group()

def main():
    lock=(ROOT/'pipeline.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    os.environ.update(CUDA_VISIBLE_DEVICES=','.join(GPUS),NUMPY_MADVISE_HUGEPAGE='0',OMP_NUM_THREADS='4',
        MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',TORCHINDUCTOR_COMPILE_THREADS='1')
    try:
        check_source(True);reserve()
        available=subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True).splitlines()
        assert all(g in available for g in GPUS),(GPUS,available)
        verified={name:completed_check(name) for name in COMPLETED}
        for name in REMAINING:assert not (ROOT/'results'/name).exists(),f'Output exists: {name}'
        write(HERE/'launch.json',dict(unix=time.time(),gpu_uuids=GPUS,python=PY,verified_completed=verified,
            remaining=REMAINING,script=record(__file__),approval=record(ROOT/'audits/approved.json'),
            original_training_sources_unchanged=True,new_runs_start_from_official_weights=True))
        write(ROOT/'queue-status.json',dict(stage='recovery-gpu-check',unix=time.time(),remaining=REMAINING))
        run('recovery-gpu-check-20260922',[PY,'-B','-u','-m','torch.distributed.run','--standalone','--nproc_per_node=2',__file__,'gpu-check'])
        assert read(HERE/'gpu-check.json')['complete']
        for name in REMAINING:
            assert not (ROOT/'results'/name).exists(),f'Output exists: {name}'
            label=f'formal-{name}-recovery-20260922'
            write(ROOT/'queue-status.json',dict(stage='formal-training',name=name,unix=time.time(),
                recovery=True,gpu_uuids=GPUS,log=str(ROOT/'logs'/(label+'.log'))))
            run(label,[PY,'-B','-u','-m','torch.distributed.run','--standalone','--nproc_per_node=2',str(ROOT/'train.py'),name])
            s=read(ROOT/'results'/name/'status.json');assert s['stage']=='complete' and s['epoch']==2000
        write(ROOT/'complete.json',dict(complete=True,unix=time.time(),results={name:read(ROOT/'results'/name/'status.json') for name in COMPLETED+REMAINING}))
        write(ROOT/'queue-status.json',dict(stage='complete',unix=time.time(),recovery=True))
    except BaseException as e:
        write(ROOT/'queue-status.json',dict(stage='failed',recovery=True,error=repr(e),traceback=traceback.format_exc(),unix=time.time()))
        raise

if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='gpu-check':gpu_check()
    else:main()
