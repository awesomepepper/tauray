"""Validate single-GPU adapters, then run the three remaining models concurrently."""
import sys,time,subprocess,fcntl,traceback,importlib.util
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from core import *
sys.path.insert(0,str(ROOT))
from train import check_source
P=Path(__file__).resolve().parent
JOBS={'mono-ft-on':'GPU-e2d175d1-1274-a896-ab0d-9d3323a1ade6',
      'pa-on':'GPU-7edb6ed7-7d31-fd39-bc64-ffed654d327f',
      'c-on':'GPU-17b043b5-1d91-1224-f151-ae4faeffe4fc'}

def batch_checks():
    from torch.utils.data import DistributedSampler
    torch.set_num_threads(4);ds=PairedDataset('on');seed=20260919
    for epoch in [1,10,11,1000,2000]:
        samplers=[DistributedSampler(ds,num_replicas=w,rank=r,seed=seed,shuffle=True) for w,r in [(2,0),(2,1),(1,0)]]
        for s in samplers:s.set_epoch(epoch)
        a,b,c=[list(s) for s in samplers]
        for k in range(24):assert sorted(a[k*4:k*4+4]+b[k*4:k*4+4])==sorted(c[k*8:k*8+8])
    fn=official_loss();torch.manual_seed(seed)
    x=torch.rand(16,3,192,192,requires_grad=True);y=torch.rand_like(x)
    loss=fn(x,y);ga=torch.autograd.grad(loss,x)[0]
    accum=sum(fn(x[i:i+2],y[i:i+2])/8 for i in range(0,16,2));gb=torch.autograd.grad(accum,x)[0]
    assert torch.allclose(loss,accum,atol=2e-7) and torch.allclose(ga,gb,atol=1e-8,rtol=1e-4)
    write(P/'batch-parity.json',dict(complete=True,global_batches_preserved=True,checked_epochs=[1,10,11,1000,2000],
        loss=float(loss.detach()),accumulated_loss=float(accum.detach()),gradient_max_difference=float((ga-gb).abs().max()),
        bitwise_training_trajectory_equivalence_claimed=False))

def run_group(smoke):
    processes={};handles=[];stage='parallel-smoke' if smoke else 'parallel-training'
    for name,gpu in JOBS.items():
        env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=gpu,NUMPY_MADVISE_HUGEPAGE='0',PYTHONDONTWRITEBYTECODE='1',
            OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',TORCHINDUCTOR_COMPILE_THREADS='1')
        label=('parallel-smoke-' if smoke else 'parallel-formal-')+name+'-20260922'
        log=ROOT/'logs'/(label+'.log');assert not log.exists()
        command=[PY,'-B','-u',str(P/'single_train.py'),name]+(['--smoke'] if smoke else [])
        write(ROOT/'logs'/(label+'.command.json'),dict(command=command,gpu_uuid=gpu))
        handle=log.open('w');handles.append(handle)
        proc=subprocess.Popen(command,env=env,stdout=handle,stderr=subprocess.STDOUT)
        processes[name]=dict(proc=proc,log=str(log),gpu_uuid=gpu)
    while True:
        rows={name:dict(pid=d['proc'].pid,exit_code=d['proc'].poll(),log=d['log'],gpu_uuid=d['gpu_uuid']) for name,d in processes.items()}
        write(ROOT/'queue-status.json',dict(stage=stage,unix=time.time(),jobs=rows,world_size_per_model=1,global_pair_batch=8))
        if all(d['exit_code'] is not None for d in rows.values()):break
        time.sleep(10)
    for h in handles:h.close()
    failed={name:d for name,d in rows.items() if d['exit_code']!=0}
    assert not failed,failed
    return rows

def main():
    lock=(ROOT/'pipeline.lock').open('a')
    for attempt in range(60):
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);break
        except BlockingIOError:time.sleep(1)
    else:raise RuntimeError('Previous queue still holds pipeline lock')
    try:
        stop=read(P/'stop-record.json');check_source(True);reserve()
        s=read(ROOT/'results/mono-ft-on/status.json');assert s['epoch']==stop['epoch']
        available=subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True).splitlines()
        assert len(set(JOBS.values()))==3 and all(g in available for g in JOBS.values())
        busy=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader'],text=True).splitlines()
        assert not set(busy).intersection(JOBS.values()),f'Target GPUs still occupied: {busy}'
        for name in ['pa-on','c-on']:assert not (ROOT/'results'/name).exists()
        old=ROOT/'recovery-20260922/resume_queue.py'
        spec=importlib.util.spec_from_file_location('prior_recovery',old);previous=importlib.util.module_from_spec(spec);spec.loader.exec_module(previous)
        completed={name:previous.completed_check(name) for name in ['mono-ft-off','pa-off','c-off']}
        for name in JOBS:
            cfg=read(ROOT/'config'/(name+'.json'));cfg.update(world_size=1,per_rank_pair_batch=8,micro_pair_batch=1,
                gradient_accumulation=8,execution='one GPU per model; three concurrent models',
                gpu_uuid=JOBS[name],resume_training_checkpoint=stop['training_checkpoint'] if name=='mono-ft-on' else None)
            assert not (P/'config'/(name+'.json')).exists();write(P/'config'/(name+'.json'),cfg)
        batch_checks();write(P/'launch.json',dict(unix=time.time(),mapping=JOBS,stop=stop,verified_completed=completed,
            original_approval=record(ROOT/'audits/approved.json'),controller=record(__file__)))
        smoke=run_group(True)
        for name in JOBS:
            d=P/'smoke'/name;status=read(d/'status.json');assert status['stage']=='complete'
            start=stop['epoch'] if name=='mono-ft-on' else 0
            assert status['epoch']==start+2 and status['step']==start*24+12
            for rel,h in read(d/'single-gpu-source.json').items():assert sha(ROOT/rel)==h,rel
            cp=torch.load(status['checkpoint'],map_location='cpu',weights_only=True)
            net=PairNetwork(read(P/'config'/(name+'.json'))['kind']);net.load_state_dict(cp['model_state'],strict=True)
            assert state_hash(net)==status['model_sha256']
            if name=='mono-ft-on':
                restored=read(d/'single-gpu-resume.json')
                assert all(restored[k] for k in ['optimizer_exact_restore','scheduler_exact_restore','scaler_exact_restore'])
        paths=[P/'single_train.py',Path(__file__)]+list((P/'config').glob('*.json'))
        write(P/'approved.json',dict(complete=True,unix=time.time(),smoke=smoke,
            files={str(p.relative_to(ROOT)):sha(p) for p in paths},batch_parity=record(P/'batch-parity.json')))
        run_group(False)
        names=['mono-ft-off','pa-off','c-off']+list(JOBS)
        results={name:read(ROOT/'results'/name/'status.json') for name in names}
        assert all(s['stage']=='complete' and s['epoch']==2000 for s in results.values())
        write(ROOT/'complete.json',dict(complete=True,unix=time.time(),results=results))
        write(ROOT/'queue-status.json',dict(stage='complete',unix=time.time(),execution='three single-GPU models'))
    except BaseException as e:
        write(ROOT/'queue-status.json',dict(stage='failed',execution='three single-GPU models',error=repr(e),traceback=traceback.format_exc(),unix=time.time()))
        raise

if __name__=='__main__':main()
