"""Own both GPU leases; gate a fresh formal run on authenticated full-frame smoke."""
from common import *
import fcntl,subprocess,traceback,shutil
Q=RUN.parent
H8=[Path('/ssd8/syq/scf-h8-lsd-off-20261118/PAUSE'),Path('/ssd8/syq/scf-h8-lsd-off-20261118/h8-lsd-off/PAUSE_AFTER_EPOCH')]
def status(stage,**kwargs):write(Q/'status.json',dict(stage=stage,model='H16 LS-D PT',controller_pid=os.getpid(),world_size=2,gpus=CONFIG['gpu_uuid'],results=str((RUN/'results').resolve()),h8_remains_paused=True,unix=time.time(),**kwargs))
def run(args,log):
    print('RUN',args,flush=True)
    with (RUN/'logs'/log).open('a') as out:
        process=subprocess.Popen(args,cwd=RUN,stdout=out,stderr=subprocess.STDOUT)
        write(Q/'active-process.json',dict(pid=process.pid,args=args,log=str(RUN/'logs'/log),unix=time.time()))
        code=process.wait()
    assert code==0,(args,code,str(RUN/'logs'/log))
def main():
    locks=[]
    paths=[Q/'controller.lock',ROOT/'outputs/scf-lsd-gpu0-gpu1.lock']+[Path('/ssd8/syq/gpu-training-leases')/(u+'.lock') for u in CONFIG['gpu_uuid']]
    for p in paths:
        p.parent.mkdir(parents=True,exist_ok=True);f=p.open('a');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);locks.append(f)
    source_audit();assert not (Q/'PAUSE').exists() and not (RUN/'PAUSE_AFTER_EPOCH').exists()
    pause_identity={str(p):[sha(p),p.stat().st_mtime_ns] for p in H8}
    write(RUN/'audits/h8-pause-preserved.json',pause_identity)
    assert read(Path('/ssd8/syq/vr-quality-v2-20261116/training-hold.json'))['hold']
    assert shutil.disk_usage(RUN/'results').free>20*1024**3
    current=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    for line in current.strip().splitlines():
        uuid,memory,util=[v.strip() for v in line.split(',')]
        if uuid in CONFIG['gpu_uuid']:assert int(memory)<128 and int(util)<5,line
    apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
    assert not any(u in apps for u in CONFIG['gpu_uuid']),apps
    data_audit=read(RUN/'audits/pt-data.json');assert data_audit['complete']
    for p,rec in data_audit['files'].items():
        st=Path(p).stat();assert [st.st_size,st.st_mtime_ns]==[rec['bytes'],rec['mtime_ns']],p
    py=CONFIG['python'];ddp=[py,'-m','torch.distributed.run','--standalone','--nnodes=1','--nproc-per-node=2',str(RUN/'train.py')]
    if not (RUN/'audits/approved.json').exists():
        status('dual-smoke',training_started=False)
        latest=RUN/'dual-smoke/latest.training.pth'
        if not latest.exists():run(ddp+['--smoke','--result-dir','dual-smoke','--end','4','--stop-after','1'],'smoke-first.log')
        state=torch.load(latest,map_location='cpu',weights_only=True)
        if state['epoch']<4:run(ddp+['--smoke','--result-dir','dual-smoke','--end','4'],'smoke-resume.log')
        run([py,str(RUN/'validate_smoke.py')],'validate-smoke.log')
    assert pause_identity=={str(p):[sha(p),p.stat().st_mtime_ns] for p in H8}
    assert not (Q/'PAUSE').exists() and not (RUN/'PAUSE_AFTER_EPOCH').exists()
    status('formal-training',training_started=True,epochs=400,global_pair_batch=8)
    run(ddp,'formal.log')
    final=read(RUN/'results/status.json')
    status('complete' if final['epoch']==400 else 'paused',training_started=True,epoch=final['epoch'],epochs=400,
        evaluation='Original noisy-only HDR evaluation deferred: linear PT RAW was not transferred; no cache-derived replacement metrics generated.')
if __name__=='__main__':
    try:main()
    except Exception as exc:
        status('failed',error=repr(exc));traceback.print_exc();raise
