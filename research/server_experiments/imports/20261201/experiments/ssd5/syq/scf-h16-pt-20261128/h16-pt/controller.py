"""Single authorized GPU: real-data gates, then fresh H16 PT formal training."""
from common import *
import fcntl,subprocess,traceback,shutil,signal
Q=RUN.parent
STOP=False
class Paused(Exception):pass
def status(stage,**kwargs):write(Q/'status.json',dict(stage=stage,model='H16 PT (no LS-D)',controller_pid=os.getpid(),world_size=1,gpus=CONFIG['gpu_uuid'],results=str(RUN/'results'),unix=time.time(),**kwargs))
def stop(*_):
    global STOP
    STOP=True
def paused():return STOP or (Q/'PAUSE').exists() or (RUN/'PAUSE_AFTER_EPOCH').exists()
def run(args,log,training=False):
    if paused():raise Paused('User pause requested')
    print('RUN',args,flush=True)
    with (RUN/'logs'/log).open('a') as out:
        process=subprocess.Popen(args,cwd=RUN,stdout=out,stderr=subprocess.STDOUT)
        write(Q/'active-process.json',dict(pid=process.pid,args=args,log=str(RUN/'logs'/log),unix=time.time()))
        interrupted=False
        while process.poll() is None:
            if paused() and not interrupted:
                interrupted=True
                if training:(RUN/'PAUSE_AFTER_EPOCH').touch(exist_ok=True)
                else:process.terminate()
            time.sleep(2)
    if interrupted:raise Paused('Child paused; epoch-boundary training state retained')
    assert process.returncode==0,(args,process.returncode,str(RUN/'logs'/log))
def main():
    locks=[]
    paths=[Q/'controller.lock',ROOT/'outputs/scf-lsd-gpu0-gpu1.lock']+[Path('/ssd8/syq/gpu-training-leases')/(u+'.lock') for u in CONFIG['gpu_uuid']]
    for p in paths:
        p.parent.mkdir(parents=True,exist_ok=True);f=p.open('a');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);locks.append(f)
    for sig in (signal.SIGTERM,signal.SIGINT):signal.signal(sig,stop)
    source_audit();assert not paused()
    assert shutil.disk_usage(RUN/'results').free>10*1024**3
    assert read(Path('/ssd8/syq/vr-quality-v2-20261116/training-hold.json'))['hold']
    gpu=CONFIG['gpu_uuid'][0]
    rows=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    cards={}
    for line in rows.strip().splitlines():
        uuid,memory,util=[v.strip() for v in line.split(',')];cards[uuid]=(int(memory),int(util))
    assert gpu in cards and cards[gpu][0]<128 and cards[gpu][1]<5,cards
    apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
    assert gpu not in apps,apps
    assert os.environ['CUDA_VISIBLE_DEVICES']==gpu and torch.cuda.device_count()==1
    data=read(RUN/'audits/pt-data.json');assert data['complete']
    for p,rec in data['files'].items():
        st=Path(p).stat();assert [st.st_size,st.st_mtime_ns]==[rec['bytes'],rec['mtime_ns']],p
    protected=read(RUN/'audits/protected-before.json');assert all(sha(p)==h for p,h in protected.items())
    py=CONFIG['python'];train=[py,str(RUN/'train.py')]
    if not (RUN/'audits/approved.json').exists():
        status('single-gpu-smoke',training_started=False)
        latest=RUN/'smoke/latest.training.pth'
        if not latest.exists():run(train+['--smoke','--end','4','--stop-after','1'],'smoke-first.log',training=True)
        state=torch.load(latest,map_location='cpu',weights_only=True)
        if state['epoch']<4:run(train+['--smoke','--end','4'],'smoke-resume.log',training=True)
        run([py,str(RUN/'validate_smoke.py')],'validate-smoke.log')
    assert all(sha(p)==h for p,h in protected.items())
    if paused():raise Paused('Pause requested before formal training')
    latest=RUN/'results/status.json'
    if not latest.exists() or read(latest)['epoch']<400:
        status('formal-training',training_started=True,epochs=400,global_pair_batch=8,gradient_accumulation=8)
        run(train,'formal.log',training=True)
    final=read(latest)
    status('complete' if final['epoch']==400 else 'paused',training_started=True,epoch=final['epoch'],epochs=400,
        evaluation='Original noisy-only HDR evaluation requires PT RAW; no training-cache substitute used.')
if __name__=='__main__':
    try:main()
    except Paused as exc:status('paused',reason=str(exc))
    except Exception as exc:
        status('failed',error=repr(exc));traceback.print_exc();raise
