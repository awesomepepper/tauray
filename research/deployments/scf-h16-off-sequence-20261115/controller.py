"""H16 off -> H16 LS-D off, GPU1 first; validated automatic dual continuation.

No GPU0 CUDA context is created while it is busy. NVML process lists can be
empty across PID namespaces, so memory AND utilization are mandatory checks.
"""
import datetime,fcntl,hashlib,json,os,shutil,signal,subprocess,sys,time,traceback
from pathlib import Path

ROOT=Path(__file__).resolve().parent
ACTIVE=None
CHILD=None
STOP=False


def read(p):return json.loads(Path(p).read_text())


def write(p,v):
    p=Path(p);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(v,indent=2)+'\n');t.replace(p)


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()


def status(phase,**kw):
    write(ROOT/'status.json',dict(stage=phase,pid=os.getpid(),active=str(ACTIVE) if ACTIVE else None,
          time_shanghai=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),**kw))


def snapshot():
    output=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True,timeout=15)
    cards={}
    for row in output.splitlines():
        u,i,m,v=[x.strip() for x in row.split(',')]
        cards[u]=dict(index=int(i),memory_mib=int(m),utilization=int(v),pids=[])
    processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True,timeout=15)
    for row in processes.splitlines():
        if not row.strip():continue
        u,p=[x.strip() for x in row.split(',')]
        if u in cards:cards[u]['pids'].append(int(p))
    return cards


def idle(cards,uuid):
    q=cards.get(uuid)
    return bool(q is not None and not q['pids'] and q['memory_mib']<=128 and q['utilization']<=2)


class Watch:
    def __init__(self,plan):self.plan=plan;self.since=None;self.last=-1e30;self.latest={};self.ready=False
    def poll(self,force=False):
        now=time.monotonic()
        if not force and now-self.last<self.plan['check_interval_seconds']:return self.ready
        self.last=now
        try:
            self.latest=snapshot();free=idle(self.latest,self.plan['gpu0_uuid']);error=None
        except Exception as e:self.latest={};free=False;error=str(e)
        if free:
            if self.since is None:self.since=now
        else:self.since=None
        elapsed=0 if self.since is None else now-self.since
        self.ready=free and elapsed>=self.plan['continuous_idle_seconds']
        row=dict(unix=time.time(),cards=self.latest,gpu0_idle_seconds=elapsed,dual_candidate=self.ready,error=error)
        with (ROOT/'gpu-checks.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        write(ROOT/'gpu-watch.json',row)
        return self.ready


def pause(*_):
    global STOP
    STOP=True;(ROOT/'PAUSE').touch()
    if ACTIVE is not None:(ACTIVE/'PAUSE_AFTER_EPOCH').touch()


def env_for(run,world,plan):
    env=os.environ.copy();env.update(H1_LSD_RUN=str(run),CUDA_VISIBLE_DEVICES=','.join(plan['gpu_uuid'][:world]),
        TMPDIR=plan['tmp_dirs'][run.name],XDG_CACHE_HOME=str(run/'cache'),TRITON_CACHE_DIR=str(run/'cache/triton'),
        CUDA_CACHE_PATH=str(run/'cache/cuda'),TORCHINDUCTOR_CACHE_DIR=str(run/'cache/inductor'),TORCH_EXTENSIONS_DIR=str(run/'cache/extensions'))
    assert len(env['TMPDIR'])<65 and Path(env['TMPDIR']).is_dir()
    return env


def launch(cmd,run,world,plan,watch,label,auto_switch=False):
    global CHILD
    log=run/'logs'/f'{label}.log'
    with log.open('a') as f:
        f.write('\nSTART '+datetime.datetime.now(datetime.timezone.utc).isoformat()+' '+repr(cmd)+'\n');f.flush()
        CHILD=subprocess.Popen(cmd,cwd=run,env=env_for(run,world,plan),stdout=f,stderr=subprocess.STDOUT)
        while CHILD.poll() is None:
            if (ROOT/'PAUSE').exists():pause()
            ready=watch.poll()
            if auto_switch and ready and not STOP and not (run/'PAUSE_AFTER_EPOCH').exists():
                (run/'AUTO_DUAL_AFTER_EPOCH').touch()
            status(label,world_size=world,child_pid=CHILD.pid,log=str(log),gpu0_ready=ready,
                   auto_switch_requested=(run/'AUTO_DUAL_AFTER_EPOCH').exists(),pause_requested=STOP)
            time.sleep(5)
        code=CHILD.returncode;CHILD=None
    if code:raise RuntimeError(f'{label} exited {code}; see {log}')


def training_command(world,*args):
    cmd=[sys.executable,'-u'] if world==1 else [sys.executable,'-m','torch.distributed.run','--standalone','--nproc_per_node=2']
    return cmd+['train.py','--allow-world-size-change']+list(args)


def ready_devices(world,plan,watch):
    watch.poll(force=True)
    return all(idle(watch.latest,u) for u in plan['gpu_uuid'][:world])


def wait_devices(world,plan,watch):
    while not ready_devices(world,plan,watch):
        if STOP or (ROOT/'PAUSE').exists():pause();return False
        status('waiting_for_devices',world_size=world,cards=watch.latest);time.sleep(plan['check_interval_seconds'])
    return True


def audit(run):
    gate=read(run/'audits/approved.json');assert gate['complete']
    assert sha(run/'audits/sources.json')==gate['sources']['sha256']
    for p,h in read(run/'audits/sources.json')['files'].items():assert sha(p)==h,p
    return gate


def validate_dual(run,plan,watch,actual):
    assert ready_devices(2,plan,watch),'GPU became busy before validation'
    # Fail before starting DDP if container/device visibility is incomplete.
    launch([sys.executable,'-c','import torch; assert torch.cuda.device_count()==2, torch.cuda.device_count()'],run,2,plan,watch,'dual-device-check')
    if STOP:return
    d=Path(read(run/'storage.json')['root'])/('migration-probe' if actual else 'dual-smoke')
    if d.exists():d.rename(d.with_name(d.name+'-archived-'+str(time.time_ns())))
    d.mkdir()
    source=run/('results' if actual else 'smoke')/'latest.training.pth'
    shutil.copy2(source,d/'origin.training.pth');shutil.copy2(source,d/'latest.training.pth')
    origin=read(run/('results' if actual else 'smoke')/'status.json')['epoch']
    if actual:
        launch(training_command(2,'--probe-migration','--result-dir','migration-probe','--stop-after',str(origin+1)),run,2,plan,watch,'dual-actual-probe')
    else:
        launch(training_command(2,'--smoke','--result-dir','dual-smoke','--end',str(origin+2),'--stop-after',str(origin+1)),run,2,plan,watch,'dual-smoke-first')
        if STOP:return
        launch(training_command(2,'--smoke','--result-dir','dual-smoke','--end',str(origin+2)),run,2,plan,watch,'dual-smoke-resume')
    if STOP:return
    launch([sys.executable,'validate_dual.py','--kind','actual' if actual else 'smoke'],run,1,plan,watch,'dual-validation')
    assert 2 in audit(run)['world_sizes']


def complete(run):
    p=run/'results/status.json'
    if not p.exists():return False
    s=read(p)
    if s['epoch']!=2000 or s['stage']!='complete':return False
    assert sha(s['checkpoint'])==s['checkpoint_sha256'] and s['global_pair_batch']==8
    assert len({r['model_sha256'] for r in s['ranks']})==1
    return True


def main():
    global ACTIVE
    lock=(ROOT/'controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    gpu_lock=(ROOT.parent/'scf-lsd-gpu0-gpu1.lock').open('a');fcntl.flock(gpu_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for p,h in read(ROOT/'execution-sources.json').items():assert sha(p)==h,p
    signal.signal(signal.SIGTERM,pause);signal.signal(signal.SIGINT,pause)
    plan=read(ROOT/'plan.json');watch=Watch(plan);done=[]
    world=read(ROOT/'runtime.json')['world_size'] if (ROOT/'runtime.json').exists() else 1
    for name in plan['stages']:
        ACTIVE=ROOT/name;gate=audit(ACTIVE)
        if STOP or (ROOT/'PAUSE').exists() or (ACTIVE/'PAUSE_AFTER_EPOCH').exists():status('paused',completed=done);return
        if not complete(ACTIVE):
            if not wait_devices(world,plan,watch):status('paused',completed=done);return
            launch([sys.executable,'audit_data.py'],ACTIVE,1,plan,watch,'entry-data-audit')
            if STOP:status('paused',completed=done);return
            if world==2 and 2 not in gate['world_sizes']:
                validate_dual(ACTIVE,plan,watch,actual=False)
            while not complete(ACTIVE):
                if STOP or (ACTIVE/'PAUSE_AFTER_EPOCH').exists():status('paused',completed=done);return
                assert world in audit(ACTIVE)['world_sizes']
                if not wait_devices(world,plan,watch):status('paused',completed=done);return
                # Remove only our automatic switch marker, never the user's pause marker.
                (ACTIVE/'AUTO_DUAL_AFTER_EPOCH').unlink(missing_ok=True)
                launch(training_command(world),ACTIVE,world,plan,watch,'train-single' if world==1 else 'train-dual',auto_switch=world==1)
                if STOP or (ACTIVE/'PAUSE_AFTER_EPOCH').exists():status('paused',completed=done);return
                if complete(ACTIVE):break
                if world==1 and (ACTIVE/'AUTO_DUAL_AFTER_EPOCH').exists():
                    if not ready_devices(2,plan,watch):continue
                    status('validating_world_size_migration',world_size=1)
                    validate_dual(ACTIVE,plan,watch,actual=True)
                    if STOP:status('paused',completed=done);return
                    world=2;write(ROOT/'runtime.json',dict(world_size=2,validated_run=str(ACTIVE),unix=time.time()))
                    (ACTIVE/'AUTO_DUAL_AFTER_EPOCH').unlink(missing_ok=True)
                else:status('paused',completed=done,reason='Training stopped before completion');return
        if STOP:status('paused',completed=done);return
        ev=ACTIVE/'evaluation/epoch-2000/summary.json'
        if not ev.exists():
            if not wait_devices(1,plan,watch):status('paused',completed=done);return
            launch([sys.executable,'evaluate.py'],ACTIVE,1,plan,watch,'evaluate')
        summary=read(ev);assert summary['complete'] and set(summary['results'])=={'kitchen','oldnoise','newnoise','newpose'}
        assert summary['protocol']['checkpoint']['sha256']==read(ACTIVE/'results/status.json')['checkpoint_sha256']
        done.append(name);write(ROOT/'completed.json',dict(completed=done,unix=time.time()))
        if STOP or (ROOT/'STOP_AFTER_CURRENT').exists():status('paused',completed=done);return
        # A stage may finish before the pause request; in that case validate the next
        # model from its independent single-GPU smoke, never from another model.
        if world==1 and watch.poll(force=True) and ready_devices(2,plan,watch):
            world=2;write(ROOT/'runtime.json',dict(world_size=2,dual_candidate=True,unix=time.time()))
    ACTIVE=None;status('complete',completed=done)


if __name__=='__main__':
    try:main()
    except BlockingIOError:sys.exit('Another controller holds the queue/GPU lease.')
    except Exception:
        err=traceback.format_exc();status('failed',error=err);print(err,file=sys.stderr,flush=True);raise
