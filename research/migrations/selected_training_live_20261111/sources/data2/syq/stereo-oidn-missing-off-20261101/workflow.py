"""H8 completion-gated serial two-GPU LocalSkip experiments; cron only dispatches."""
import os,sys,json,time,subprocess,fcntl,hashlib,traceback,shlex
from pathlib import Path
P=Path(__file__).resolve().parent
H8=Path('/data3/syq/stereo-oidn-scf-h8-20261028')
PY='/data3/syq/mono-oidn-official-20260918/env/bin/python'
GPUS=['GPU-9b007ef7-fb93-d395-3913-b87617b626b3','GPU-8042e5e1-c09e-fb70-fa5f-60b7905fb625']
SESSION='scf-missing-off-20261101'
VARIANTS=('h8','2slot')
def read(p):return json.loads(Path(p).read_text())
def write(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    q=p.with_name(p.name+f'.{os.getpid()}.tmp');q.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n');q.replace(p)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    return h.hexdigest()
def status(stage,**kw):write(P/'status.json',dict(stage=stage,unix=time.time(),pid=os.getpid(),**kw))
def paused():return (P/'PAUSE_AFTER_EPOCH').exists()
def dependency(root=Path('/data2/syq/stereo-oidn-scf-h4-localskip-off-20261030'),h1=Path('/data3/syq/stereo-oidn-scf-h1-20261027')):
    if (root/'PAUSE_AFTER_EPOCH').exists():return False,'LocalSkip paused'
    if not (root/'status.json').exists() or read(root/'status.json').get('stage')!='complete':return False,'LocalSkip not complete'
    for v in ('direct','residual'):
        t=read(root/v/f'results/scf-h4-local-{v}-off/status.json');e=read(root/v/'results-summary.json')
        assert t['stage']=='complete' and t['epoch']==2000 and e['complete'] and e['epoch']==2000
        assert sha(t['checkpoint'])==t['checkpoint_sha256']==e['checkpoint']['sha256']
    if (h1/'PAUSE_AFTER_EPOCH').exists():return False,'H1 reuse-on paused'
    if not (h1/'status.json').exists() or read(h1/'status.json').get('stage')!='complete':
        return False,'Waiting for H1 reuse-on training and final tests'
    t=read(h1/'on/results/scf-h1-on/status.json');e=read(h1/'on/results-summary.json')
    assert t['stage']=='complete' and t['epoch']==2000 and e['complete'] and e['epoch']==2000
    assert sha(t['checkpoint'])==t['checkpoint_sha256']==e['checkpoint']['sha256']
    return True,'H1 on and both LocalSkip off training/final tests verified'
def gpu_idle():
    try:
        raw=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True,stderr=subprocess.STDOUT,timeout=15)
        rows={v[0].strip():(int(v[1]),int(v[2])) for v in (s.split(',') for s in raw.splitlines())}
        return all(g in rows and rows[g][0]<1000 and rows[g][1]<=5 for g in GPUS),rows
    except Exception as e:return False,str(e)
def verify():
    f=read(P/'audits/frozen.json');assert f['complete']
    for path,h in f['files'].items():assert sha(path)==h,path
def env(out):
    e=os.environ.copy();e.update(CUDA_VISIBLE_DEVICES=','.join(GPUS),NUMPY_MADVISE_HUGEPAGE='0',PYTHONDONTWRITEBYTECODE='1',
        OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',TMPDIR=str(out/'tmp'),
        XDG_CACHE_HOME=str(out/'cache'),TORCHINDUCTOR_CACHE_DIR=str(out/'cache/inductor'))
    return e
class Deferred(Exception):pass
def run(variant,label,script,*args):
    if paused():status('paused');raise Deferred()
    idle,detail=gpu_idle()
    if not idle:status('waiting_gpu',detail=detail,variant=variant,next_stage=label);raise Deferred()
    verify();out=P/variant
    cmd=[PY,'-m','torch.distributed.run','--standalone','--nproc_per_node=2',str(out/script),*args]
    log=P/'logs'/f'{variant}-{label}-{time.time_ns()}.log'
    with log.open('a') as f:
        child=subprocess.Popen(cmd,env=env(out),stdout=f,stderr=subprocess.STDOUT)
        status(label,variant=variant,command=cmd,log=str(log),child_pid=child.pid)
        with (P/'launches.jsonl').open('a') as trace:trace.write(json.dumps(dict(unix=time.time(),variant=variant,stage=label,command=cmd,log=str(log),pid=child.pid))+'\n')
        rc=child.wait()
    if paused():status('paused',variant=variant,log=str(log));raise Deferred()
    if rc:
        tail=log.read_text(errors='replace')[-50000:]
        gpu_error=any(s in tail for s in ('No CUDA GPUs are available','CUDA-capable device','CUDA unknown error','Failed to initialize NVML','CUDA driver initialization failed','CUDA error: system not yet initialized'))
        if gpu_error:
            retryfile=P/'gpu-retries.json';retry=read(retryfile).get('count',0)+1 if retryfile.exists() else 1
            write(retryfile,dict(count=retry,log=str(log)))
            if retry<=8:status('waiting_gpu',variant=variant,log=str(log),retry=retry);raise Deferred()
        raise RuntimeError(f'{variant}/{label} exited {rc}; inspect {log}; no blind restart')
def approve(variant):
    out=P/variant;name=f'scf-{variant}-off';s=read(out/'smoke'/name/'status.json')
    assert s['stage']=='complete' and s['epoch']==3 and s['amp_skips']==0
    assert s['checkpoint_writer_rank']==0 and len(s['ranks'])==2
    assert len({r['model_sha256'] for r in s['ranks']})==1 and all(r['updates']==[3] for r in s['ranks'])
    resumes=list((out/'smoke'/name/'attempts').glob('*/resume.json'))
    assert any(read(f)['epoch']==2 and read(f)['optimizer_scheduler_scaler_exact'] and read(f)['ranks_rng_restored']==2 for f in resumes)
    init=list((out/'smoke'/name/'attempts').glob('*/initialization-rank*.json'));assert len(init)>=4
    for f in init:
        r=read(f);init=r['official'];official=init['official'] if variant=='2slot' else init
        assert official['application']['matched_tensor_count']==32 and r['all_trainable']
        if variant=='2slot':assert init['adaptation']['adapted_weight_tensors']==2
        assert r['imported_code']==str(out/'code/stereo_oidn'/f'scf_{variant}_model.py')
    e=read(out/'audits/eval-smoke-epoch3.json')
    assert e['complete'] and e['pairs']==2 and e['checkpoint']['sha256']==s['checkpoint_sha256']
    if variant=='2slot':
        assert all(r['slot_stats']['feature_mean_abs_difference']>0 for r in s['ranks'])
        subprocess.run([PY,str(out/'verify_smoke.py')],env=env(out),check=True)
    assert not (out/'results').exists()
    write(out/'audits/approved.json',dict(complete=True,files=read(P/'audits/frozen.json')['files'],
        fresh_official_formal_init=True,smoke_not_formal_initialization=True,exact_resume=True,rank0_only_checkpoint=True,unix=time.time()))
def experiment(variant):
    out=P/variant;name=f'scf-{variant}-off'
    if not (out/'audits/approved.json').exists():
        f=out/'smoke'/name/'status.json';epoch=read(f)['epoch'] if f.exists() else 0
        if epoch<2:run(variant,'ddp-smoke','train.py','--smoke','--end','2')
        if read(f)['epoch']==2:run(variant,'resume-smoke','train.py','--smoke','--end','3')
        if not (out/'audits/eval-smoke-epoch3.json').exists():run(variant,'eval-smoke','evaluate.py','--smoke','--epoch','3')
        approve(variant)
    f=out/'results'/name/'status.json'
    if not f.exists() or read(f).get('stage')!='complete':run(variant,'formal-training','train.py')
    s=read(f);assert s['stage']=='complete' and s['epoch']==2000 and sha(s['checkpoint'])==s['checkpoint_sha256']
    e=out/'results-summary.json'
    if not e.exists():run(variant,'final-testing','evaluate.py')
    test=read(e);assert test['complete'] and test['epoch']==2000 and test['checkpoint']['sha256']==s['checkpoint_sha256']
    write(P/f'{variant}-complete.json',dict(complete=True,checkpoint=s['checkpoint'],checkpoint_sha256=s['checkpoint_sha256'],report=str(out/'RESULTS.txt'),unix=time.time()))
def worker():
    with (P/'worker.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return
        try:
            if paused():status('paused');return
            if (P/'status.json').exists() and read(P/'status.json').get('stage') in ('blocked','complete'):return
            ready,why=dependency()
            if not ready:status('waiting_h8',detail=why);return
            verify()
            for variant in VARIANTS:experiment(variant)
            status('complete',reports=[str(P/v/'RESULTS.txt') for v in VARIANTS])
        except Deferred:return
        except Exception:status('blocked',error=traceback.format_exc());raise
def tick():
    with (P/'dispatch.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return
        with (P/'worker.lock').open('a') as w:
            try:fcntl.flock(w,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:return
            if paused():status('paused');return
            if (P/'status.json').exists() and read(P/'status.json').get('stage') in ('blocked','complete'):return
            ready,why=dependency()
            if not ready:status('waiting_h8',detail=why);return
            idle,detail=gpu_idle()
            if not idle:status('waiting_gpu',detail=detail);return
            if subprocess.run(['tmux','has-session','-t',SESSION],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode==0:return
            cmd=['env','PYTHONDONTWRITEBYTECODE=1','NUMPY_MADVISE_HUGEPAGE=0',PY,str(P/'workflow.py'),'worker']
            shell='exec '+shlex.join(cmd)+' >> '+shlex.quote(str(P/'logs/worker.log'))+' 2>&1'
            subprocess.run(['tmux','new-session','-d','-s',SESSION,shell],check=True)
if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='worker':worker()
    else:
        try:tick()
        except Exception:status('blocked',error=traceback.format_exc());raise
