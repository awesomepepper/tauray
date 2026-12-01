"""PA completion gated SCF-H2 dual-GPU smoke, fresh training, and automatic tests."""
import fcntl,hashlib,json,os,subprocess,sys,time,traceback
from pathlib import Path
P=Path(__file__).resolve().parent
PA=Path('/data3/syq/stereo-oidn-pa-ablation-20261007')
PY='/data3/syq/mono-oidn-official-20260918/env/bin/python'
GPUS=['GPU-9b007ef7-fb93-d395-3913-b87617b626b3','GPU-8042e5e1-c09e-fb70-fa5f-60b7905fb625']
def read(p):return json.loads(p.read_text())
def write(p,d):
    q=p.with_name(p.name+f'.{os.getpid()}.tmp');q.write_text(json.dumps(d,indent=2)+'\n');q.replace(p)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def status(stage,**kw):write(P/'status.json',dict(stage=stage,pid=os.getpid(),unix=time.time(),**kw))
def paused():return any((P/n).exists() for n in ('PAUSED','PAUSE_AFTER_EPOCH'))
def pa_complete():
    if read(PA/'queue-status.json').get('stage')!='complete':return False
    assert read(PA/'results-summary.json')['complete']
    for name in ('pa-vw-on','pa-vw-off'):
        s=read(PA/'results'/name/'status.json')
        assert s['stage']=='complete' and s['epoch']==2000 and sha(s['checkpoint'])==s['checkpoint_sha256']
    for mode in ('on','off'):
        for layer in ('kitchen','oldnoise','newnoise','newpose'):
            assert read(PA/'evaluation'/layer/mode/'summary.json')['complete']
    return True
def audit():
    a=read(P/'audits/frozen.json');assert a['complete']
    for path,h in a['files'].items():assert sha(path)==h,('frozen file changed',path)
def env(out):
    e=os.environ.copy();e.update(CUDA_VISIBLE_DEVICES=','.join(GPUS),NUMPY_MADVISE_HUGEPAGE='0',
        PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',
        TORCHINDUCTOR_COMPILE_THREADS='1',TMPDIR=str(out/'tmp'),XDG_CACHE_HOME=str(out/'cache'),TORCHINDUCTOR_CACHE_DIR=str(out/'cache/inductor'))
    return e
def idle(out):
    while True:
        if paused():status('paused');raise SystemExit(0)
        try:
            raw=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True,timeout=20)
            rows={a[0].strip():(int(a[1]),int(a[2])) for a in (l.split(',') for l in raw.splitlines())}
            if all(g in rows and rows[g][0]<1000 and rows[g][1]<=5 for g in GPUS):
                probe=subprocess.run([PY,'-c','import torch;assert torch.cuda.device_count()==2;[torch.ones(1,device=f"cuda:{i}").item() for i in range(2)]'],env=env(out),capture_output=True,timeout=45)
                if probe.returncode==0:return
        except (OSError,subprocess.SubprocessError):pass
        status('waiting_for_gpus');time.sleep(30)
def run(label,out,cmd):
    for attempt in range(8):
        idle(out);audit();log=P/'logs'/f'{label}-{time.time_ns()}.log'
        with log.open('a') as f:
            q=subprocess.Popen(cmd,env=env(out),stdout=f,stderr=subprocess.STDOUT)
            status(label,command=cmd,log=str(log),child_pid=q.pid);rc=q.wait()
        if paused():status('paused',log=str(log));raise SystemExit(0)
        if rc==0:return
        tail=log.read_text(errors='replace')[-12000:]
        if not any(s in tail for s in ('No CUDA GPUs','CUDA driver','CUDA error: unknown error','CUDA error: device','CUDA-capable device')):
            raise RuntimeError(f'{label} failed: {log}\n{tail}')
        status('gpu_access_interrupted',log=str(log));time.sleep(30)
    raise RuntimeError('Repeated GPU failures; inspect before restart')
def cmd(out,script,*args):return [PY,'-m','torch.distributed.run','--standalone','--nproc_per_node=2',str(out/script),*args]
def done(out,stage):
    name='scf-h2-'+out.name
    f=out/(f'results/{name}/status.json' if stage=='train' else 'evaluation/epoch-2000/results-summary.json')
    if not f.exists():return False
    s=read(f)
    if stage=='train':
        if s.get('stage')!='complete' or s['epoch']!=2000:return False
        assert sha(s['checkpoint'])==s['checkpoint_sha256']
    else:
        assert s['complete'] and s['epoch']==2000
        assert s['checkpoint']['sha256']==read(out/f'results/{name}/status.json')['checkpoint_sha256']
    return True
def worker():
    with (P/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert pa_complete();audit()
        for mode in ('on','off'):
            out=P/mode;name=f'scf-h2-{mode}'
            if not (out/'audits/approved.json').exists():
                f=out/f'smoke/{name}/status.json';epoch=read(f)['epoch'] if f.exists() else 0
                assert epoch in (0,1,2,3)
                if epoch<2:run(name+'-smoke',out,cmd(out,'train.py','--smoke','--end','2'))
                if read(f)['epoch']==2:run(name+'-resume-smoke',out,cmd(out,'train.py','--smoke','--end','3'))
                if not (out/'audits/eval-smoke-epoch3.json').exists():run(name+'-eval-smoke',out,cmd(out,'evaluate.py','--smoke','--epoch','3'))
                run(name+'-approve',out,[PY,str(P/'approve.py'),mode])
            if not done(out,'train'):run(name+'-train',out,cmd(out,'train.py'))
            assert done(out,'train')
            if not done(out,'test'):run(name+'-evaluate',out,cmd(out,'evaluate.py'))
            assert done(out,'test')
        status('complete',reports=[str(P/m/'RESULTS.txt') for m in ('on','off')])
def tick():
    if paused():status('paused');return
    s=read(P/'status.json') if (P/'status.json').exists() else {}
    if s.get('stage') in ('complete','blocked'):return
    job=P/'worker.json'
    if job.exists():
        j=read(job)
        try:
            raw=Path(f"/proc/{j['pid']}/cmdline").read_bytes()
            if str(P/'workflow.py').encode() in raw and b'worker' in raw:return
        except OSError:pass
        status('blocked',reason='Worker disappeared; inspect logs and full checkpoints before restarting');return
    if not (P/'audits/frozen.json').exists():status('awaiting_cpu_checks');return
    if not pa_complete():status('waiting_for_pa_vw_train_and_tests');return
    audit()
    with (P/'logs/worker.log').open('a') as f:
        q=subprocess.Popen([PY,str(P/'workflow.py'),'worker'],env=env(P/'on'),stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
    write(job,dict(pid=q.pid,unix=time.time()))
def main():
    (P/'logs').mkdir(exist_ok=True)
    if len(sys.argv)>1 and sys.argv[1]=='worker':worker();return
    with (P/'dispatch.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return
        tick()
if __name__=='__main__':
    try:main()
    except Exception:
        status('blocked',error=traceback.format_exc());raise
