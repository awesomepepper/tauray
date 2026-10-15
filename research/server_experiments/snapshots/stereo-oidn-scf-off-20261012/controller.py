"""User cron: fresh reuse-off train2000 -> test2000, all on two GPUs.

Never resumes the paused PA queue. Unknown failures block for inspection.
GPU-access failures resume this SCF run's last full-state checkpoint only.
"""
import os,sys,json,time,fcntl,subprocess,hashlib,re
from pathlib import Path
P=Path(__file__).resolve().parent
PY='/data3/syq/mono-oidn-official-20260918/env/bin/python'
GPUS=['GPU-9b007ef7-fb93-d395-3913-b87617b626b3','GPU-8042e5e1-c09e-fb70-fa5f-60b7905fb625']
TAG='scf-off-ddp-20261012'
PHASES=('train-2000','evaluate-2000')
def read(p):return json.loads(p.read_text())
def write(p,x):
    p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+f'.{os.getpid()}.tmp');q.write_text(json.dumps(x,indent=2)+'\n');q.replace(p)
def env():
    e=os.environ.copy();e.update(CUDA_VISIBLE_DEVICES=','.join(GPUS),PYTHONDONTWRITEBYTECODE='1',NUMPY_MADVISE_HUGEPAGE='0',
        OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',TORCHINDUCTOR_COMPILE_THREADS='1',
        TMPDIR=str(P/'tmp'),XDG_CACHE_HOME=str(P/'cache'),TORCHINDUCTOR_CACHE_DIR=str(P/'cache/inductor'))
    return e
def complete(phase):
    kind,epoch=phase.rsplit('-',1);epoch=int(epoch)
    marker=P/'results/scf-off/milestones'/f'epoch-{epoch:04d}.json'
    if not marker.exists():return False
    m=read(marker)
    if m.get('epoch')!=epoch or m.get('stage')!=('complete' if epoch==2000 else 'paused_for_evaluation'):return False
    cp=Path(m['checkpoint']);full=m['training_checkpoint']
    if not cp.exists() or hashlib.sha256(cp.read_bytes()).hexdigest()!=m['checkpoint_sha256']:return False
    if not Path(full['path']).exists() or hashlib.sha256(Path(full['path']).read_bytes()).hexdigest()!=full['sha256']:return False
    if kind=='train':return True
    f=P/'evaluation'/f'epoch-{epoch:04d}'/'results-summary.json'
    return f.exists() and read(f).get('complete') is True and read(f).get('epoch')==epoch and read(f).get('checkpoint',{}).get('sha256')==m['checkpoint_sha256']
def alive(s):
    try:
        cmd=Path(f"/proc/{s['pid']}/cmdline").read_bytes();stat=Path(f"/proc/{s['pid']}/stat").read_text().split()
        return stat[2]!='Z' and str(P/'controller.py').encode() in cmd and b'worker' in cmd and s.get('phase','').encode() in cmd
    except (OSError,KeyError):return False
def available():
    raw=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True,timeout=20)
    devices={a[0].strip():(int(a[1]),int(a[2])) for a in (l.split(',') for l in raw.strip().splitlines())}
    if not all(g in devices and devices[g][0]<1000 and devices[g][1]<=5 for g in GPUS):return False
    # Driver visibility is not proof that container CUDA permissions are usable.
    probe=subprocess.run([PY,'-c','import torch; assert torch.cuda.device_count()==2; [(torch.ones(1,device=f"cuda:{i}").add_(1),torch.cuda.synchronize(i)) for i in range(2)]'],
                         env=env(),capture_output=True,text=True,timeout=45)
    return probe.returncode==0
def launch(phase,attempt=1):
    with (P/'logs/controller.log').open('a') as log:
        proc=subprocess.Popen([PY,str(P/'controller.py'),'worker',phase,str(attempt)],start_new_session=True,env=env(),stdout=log,stderr=log)
    write(P/'jobs'/f'{phase}.json',dict(phase=phase,attempt=attempt,pid=proc.pid,stage='starting',unix=time.time()))
    return proc.pid
def worker(phase,attempt):
    attempt=int(attempt);jf=P/'jobs'/f'{phase}.json';log=P/'logs'/f'{phase}-attempt{attempt}.log'
    args={'smoke-initial':['train.py','--smoke','--end','2'],
          'smoke-resume':['train.py','--smoke','--end','3'],
          'eval-smoke':['evaluate.py','--smoke','--epoch','3'],
          'train-2000':['train.py'],
          'evaluate-2000':['evaluate.py','--epoch','2000']}[phase]
    cmd=[PY,'-m','torch.distributed.run','--standalone','--nnodes=1','--nproc-per-node=2',str(P/args[0]),*args[1:]]
    s=dict(phase=phase,pid=os.getpid(),attempt=attempt,stage='running',started=time.time(),log=str(log),command=cmd,gpus=GPUS)
    write(jf,s)
    with log.open('a') as output:rc=subprocess.call(cmd,env=env(),stdout=output,stderr=subprocess.STDOUT)
    s.update(returncode=rc,finished=time.time())
    if rc==0 and (phase not in PHASES or complete(phase)):s['stage']='complete'
    else:
        tail=log.read_text(errors='replace')[-10000:]
        retry=bool(re.search(r'exitcode\s*:\s*-(9|15)',tail)) or any(x in tail for x in ('No CUDA GPUs','CUDA driver','CUDA error: unknown error','CUDA-capable device','CUDA error: device'))
        s.update(stage='retryable' if retry and attempt<12 else 'blocked',error_tail=tail)
    write(jf,s)
def tick():
    lock=(P/'controller.lock').open('a')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:return
    if (P/'PAUSED').exists():return
    approval=P/'audits/approved.json'
    if not approval.exists() or not read(approval).get('complete'):
        write(P/'queue-status.json',dict(stage='awaiting_preflight',unix=time.time()));return
    for f,h in read(approval)['files'].items():
        if hashlib.sha256(Path(f).read_bytes()).hexdigest()!=h:
            write(P/'queue-status.json',dict(stage='blocked',reason='approved source changed',file=f,unix=time.time()));return
    # Wait for the whole previous process tree to exit, even if its completion marker is already saved.
    for active_phase in ('train',*PHASES):
        active_file=P/'jobs'/f'{active_phase}.json'
        active=read(active_file) if active_file.exists() else None
        if active and alive(active):
            write(P/'queue-status.json',dict(stage=active_phase,pid=active['pid'],log=active.get('log'),unix=time.time()));return
    phase=next((p for p in PHASES if not complete(p)),None)
    if phase is None:
        write(P/'queue-status.json',dict(stage='complete',report=str(P/'RESULTS.txt'),unix=time.time()));return
    jf=P/'jobs'/f'{phase}.json';s=read(jf) if jf.exists() else None
    if s and alive(s):
        write(P/'queue-status.json',dict(stage=phase,pid=s['pid'],log=s.get('log'),unix=time.time()));return
    if s and (s['stage']=='blocked' or s['attempt']>=12):
        write(P/'queue-status.json',dict(stage='blocked',phase=phase,job=str(jf),unix=time.time()));return
    try:free=available()
    except Exception:free=False
    if not free:
        write(P/'queue-status.json',dict(stage='waiting_for_both_gpus',next_phase=phase,unix=time.time()));return
    pid=launch(phase,1 if s is None else s['attempt']+1)
    write(P/'queue-status.json',dict(stage=phase,pid=pid,unix=time.time()))
def install():
    old=subprocess.run(['crontab','-l'],capture_output=True,text=True)
    assert old.returncode in (0,1)
    if any(l.rstrip().endswith('# '+TAG) for l in old.stdout.splitlines()):raise RuntimeError('already installed')
    (P/'audits/crontab-before-scf.txt').write_text(old.stdout)
    line=f'*/5 * * * * PYTHONDONTWRITEBYTECODE=1 {PY} {P}/controller.py tick >> {P}/logs/cron.log 2>&1 # {TAG}'
    subprocess.run(['crontab','-'],input=old.stdout.rstrip()+'\n'+line+'\n',text=True,check=True)
    write(P/'audits/schedule.json',dict(mechanism='user crontab',interval_minutes=5,line=line,gpus=GPUS,
        after_train='four small reuse-off cohorts split between two GPU ranks',auto_resume_pa=False,unix=time.time()))
if __name__=='__main__':
    if sys.argv[1]=='worker':worker(*sys.argv[2:])
    elif sys.argv[1]=='launch':print(launch(sys.argv[2]))
    elif sys.argv[1]=='install':install()
    else:tick()
