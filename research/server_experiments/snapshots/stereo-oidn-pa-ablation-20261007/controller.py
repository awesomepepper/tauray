"""Cron-driven, idempotent two-GPU queue. Only this experiment is managed."""
import os,sys,json,time,fcntl,subprocess,traceback
from pathlib import Path
P=Path(__file__).resolve().parent
PY='/data3/syq/mono-oidn-official-20260918/env/bin/python'
TAG='pa-ablation-20261007'
def read(p):return json.loads(p.read_text())
def write(p,x):
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+f'.{os.getpid()}.tmp');tmp.write_text(json.dumps(x,indent=2)+'\n');tmp.replace(p)
def complete(task):
    if task.startswith('train:'):
        f=P/'results'/task.split(':')[1]/'status.json'
        return f.exists() and read(f).get('stage')=='complete' and read(f).get('epoch')==2000
    _,layer,mode=task.split(':');f=P/'evaluation'/layer/mode/'summary.json'
    return f.exists() and read(f).get('complete') is True
def jobfile(task):return P/'jobs'/(task.replace(':','-')+'.json')
def alive(state):
    try:
        raw=Path(f"/proc/{state['pid']}/cmdline").read_bytes()
        stat=Path(f"/proc/{state['pid']}/stat").read_text().split()
        return stat[2]!='Z' and str(P/'controller.py').encode() in raw and b'worker' in raw and state['task'].encode() in raw
    except (OSError,KeyError):return False
def env(uuid):
    e=os.environ.copy();e.update(CUDA_VISIBLE_DEVICES=uuid,PYTHONDONTWRITEBYTECODE='1',NUMPY_MADVISE_HUGEPAGE='0',
        OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',TORCHINDUCTOR_COMPILE_THREADS='1',
        TMPDIR=str(P/'tmp'),XDG_CACHE_HOME=str(P/'cache'),TORCHINDUCTOR_CACHE_DIR=str(P/'cache/inductor'))
    return e
def worker(task,uuid,attempt):
    f=jobfile(task);attempt=int(attempt);log=P/'logs'/f'{task.replace(":","-")}-attempt{attempt}.log'
    state=dict(task=task,gpu=uuid,attempt=attempt,pid=os.getpid(),stage='running',started=time.time(),log=str(log));write(f,state)
    parts=task.split(':')
    cmd=[PY,str(P/('train_variant.py' if parts[0]=='train' else 'evaluate_variant.py'))]+parts[1:]
    state['command']=cmd;write(f,state)
    with log.open('a') as output:rc=subprocess.call(cmd,env=env(uuid),stdout=output,stderr=subprocess.STDOUT)
    state.update(returncode=rc,finished=time.time())
    if rc==0 and complete(task):state['stage']='complete'
    else:
        tail=log.read_text(errors='replace')[-6000:]
        retryable=rc in (-9,-15) or any(s in tail for s in ('No CUDA GPUs','CUDA driver','device is busy','CUDA-capable device','CUDA error: unknown error','CUDA error: device'))
        state.update(stage='retryable' if retryable and attempt<4 else 'blocked',error_tail=tail)
    write(f,state)
def tick():
    lock=(P/'controller.lock').open('a');
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:return
    status=P/'queue-status.json'
    if status.exists() and read(status).get('stage')=='complete' and (P/'results-summary.json').exists():return
    approved=P/'audits/approved.json'
    if not approved.exists() or not read(approved).get('complete'):
        write(P/'queue-status.json',dict(stage='awaiting_preflight',unix=time.time()));return
    # Verify launcher/config/code hashes without importing torch in cron.
    import hashlib
    for f,digest in read(approved)['files'].items():
        if hashlib.sha256(Path(f).read_bytes()).hexdigest()!=digest:
            write(P/'queue-status.json',dict(stage='blocked',reason='approved source changed',file=f,unix=time.time()));return
    plan=read(P/'plan.json');train_tasks=['train:'+n for n in plan['jobs']]
    all_trained=all(complete(t) for t in train_tasks)
    tasks=['eval:'+l+':'+m for l in ('kitchen','oldnoise','newnoise','newpose') for m in ('off','on')] if all_trained else train_tasks
    if all(complete(t) for t in tasks):
        rc=subprocess.call([PY,str(P/'make_report.py')],stdout=subprocess.DEVNULL,stderr=subprocess.STDOUT)
        write(P/'queue-status.json',dict(stage='complete' if rc==0 else 'report_failed',unix=time.time(),report=str(P/'RESULTS.txt')));return
    states={t:read(jobfile(t)) for t in tasks if jobfile(t).exists()}
    occupied={s['gpu'] for s in states.values() if alive(s)}
    try:
        raw=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True,timeout=20)
        devices={a[0].strip():(int(a[1]),int(a[2])) for a in (line.split(',') for line in raw.strip().splitlines())}
    except Exception:
        write(P/'queue-status.json',dict(stage='waiting_gpu_access',unix=time.time()));return
    pending=[];blocked=[]
    for task in tasks:
        if complete(task):continue
        s=states.get(task)
        if s and alive(s):continue
        if s and (s['stage']=='blocked' or s['attempt']>=4):blocked.append(task);continue
        pending.append(task)
    launched=[]
    for uuid in plan['gpu_uuids']:
        if not pending:break
        if uuid in occupied or uuid not in devices:continue
        memory,util=devices[uuid]
        if memory>1000 or util>5:continue
        task=pending.pop(0);attempt=states.get(task,{}).get('attempt',0)+1
        with (P/'logs/controller-workers.log').open('a') as log:
            proc=subprocess.Popen([PY,str(P/'controller.py'),'worker',task,uuid,str(attempt)],stdout=log,stderr=log,start_new_session=True,env=env(uuid))
        write(jobfile(task),dict(task=task,gpu=uuid,attempt=attempt,pid=proc.pid,stage='starting',started=time.time()))
        launched.append(task);occupied.add(uuid)
    write(P/'queue-status.json',dict(stage='evaluation' if all_trained else 'training',completed=sum(complete(t) for t in tasks),
        total=len(tasks),occupied_gpus=sorted(occupied),launched=launched,blocked=blocked,pending=pending,unix=time.time()))
def install():
    current=subprocess.run(['crontab','-l'],capture_output=True,text=True)
    if current.returncode not in (0,1):raise RuntimeError(current.stderr)
    old=current.stdout
    if TAG in old:raise RuntimeError('Our cron entry already exists; inspect instead of duplicate')
    (P/'audits/crontab-before.txt').write_text(old)
    line=f'*/10 * * * * PYTHONDONTWRITEBYTECODE=1 {PY} {P}/controller.py tick >> {P}/logs/cron.log 2>&1 # {TAG}'
    subprocess.run(['crontab','-'],input=old.rstrip()+'\n'+line+'\n',text=True,check=True)
    write(P/'audits/schedule.json',dict(mechanism='user crontab',interval_minutes=10,line=line,installed=time.time(),
        scope='six new training jobs and eight evaluation groups only; unrelated tasks are never stopped'))
    print(line)
if __name__=='__main__':
    if sys.argv[1]=='worker':worker(*sys.argv[2:])
    elif sys.argv[1]=='install':install()
    else:tick()
