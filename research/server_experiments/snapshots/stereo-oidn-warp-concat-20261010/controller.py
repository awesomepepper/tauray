"""Scoped, persistent one-model-per-GPU queue with an explicit pause guard."""
import os,sys,json,time,fcntl,subprocess,hashlib
from pathlib import Path
P=Path(__file__).resolve().parent
PY='/data3/syq/mono-oidn-official-20260918/env/bin/python'
TAG='wc-oidn-20261010'
GPUS=['GPU-9b007ef7-fb93-d395-3913-b87617b626b3','GPU-8042e5e1-c09e-fb70-fa5f-60b7905fb625']
def read(p):return json.loads(p.read_text())
def write(p,x):
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+f'.{os.getpid()}.tmp');tmp.write_text(json.dumps(x,indent=2)+'\n');tmp.replace(p)
def jf(task):return P/'jobs'/(task.replace(':','-')+'.json')
def complete(task):
    parts=task.split(':')
    p=P/'results'/parts[1]/'status.json' if parts[0]=='train' else P/'evaluation'/parts[1]/parts[2]/'summary.json'
    if not p.exists():return False
    s=read(p)
    return s.get('stage')=='complete' and s.get('epoch')==2000 if parts[0]=='train' else s.get('complete') is True
def alive(state):
    try:
        raw=Path(f"/proc/{state['pid']}/cmdline").read_bytes()
        stat=Path(f"/proc/{state['pid']}/stat").read_text().rsplit(')',1)[1].split()[0]
        return stat!='Z' and str(P/'controller.py').encode() in raw and b'worker' in raw and state['task'].encode() in raw
    except (OSError,KeyError):return False
def env(uuid):
    e=os.environ.copy();e.update(CUDA_VISIBLE_DEVICES=uuid,PYTHONDONTWRITEBYTECODE='1',NUMPY_MADVISE_HUGEPAGE='0',OMP_NUM_THREADS='4',
        MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',TORCHINDUCTOR_COMPILE_THREADS='1',TMPDIR=str(P/'tmp'),
        XDG_CACHE_HOME=str(P/'cache'),TORCHINDUCTOR_CACHE_DIR=str(P/'cache/inductor'))
    return e
def worker(task,uuid,attempt):
    attempt=int(attempt);log=P/'logs'/f'{task.replace(":","-")}-attempt{attempt}.log'
    parts=task.split(':');cmd=[PY,str(P/('train_wc.py' if parts[0]=='train' else 'evaluate_wc.py'))]+parts[1:]
    state=dict(task=task,gpu=uuid,attempt=attempt,pid=os.getpid(),stage='running',started=time.time(),log=str(log),command=cmd);write(jf(task),state)
    with log.open('a') as f:rc=subprocess.call(cmd,env=env(uuid),stdout=f,stderr=subprocess.STDOUT)
    state.update(returncode=rc,finished=time.time())
    if rc==0 and complete(task):state['stage']='complete'
    else:
        tail=log.read_text(errors='replace')[-6000:]
        retry=rc in (-9,-15) or any(t in tail for t in ('No CUDA GPUs','CUDA driver','device is busy','CUDA-capable device','CUDA error: unknown error','CUDA error: device'))
        state.update(stage='retryable' if retry and attempt<8 else 'blocked',error_tail=tail)
    write(jf(task),state)
def tick():
    lock=(P/'controller.lock').open('a')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:return
    if (P/'PAUSED').exists():return
    if (P/'results-summary.json').exists() and read(P/'results-summary.json').get('complete'):return
    approved=P/'audits/approved.json'
    if not approved.exists() or not read(approved).get('complete'):return
    for f,h in read(approved)['files'].items():
        if hashlib.sha256(Path(f).read_bytes()).hexdigest()!=h:
            write(P/'queue-status.json',dict(stage='blocked',reason='approved source changed',file=f));return
    trains=['train:wc-on','train:wc-off'];trained=all(complete(t) for t in trains)
    tasks=['eval:'+l+':'+m for l in ('kitchen','oldnoise','newnoise','newpose') for m in ('on','off')] if trained else trains
    if all(complete(t) for t in tasks):
        with (P/'logs/report.log').open('a') as f:rc=subprocess.call([PY,str(P/'make_report.py')],env=env(GPUS[0]),stdout=f,stderr=subprocess.STDOUT)
        write(P/'queue-status.json',dict(stage='complete' if rc==0 else 'report_failed',unix=time.time()));return
    states={t:read(jf(t)) for t in tasks if jf(t).exists()};occupied={s['gpu'] for s in states.values() if alive(s)}
    try:
        raw=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True,timeout=20)
        devices={a[0].strip():(int(a[1]),int(a[2])) for a in (line.split(',') for line in raw.strip().splitlines())}
    except Exception:write(P/'queue-status.json',dict(stage='waiting_gpu_access',unix=time.time()));return
    pending=[];blocked=[]
    for t in tasks:
        if complete(t) or (t in states and alive(states[t])):continue
        if t in states and (states[t]['stage']=='blocked' or states[t]['attempt']>=8):blocked.append(t);continue
        pending.append(t)
    launched=[];unavailable=[]
    for gpu in GPUS:
        if not pending:break
        if gpu in occupied or gpu not in devices:continue
        memory,util=devices[gpu]
        if memory>1000 or util>5:continue
        # nvidia-smi access alone does not imply container CUDA compute permission.
        try:
            probe=subprocess.run([PY,'-c','import torch; x=torch.ones(1,device="cuda"); x.add_(1); torch.cuda.synchronize(); assert x.item()==2'],
                                 env=env(gpu),capture_output=True,text=True,timeout=45)
            if probe.returncode:
                unavailable.append(dict(gpu=gpu,error=probe.stderr[-2000:]));continue
        except subprocess.TimeoutExpired:
            unavailable.append(dict(gpu=gpu,error='CUDA probe timeout'));continue
        task=pending.pop(0);attempt=states.get(task,{}).get('attempt',0)+1
        with (P/'logs/controller-workers.log').open('a') as log:
            q=subprocess.Popen([PY,str(P/'controller.py'),'worker',task,gpu,str(attempt)],env=env(gpu),stdout=log,stderr=log,start_new_session=True)
        write(jf(task),dict(task=task,gpu=gpu,attempt=attempt,pid=q.pid,stage='starting',started=time.time()))
        launched.append(task);occupied.add(gpu)
    write(P/'queue-status.json',dict(stage='evaluation' if trained else 'training',completed=sum(complete(t) for t in tasks),
        total=len(tasks),pending=pending,blocked=blocked,launched=launched,unavailable=unavailable,occupied_gpus=sorted(occupied),unix=time.time()))
def install():
    old=subprocess.check_output(['crontab','-l'],text=True);assert TAG not in old
    (P/'audits/crontab-before.txt').write_text(old)
    line=f'*/5 * * * * PYTHONDONTWRITEBYTECODE=1 {PY} {P}/controller.py tick >> {P}/logs/cron.log 2>&1 # {TAG}'
    subprocess.run(['crontab','-'],input=old.rstrip()+'\n'+line+'\n',text=True,check=True)
    write(P/'audits/schedule.json',dict(line=line,interval_minutes=5,scope='WC only; tests after both epoch2000',unix=time.time()))
    print(line)
if __name__=='__main__':
    if sys.argv[1]=='worker':worker(*sys.argv[2:])
    elif sys.argv[1]=='install':install()
    else:tick()
