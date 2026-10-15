"""Scoped, persistent one-model-per-GPU queue with an explicit pause guard."""
import os,sys,json,time,fcntl,subprocess,hashlib
from pathlib import Path
P=Path(__file__).resolve().parent
PY='/data3/syq/mono-oidn-official-20260918/env/bin/python'
TAG='dc6-oidn-20261012'
GPUS=['GPU-9b007ef7-fb93-d395-3913-b87617b626b3','GPU-8042e5e1-c09e-fb70-fa5f-60b7905fb625']
def read(p):return json.loads(p.read_text())
def write(p,x):
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+f'.{os.getpid()}.tmp');tmp.write_text(json.dumps(x,indent=2)+'\n');tmp.replace(p)
def jf(task):return P/'jobs'/(task.replace(':','-')+'.json')
def complete(task):
    parts=task.split(':')
    if parts[0]=='bench':
        p=P/'performance'/parts[1]/'summary.json'
        return p.exists() and read(p).get('complete') is True
    p=P/'results'/parts[1]/'status.json' if parts[0]=='train' else P/'evaluation'/parts[1]/parts[2]/'summary.json'
    if not p.exists():return False
    s=read(p)
    if parts[0]=='train':
        cp=Path(s.get('checkpoint','/nonexistent'))
        return s.get('stage')=='complete' and s.get('epoch')==2000 and cp.is_file() and hashlib.sha256(cp.read_bytes()).hexdigest()==s.get('checkpoint_sha256')
    st=P/'results'/('dc6-'+parts[2])/'status.json'
    return s.get('complete') is True and st.exists() and s.get('checkpoint',{}).get('sha256')==read(st).get('checkpoint_sha256')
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
    parts=task.split(':');script={'train':'train_dc6.py','eval':'evaluate_dc6.py','bench':'benchmark_dc6.py'}[parts[0]]
    cmd=[PY,str(P/script)]+parts[1:]
    state=dict(task=task,gpu=uuid,attempt=attempt,pid=os.getpid(),stage='running',started=time.time(),log=str(log),command=cmd);write(jf(task),state)
    with log.open('a') as f:rc=subprocess.call(cmd,env=env(uuid),stdout=f,stderr=subprocess.STDOUT)
    state.update(returncode=rc,finished=time.time())
    if rc==0 and complete(task):state['stage']='complete'
    elif rc==0 and (P/'PAUSED').exists():state['stage']='paused_by_user'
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
    if (P/'finished.json').exists() and read(P/'finished.json').get('complete'):return
    approved=P/'audits/approved.json'
    if not approved.exists() or not read(approved).get('complete'):return
    for f,h in read(approved)['files'].items():
        if hashlib.sha256(Path(f).read_bytes()).hexdigest()!=h:
            write(P/'queue-status.json',dict(stage='blocked',reason='approved source changed',file=f));return
    all_states={read(f)['task']:read(f) for f in (P/'jobs').glob('*.json')}
    live={t:s for t,s in all_states.items() if alive(s)}
    trains=['train:dc6-on','train:dc6-off'];trained=all(complete(t) for t in trains)
    if trained and any(t.startswith('train:') for t in live):return
    tasks=['eval:'+l+':'+m for l in ('kitchen','oldnoise','newnoise','newpose') for m in ('on','off')] if trained else trains
    if trained and all(complete(t) for t in tasks):
        if any(t.startswith('eval:') for t in live):return
        if not (P/'results-summary.json').exists():
            with (P/'logs/report.log').open('a') as f:rc=subprocess.call([PY,str(P/'make_report.py')],env=env(GPUS[0]),stdout=f,stderr=subprocess.STDOUT)
            if rc:
                write(P/'queue-status.json',dict(stage='report_failed',unix=time.time()));return
        tasks=['bench:on','bench:off']
        if all(complete(t) for t in tasks):
            if live:return
            write(P/'finished.json',dict(complete=True,quality_report=str(P/'RESULTS.txt'),performance=str(P/'performance'),unix=time.time()))
            write(P/'queue-status.json',dict(stage='complete',unix=time.time()));return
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
    bench=tasks[0].startswith('bench:')
    if bench and (live or any(g not in devices or devices[g][0]>1000 or devices[g][1]>5 for g in GPUS)):
        write(P/'queue-status.json',dict(stage='waiting_idle_gpus_for_performance',unix=time.time()));return
    for gpu in GPUS:
        if bench and gpu!=GPUS[0]:continue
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
    write(P/'queue-status.json',dict(stage='performance' if bench else ('evaluation' if trained else 'training'),completed=sum(complete(t) for t in tasks),
        total=len(tasks),pending=pending,blocked=blocked,launched=launched,unavailable=unavailable,occupied_gpus=sorted(occupied),unix=time.time()))
def install():
    old=subprocess.check_output(['crontab','-l'],text=True);assert TAG not in old
    (P/'audits/crontab-before.txt').write_text(old)
    line=f'*/5 * * * * PYTHONDONTWRITEBYTECODE=1 {PY} {P}/controller.py tick >> {P}/logs/cron.log 2>&1 # {TAG}'
    subprocess.run(['crontab','-'],input=old.rstrip()+'\n'+line+'\n',text=True,check=True)
    write(P/'audits/schedule.json',dict(line=line,interval_minutes=5,scope='DC6 only; tests after both epoch2000',unix=time.time()))
    print(line)
if __name__=='__main__':
    if sys.argv[1]=='worker':worker(*sys.argv[2:])
    elif sys.argv[1]=='install':install()
    else:tick()
