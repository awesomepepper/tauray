"""Persistent two-lane PT training queue; evaluate only after BOTH fixed finals."""
import os,sys,json,time,fcntl,subprocess,hashlib
from pathlib import Path
P=Path(__file__).resolve().parent
PY='/data3/syq/mono-oidn-official-20260918/env/bin/python'
GPUS=['GPU-9b007ef7-fb93-d395-3913-b87617b626b3','GPU-8042e5e1-c09e-fb70-fa5f-60b7905fb625']
NAMES=['wc-pt','dc6-pt']
LAYERS=['kitchen','oldnoise','newnoise','newpose']
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_name(p.name+f'.{os.getpid()}.tmp');t.write_text(json.dumps(x,indent=2)+'\n');t.replace(p)
def jf(task):return P/'jobs'/(task.replace(':','-')+'.json')
def complete(task):
    a=task.split(':')
    if a[0]=='train':
        p=P/'results'/a[1]/'status.json'
        if not p.exists():return False
        s=read(p);cp=Path(s.get('checkpoint','/nonexistent'))
        return s.get('stage')=='complete' and s.get('epoch')==400 and s.get('step')==48000 and cp.is_file() and sha(cp)==s.get('checkpoint_sha256')
    p=P/'evaluation'/a[1]/a[2]/'summary.json'
    if not p.exists():return False
    s=read(p);st=read(P/'results'/a[2]/'status.json')
    return s.get('complete') is True and s['checkpoint']['sha256']==st['checkpoint_sha256']
def alive(s):
    try:
        raw=Path(f"/proc/{s['pid']}/cmdline").read_bytes()
        state=Path(f"/proc/{s['pid']}/stat").read_text().rsplit(')',1)[1].split()[0]
        return state!='Z' and str(P/'controller.py').encode() in raw and b'worker' in raw and s['task'].encode() in raw
    except (OSError,KeyError):return False
def env(uuid):
    e=os.environ.copy();e.update(CUDA_VISIBLE_DEVICES=uuid,PYTHONDONTWRITEBYTECODE='1',NUMPY_MADVISE_HUGEPAGE='0',
        OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',TORCHINDUCTOR_COMPILE_THREADS='1',
        TMPDIR=str(P/'tmp'),XDG_CACHE_HOME=str(P/'cache'),TORCHINDUCTOR_CACHE_DIR=str(P/'cache/inductor'))
    return e
def worker(task,uuid,attempt):
    attempt=int(attempt);a=task.split(':');script='train.py' if a[0]=='train' else 'evaluate.py'
    cmd=[PY,'-u',str(P/script)]+a[1:];log=P/'logs'/f'{task.replace(":","-")}-attempt{attempt}.log'
    s=dict(task=task,gpu=uuid,attempt=attempt,pid=os.getpid(),stage='running',started=time.time(),log=str(log),command=cmd)
    write(jf(task),s)
    with log.open('a') as f:rc=subprocess.call(cmd,env=env(uuid),stdout=f,stderr=subprocess.STDOUT)
    s.update(returncode=rc,finished=time.time())
    if rc==0 and complete(task):s['stage']='complete'
    elif rc==0 and (P/'PAUSED').exists():s['stage']='paused_by_user'
    else:
        tail=log.read_text(errors='replace')[-6000:]
        retry=rc in (-9,-15) or any(t in tail for t in ('No CUDA GPUs','CUDA driver','device is busy','CUDA-capable device','CUDA error: unknown error','CUDA error: device'))
        s.update(stage='retryable' if retry and attempt<8 else 'blocked',error_tail=tail)
    write(jf(task),s)
def report():
    results={};lines=['WC-OIDN-PT and DC6-OIDN-PT: fixed epoch400; 48000 planned updates.','']
    for layer in LAYERS:
        groups=[read(P/'evaluation'/layer/n/'summary.json') for n in NAMES]
        assert groups[0]['samples']==groups[1]['samples']
        for baseline in ('noisy','official-weight','pa-pt','mono-ft-pt'):
            assert groups[0]['overall'][baseline]==groups[1]['overall'][baseline]
        overall=dict(groups[0]['overall']);overall[NAMES[1]]=groups[1]['overall'][NAMES[1]]
        by_spp={s:dict(g) for s,g in groups[0]['by_spp'].items()}
        for s in by_spp:by_spp[s][NAMES[1]]=groups[1]['by_spp'][s][NAMES[1]]
        results[layer]=dict(overall=overall,by_spp=by_spp,pairs=len(groups[0]['samples']))
        lines += [layer,'model / HDR RMSE / sRGB PSNR / sRGB SSIM']
        for n,v in overall.items():lines.append(f"{n}: {v['hdr_rmse']:.6f} / {v['srgb_psnr']:.4f} / {v['srgb_ssim']:.6f}")
        lines.append('')
    write(P/'results-summary.json',dict(complete=True,results=results,unix=time.time()))
    (P/'RESULTS.txt').write_text('\n'.join(lines)+'\n')
def tick():
    lock=(P/'controller.lock').open('a')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:return
    if (P/'PAUSED').exists():return
    if (P/'finished.json').exists() and read(P/'finished.json').get('complete'):return
    a=read(P/'audits/approved.json');assert a['complete']
    for p,h in a['files'].items():
        if sha(p)!=h:
            write(P/'queue-status.json',dict(stage='blocked',reason='approved file changed',file=p,unix=time.time()));return
    states={read(f)['task']:read(f) for f in (P/'jobs').glob('*.json')}
    live={t:s for t,s in states.items() if alive(s)}
    trained=all(complete('train:'+n) for n in NAMES)
    if trained and any(t.startswith('train:') for t in live):return
    tasks=['eval:'+l+':'+n for l in LAYERS for n in NAMES] if trained else ['train:'+n for n in NAMES]
    if trained and all(complete(t) for t in tasks):
        if live:return
        report();write(P/'finished.json',dict(complete=True,unix=time.time()));return
    pending=[];blocked=[]
    for t in tasks:
        if complete(t) or t in live:continue
        s=states.get(t,{})
        if s.get('stage')=='blocked' or s.get('attempt',0)>=8:blocked.append(t)
        else:pending.append(t)
    try:
        raw=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True,timeout=20)
        devices={a[0].strip():(int(a[1]),int(a[2])) for a in (l.split(',') for l in raw.strip().splitlines())}
    except Exception:
        write(P/'queue-status.json',dict(stage='waiting_gpu_access',unix=time.time()));return
    occupied={s['gpu'] for s in live.values()};launched=[];unavailable=[]
    for uuid in GPUS:
        if not pending:break
        if uuid in occupied or uuid not in devices:continue
        mem,util=devices[uuid]
        if mem>1000 or util>5:continue
        try:
            probe=subprocess.run([PY,'-c','import torch; x=torch.ones(1,device="cuda"); x.add_(1); torch.cuda.synchronize(); assert x.item()==2'],
                env=env(uuid),capture_output=True,text=True,timeout=45)
            if probe.returncode:unavailable.append(dict(gpu=uuid,error=probe.stderr[-1000:]));continue
        except subprocess.TimeoutExpired:unavailable.append(dict(gpu=uuid,error='CUDA probe timeout'));continue
        task=pending.pop(0);attempt=states.get(task,{}).get('attempt',0)+1
        with (P/'logs/workers.log').open('a') as log:
            p=subprocess.Popen([PY,str(P/'controller.py'),'worker',task,uuid,str(attempt)],env=env(uuid),stdout=log,stderr=log,start_new_session=True)
        write(jf(task),dict(task=task,gpu=uuid,attempt=attempt,pid=p.pid,stage='starting',started=time.time()))
        launched.append(task);occupied.add(uuid)
    write(P/'queue-status.json',dict(stage='evaluation' if trained else 'training',pending=pending,blocked=blocked,
        launched=launched,occupied=sorted(occupied),unavailable=unavailable,unix=time.time()))
def run():
    lock=(P/'persistent-session.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while True:
        tick()
        if (P/'finished.json').exists():return
        time.sleep(60)
if __name__=='__main__':
    if sys.argv[1]=='worker':worker(*sys.argv[2:])
    elif sys.argv[1]=='run':run()
    else:tick()

