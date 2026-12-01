"""Persistent two-GPU queue: fresh SCF-H4 on -> test.

Resume only this run's exact full-state checkpoints after recognized GPU-access
interruptions. Unknown errors block. PA/V/W/VW and FWC tasks are never resumed.
"""
import os,sys,json,time,subprocess,fcntl,hashlib
from pathlib import Path
P=Path(__file__).resolve().parent
PY='/data3/syq/mono-oidn-official-20260918/env/bin/python'
GPUS=['GPU-9b007ef7-fb93-d395-3913-b87617b626b3','GPU-8042e5e1-c09e-fb70-fa5f-60b7905fb625']
def read(p):return json.loads(Path(p).read_text())
def write(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix('.tmp');q.write_text(json.dumps(x,indent=2)+'\n');q.replace(p)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def env(mode):
    e=os.environ.copy();e.update(CUDA_VISIBLE_DEVICES=','.join(GPUS),NUMPY_MADVISE_HUGEPAGE='0',PYTHONDONTWRITEBYTECODE='1',
       OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',TORCHINDUCTOR_COMPILE_THREADS='1',
       TMPDIR=str(P/mode/'tmp'),XDG_CACHE_HOME=str(P/mode/'cache'),TORCHINDUCTOR_CACHE_DIR=str(P/mode/'cache/inductor'))
    return e
def status(stage,**kw):write(P/'queue-status.json',dict(stage=stage,pid=os.getpid(),unix=time.time(),**kw))
def free():
    s=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True,timeout=15)
    rows={a[0].strip():(int(a[1]),int(a[2])) for a in (line.split(',') for line in s.splitlines())}
    if not all(g in rows and rows[g][0]<1000 and rows[g][1]<=5 for g in GPUS):return False
    p=subprocess.run([PY,'-c','import torch;assert torch.cuda.device_count()==2;[(torch.ones(1,device=f"cuda:{i}"),torch.cuda.synchronize(i)) for i in range(2)]'],env=env('on'),capture_output=True,timeout=45)
    return p.returncode==0
def done(mode,kind):
    if kind=='train':
        f=P/mode/f'results/scf-h4-{mode}/milestones/epoch-2000.json'
        if not f.exists():return False
        d=read(f);return d['stage']=='complete' and d['epoch']==2000 and sha(d['checkpoint'])==d['checkpoint_sha256'] and sha(d['training_checkpoint']['path'])==d['training_checkpoint']['sha256']
    f=P/mode/'evaluation/epoch-2000/results-summary.json'
    if not f.exists():return False
    d=read(f);m=read(P/mode/f'results/scf-h4-{mode}/milestones/epoch-2000.json')
    return d.get('complete') and d['checkpoint']['sha256']==m['checkpoint_sha256']
def main():
    lock=(P/'runner.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert read(P/'audits/preflight.json')['complete']
    for mode in ('on',):
      for kind in ('train','evaluate'):
        attempts=0
        while not done(mode,kind):
            if (P/'PAUSED').exists() or (P/'PAUSE_AFTER_EPOCH').exists():status('paused');return
            audit=read(P/mode/'audits/approved.json');assert audit['complete']
            for p,h in audit['files'].items():assert sha(p)==h,('source changed',p)
            try:available=free()
            except Exception:available=False
            if not available:status('waiting_for_gpus',reuse=mode,phase=kind);time.sleep(30);continue
            attempts+=1;log=P/'logs'/f'{mode}-{kind}-{time.time_ns()}.log'
            cmd=[PY,'-m','torch.distributed.run','--standalone','--nproc-per-node=2',str(P/mode/f'{kind}.py')]
            status('running',reuse=mode,phase=kind,command=cmd,log=str(log),attempt=attempts,gpus=GPUS)
            with log.open('a') as f:rc=subprocess.call(cmd,env=env(mode),stdout=f,stderr=subprocess.STDOUT)
            if (P/'PAUSE_AFTER_EPOCH').exists():status('paused_after_epoch',reuse=mode,phase=kind);return
            if rc==0 and done(mode,kind):break
            tail=log.read_text(errors='replace')[-12000:]
            retry=any(s in tail for s in ('No CUDA GPUs','CUDA driver','CUDA error: unknown error','CUDA-capable device','CUDA error: device'))
            if not retry or attempts>=12:status('blocked',reuse=mode,phase=kind,returncode=rc,log=str(log),error_tail=tail);return
            status('gpu_access_interrupted',reuse=mode,phase=kind,log=str(log));time.sleep(30)
    status('complete',reports=[str(P/m/'RESULTS.txt') for m in ('on',)])
if __name__=='__main__':main()
