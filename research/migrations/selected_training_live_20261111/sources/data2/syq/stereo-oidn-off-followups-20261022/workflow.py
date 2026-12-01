"""Persistent dual-GPU preflight, SCF-H4-off train/test, High-FT-off train/test."""
import fcntl,hashlib,json,os,subprocess,sys,time,traceback
from pathlib import Path
P=Path(__file__).resolve().parent
PY='/data3/syq/mono-oidn-official-20260918/env/bin/python'
S=Path('/data2/syq/stereo-oidn-scf-h4-off-20261022')
H=Path('/data2/syq/stereo-oidn-high-ft-off-20261022')
GPUS=['GPU-9b007ef7-fb93-d395-3913-b87617b626b3','GPU-8042e5e1-c09e-fb70-fa5f-60b7905fb625']
def read(p):return json.loads(p.read_text())
def write(p,d):
    q=p.with_name(p.name+'.tmp');q.write_text(json.dumps(d,indent=2)+'\n');q.replace(p)
def status(stage,**kw):write(P/'status.json',dict(stage=stage,pid=os.getpid(),unix=time.time(),**kw))
def env(out):
    e=os.environ.copy();e.update(CUDA_VISIBLE_DEVICES=','.join(GPUS),NUMPY_MADVISE_HUGEPAGE='0',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',TORCHINDUCTOR_COMPILE_THREADS='1',TMPDIR=str(out/'tmp'),XDG_CACHE_HOME=str(out/'cache'),TORCHINDUCTOR_CACHE_DIR=str(out/'cache/inductor'))
    return e
def pause(out):return any((r/n).exists() for r in (P,out,out.parent) for n in ('PAUSED','PAUSE_AFTER_EPOCH'))
def idle(out):
    while True:
        if pause(out):status('paused');raise SystemExit(0)
        try:
            raw=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True,timeout=20)
            rows={a[0].strip():(int(a[1]),int(a[2])) for a in (l.split(',') for l in raw.splitlines())}
            ok=all(g in rows and rows[g][0]<1000 and rows[g][1]<=5 for g in GPUS)
            if ok:
                probe=subprocess.run([PY,'-c','import torch; assert torch.cuda.device_count()==2; [torch.ones(1,device=f"cuda:{i}").item() for i in range(2)]'],env=env(out),capture_output=True,timeout=45)
                if probe.returncode==0:return
        except (OSError,subprocess.SubprocessError):pass
        status('waiting_for_gpus');time.sleep(30)
def run(label,out,cmd,retry=False):
    for attempt in range(1,9):
        idle(out);log=P/'logs'/f'{label}-{time.time_ns()}.log'
        with log.open('a') as f:
            q=subprocess.Popen(cmd,env=env(out),stdout=f,stderr=subprocess.STDOUT)
            status(label,command=cmd,log=str(log),child_pid=q.pid,attempt=attempt)
            rc=q.wait()
        if pause(out):status('paused',label=label,log=str(log));raise SystemExit(0)
        if rc==0:return
        tail=log.read_text(errors='replace')[-10000:]
        transient=any(t in tail for t in ('No CUDA GPUs','CUDA driver','CUDA error: unknown error','CUDA error: device','CUDA-capable device'))
        if not retry or not transient:raise RuntimeError(f'{label}: exit {rc}, log={log}\n{tail}')
        status('gpu_access_interrupted',label=label,log=str(log));time.sleep(30)
    raise RuntimeError('Repeated GPU interruptions; inspect before restart')
def tr(out,script,*args):return [PY,'-m','torch.distributed.run','--standalone','--nproc_per_node=2',str(out/script),*args]
def trained(out,name):
    f=out/'results'/name/'status.json'
    if not f.exists():return False
    s=read(f)
    if s.get('stage')!='complete' or s.get('epoch')!=2000:return False
    assert hashlib.sha256(Path(s['checkpoint']).read_bytes()).hexdigest()==s['checkpoint_sha256']
    return True
def tested(out,name):
    f=out/'evaluation/epoch-2000/results-summary.json'
    if not f.exists():return False
    s=read(f);assert s['complete'] and s['checkpoint']['sha256']==read(out/'results'/name/'status.json')['checkpoint_sha256']
    return True
def main():
    lock=(P/'workflow.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert read(S/'audits/model-tests.json')['complete']
    assert read(H/'cpu-preflight.json')['complete']
    while not (S/'off/audits/data-check.json').exists():status('waiting_cpu_data_check');time.sleep(15)
    assert read(S/'off/audits/data-check.json')['complete']
    if not (P/'preflight.json').exists():
        for out,name in [(S/'off','scf-h4-off'),(H,'high-ft-off')]:
            s=out/'smoke'/name/'status.json'
            epoch=read(s)['epoch'] if s.exists() else 0
            assert epoch in (0,1,2,3)
            if epoch<2:run(name+'-smoke',out,tr(out,'train.py','--smoke','--end','2'))
            if read(s)['epoch']==2:run(name+'-resume-smoke',out,tr(out,'train.py','--smoke','--end','3'))
            if not (out/'audits/eval-smoke-epoch3.json').exists():run(name+'-eval-smoke',out,tr(out,'evaluate.py','--smoke','--epoch','3'))
        run('approve',H,[PY,str(P/'approve.py')])
    assert read(P/'preflight.json')['complete']
    for out,name in [(S/'off','scf-h4-off'),(H,'high-ft-off')]:
        if not trained(out,name):run(name+'-train',out,tr(out,'train.py'),retry=True)
        assert trained(out,name)
        if not tested(out,name):run(name+'-evaluate',out,tr(out,'evaluate.py'),retry=True)
        assert tested(out,name)
    status('complete',reports=[str(S/'off/RESULTS.txt'),str(H/'RESULTS.txt')],pa_remains_paused=True)
if __name__=='__main__':
    (P/'logs').mkdir(exist_ok=True)
    try:main()
    except Exception:
        status('blocked',error=traceback.format_exc());raise
