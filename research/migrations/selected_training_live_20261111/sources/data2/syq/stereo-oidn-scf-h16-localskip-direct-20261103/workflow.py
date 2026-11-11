"""Single persistent worker: verified DDP smoke -> fresh train -> fixed tests."""
import os,sys,subprocess,json,time,fcntl,hashlib,traceback
from pathlib import Path
P=Path(__file__).resolve().parent;OUT=P/'on'
PY='/data3/syq/mono-oidn-official-20260918/env/bin/python'
GPUS=['GPU-9b007ef7-fb93-d395-3913-b87617b626b3','GPU-8042e5e1-c09e-fb70-fa5f-60b7905fb625']
def read(p):return json.loads(p.read_text())
def write(p,d):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(d,indent=2)+'\n');tmp.replace(p)
def status(stage,**kw):write(P/'status.json',dict(stage=stage,unix=time.time(),pid=os.getpid(),**kw))
def env():
    e=os.environ.copy();e.update(CUDA_VISIBLE_DEVICES=','.join(GPUS),NUMPY_MADVISE_HUGEPAGE='0',
        PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',
        TMPDIR=str(OUT/'tmp'),XDG_CACHE_HOME=str(OUT/'cache'),TORCHINDUCTOR_CACHE_DIR=str(OUT/'cache/inductor'))
    return e
def run(label,script,*args):
    if (P/'PAUSE_AFTER_EPOCH').exists():status('paused');raise SystemExit()
    raw=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    rows={v[0].strip():(int(v[1]),int(v[2])) for v in (s.split(',') for s in raw.splitlines())}
    assert all(g in rows and rows[g][0]<1000 and rows[g][1]<=5 for g in GPUS),'GPU busy; do not interrupt others'
    cmd=[PY,'-m','torch.distributed.run','--standalone','--nproc_per_node=2',str(OUT/script),*args]
    log=P/'logs'/f'{label}-{time.time_ns()}.log'
    with log.open('a') as f:
        p=subprocess.Popen(cmd,env=env(),stdout=f,stderr=subprocess.STDOUT)
        status(label,command=cmd,log=str(log),child_pid=p.pid)
        rc=p.wait()
    if rc:raise RuntimeError(f'{label} failed ({rc}); inspect {log}; no automatic invalid restart')
    if (P/'PAUSE_AFTER_EPOCH').exists():status('paused',log=str(log));raise SystemExit()
def approve():
    s=read(OUT/'smoke/scf-h16-local-direct-on/status.json')
    assert s['stage']=='complete' and s['epoch']==3 and s['amp_skips']==0
    assert s['checkpoint_writer_rank']==0 and len(s['ranks'])==2
    assert len({r['model_sha256'] for r in s['ranks']})==1 and all(r['updates']==[3] for r in s['ranks'])
    resumes=list((OUT/'smoke/scf-h16-local-direct-on/attempts').glob('*/resume.json'))
    assert any(read(p)['epoch']==2 and read(p)['optimizer_scheduler_scaler_exact'] and read(p)['ranks_rng_restored']==2 for p in resumes)
    for f in (OUT/'smoke/scf-h16-local-direct-on/attempts').glob('*/initialization-rank*.json'):
        r=read(f);assert r['official']['application']['matched_tensor_count']==32 and r['all_trainable']
        assert r['imported_code']==str(P/'code/stereo_oidn/scf_h16_localskip_model.py')
    e=read(OUT/'audits/eval-smoke-epoch3.json');assert e['complete'] and e['pairs']==2 and e['checkpoint']['sha256']==s['checkpoint_sha256']
    frozen=read(P/'audits/frozen.json');assert frozen['complete']
    assert not (OUT/'results').exists()
    write(OUT/'audits/approved.json',dict(complete=True,files=frozen['files'],smoke_not_formal_initialization=True,exact_resume=True,rank0_only_checkpoint=True,unix=time.time()))
def local_tests():
    for script in ('infer.py','report.py','validate.py'):
        if (P/'PAUSE_AFTER_EPOCH').exists():status('paused');raise SystemExit()
        e=env();e['CUDA_VISIBLE_DEVICES']=GPUS[0]
        if script=='infer.py':
            raw=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
            rows={v[0].strip():(int(v[1]),int(v[2])) for v in (s.split(',') for s in raw.splitlines())}
            assert all(g in rows and rows[g][0]<1000 and rows[g][1]<=5 for g in GPUS),'GPU busy before local tests'
        cmd=[PY,'-u',str(P/'local-test'/script)]
        log=P/'logs'/f'local-{script}-{time.time_ns()}.log'
        with log.open('a') as f:
            child=subprocess.Popen(cmd,env=e,stdout=f,stderr=subprocess.STDOUT)
            status('local-testing',command=cmd,log=str(log),child_pid=child.pid)
            rc=child.wait()
        if rc:raise RuntimeError(f'Local test failed ({rc}): {log}')
    local=read(P/'local-test/complete.json');validation=read(P/'local-test/validation.json')
    assert local['complete'] and local['checkpoint']==read(OUT/'results-summary.json')['checkpoint']
    assert validation['complete'] and validation['pixel_exact_tiles']==462
    assert local['historical_rois']==30 and local['h8_regression_rois']==30 and local['kitchen_rois']==6
def main():
    (P/'logs').mkdir(exist_ok=True)
    with (P/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert read(P/'audits/frozen.json')['complete']
        if not (OUT/'audits/approved.json').exists():
            f=OUT/'smoke/scf-h16-local-direct-on/status.json';epoch=read(f)['epoch'] if f.exists() else 0
            if epoch<2:run('ddp-smoke','train.py','--smoke','--end','2')
            if read(f)['epoch']==2:run('resume-smoke','train.py','--smoke','--end','3')
            run('eval-smoke','evaluate.py','--smoke','--epoch','3');approve()
        f=OUT/'results/scf-h16-local-direct-on/status.json'
        if not f.exists() or read(f).get('stage')!='complete':run('formal-training','train.py')
        assert read(f)['epoch']==2000 and read(f)['stage']=='complete'
        run('final-testing','evaluate.py')
        assert read(OUT/'results-summary.json')['complete']
        local_tests()
        status('complete',report=str(OUT/'RESULTS.txt'),local_report=str(P/'local-test/index.html'))
if __name__=='__main__':
    try:main()
    except Exception:
        status('blocked',error=traceback.format_exc());raise
