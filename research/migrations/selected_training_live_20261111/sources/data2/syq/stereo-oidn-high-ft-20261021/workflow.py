"""Ordered native deployment test -> High smoke -> formal -> resume saved PA queue."""
import os,sys,json,time,subprocess,hashlib,fcntl,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parent
TEST=Path('/data2/syq/stereo-oidn-native-ft-20261021')
BASE=Path('/data2/syq/stereo-oidn-official-six-20260919')
CHAIN=Path('/data2/syq/stereo-oidn-continuation-20261021')
PY='/data3/syq/mono-oidn-official-20260918/env/bin/python'
UUIDS='GPU-9b007ef7-fb93-d395-3913-b87617b626b3,GPU-8042e5e1-c09e-fb70-fa5f-60b7905fb625'
ENV=dict(os.environ,CUDA_VISIBLE_DEVICES=UUIDS,PYTHONDONTWRITEBYTECODE='1',NUMPY_MADVISE_HUGEPAGE='0',
    OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',TORCHINDUCTOR_COMPILE_THREADS='1',
    TMPDIR=str(ROOT/'tmp'),XDG_CACHE_HOME=str(ROOT/'cache'),TORCHINDUCTOR_CACHE_DIR=str(ROOT/'cache/inductor'))
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,d):
    q=p.with_name(p.name+f'.{os.getpid()}.tmp');q.write_text(json.dumps(d,indent=2)+'\n');q.replace(p)
def status(stage,**kw):write(ROOT/'workflow-status.json',dict(stage=stage,pid=os.getpid(),unix=time.time(),**kw))
def run(cmd,log):
    with (ROOT/'logs'/log).open('a') as f:
        q=subprocess.Popen(cmd,env=ENV,stdout=f,stderr=subprocess.STDOUT)
        write(ROOT/'active-command.json',dict(command=cmd,pid=q.pid,workflow_pid=os.getpid(),started=time.time(),log=str(ROOT/'logs'/log)))
        rc=q.wait()
    if rc:raise RuntimeError(f'Command failed {rc}: {cmd}; log {log}')
def train_cmd(*extra):return [PY,'-m','torch.distributed.run','--standalone','--nproc_per_node=2',str(ROOT/'train.py'),*extra]
def main():
    lock=(ROOT/'workflow.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    status('waiting_native_test')
    while True:
        s=read(TEST/'status.json')
        if s['stage']=='complete':break
        if s['stage']=='failed':raise RuntimeError('Native test failed; inspect before training')
        job=read(TEST/'job.json');proc=Path(f"/proc/{job['pid']}/cmdline")
        assert proc.exists() and b'test_runner.py' in proc.read_bytes(),'test runner disappeared'
        time.sleep(15)
    assert read(TEST/'parity.json')['complete'] and read(TEST/'results.json')['complete']
    if not (ROOT/'pa-released.json').exists():
        status('releasing_pa_memory');run([PY,str(ROOT/'release_pa.py')],'release-pa.log')
    files=[*ROOT.glob('*.py'),*ROOT.glob('config/*.json'),BASE/'core.py',*sorted((BASE/'upstream/training').glob('*.py')),
           TEST/'weights/rt_hdr_calb_cnrm_large.tza',BASE/'config/train-on.json',BASE/'config/test-on.json']
    snapshot={str(p):sha(p) for p in files}
    write(ROOT/'source-snapshot.json',snapshot)
    status('ddp_smoke')
    smoke=ROOT/'smoke/high-ft-on/status.json'
    if not smoke.exists():run(train_cmd('--smoke','--end','1'),'smoke-first.log')
    if read(smoke)['epoch']==1:run(train_cmd('--smoke','--end','2'),'smoke-resume.log')
    s=read(smoke);assert s['stage']=='complete' and s['epoch']==2 and s['amp_skips']==0
    assert s['optimizer_updates']==[2] and len(s['ranks'])==2 and s['checkpoint_writer_rank']==0
    assert sha(s['checkpoint'])==s['checkpoint_sha256']
    attempts=ROOT/'smoke/high-ft-on/attempts'
    resumes=[read(p) for p in attempts.glob('*/resume.json')]
    assert any(r['epoch']==1 and r['optimizer_scheduler_scaler_exact'] and r['ranks_rng_restored']==2 for r in resumes)
    for p,h in snapshot.items():assert sha(p)==h,p
    write(ROOT/'approved.json',dict(complete=True,files=snapshot,cpu=read(ROOT/'cpu-preflight.json'),smoke=s,resume_checks=resumes,
        native_high_initialization_parity=str(TEST/'parity.json'),unix=time.time()))
    status('formal_training',config=str(ROOT/'config/high-ft-on.json'),test_report=str(TEST/'RESULTS-with-native-ft.txt'))
    write(ROOT/'launch.json',dict(command=train_cmd(),environment={k:ENV[k] for k in ('CUDA_VISIBLE_DEVICES','TMPDIR','XDG_CACHE_HOME','TORCHINDUCTOR_CACHE_DIR')},
        python=PY,unix=time.time(),global_pair_batch=8,world_size=2,official_init=str(TEST/'weights/rt_hdr_calb_cnrm_large.tza')))
    run(train_cmd(),'formal.log')
    s=read(ROOT/'results/high-ft-on/status.json')
    if s['stage']!='complete' or s['epoch']!=2000:
        status('paused',training=s);return
    assert sha(s['checkpoint'])==s['checkpoint_sha256']
    marker=CHAIN/'PAUSED';assert str(ROOT) in marker.read_text()
    marker.rename(ROOT/'continuation-pause-released.txt')
    run([PY,str(CHAIN/'chain.py')],'resume-pa.log')
    status('complete',training=s,pa_queue_resumed=True)
if __name__=='__main__':
    try:main()
    except BaseException:status('blocked',traceback=traceback.format_exc());raise
