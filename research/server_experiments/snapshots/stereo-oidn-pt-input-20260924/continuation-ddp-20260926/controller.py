"""Validated DDP continuation -> two-GPU noisy-only preparation -> two-GPU test."""
import sys,subprocess,time,fcntl,traceback
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from pt_common import *
def stage(name,**kw):
    row=dict(stage=name,active_run=str(HERE),pid=os.getpid(),unix=time.time(),**kw)
    write(HERE/'status.json',row);write(ROOT/'status.json',row);print('STAGE',name,kw,flush=True)
def verify():
    verify_sources()
    for filename in ['training-source.json','evaluation-source.json']:
        for rel,h in read(HERE/filename)['files'].items():assert sha(HERE/rel)==h,rel
def run_jobs(jobs):
    pending=[]
    for label,args in jobs:
        cmd=[PY,'-u']+args;write(HERE/'logs'/(label+'.command.json'),dict(command=cmd,gpus=os.environ['CUDA_VISIBLE_DEVICES']))
        with (HERE/'logs'/(label+'.log')).open('a') as log:p=subprocess.Popen(cmd,cwd=HERE,stdout=log,stderr=subprocess.STDOUT)
        pending.append((label,p))
    write(HERE/'children.json',[dict(name=n,pid=p.pid) for n,p in pending])
    errors=[]
    for name,p in pending:
        result=p.wait()
        if result:errors.append((name,result))
    assert not errors,errors
def main():
    with (HERE/'pipeline.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);verify()
        smoke=read(HERE/'smoke-approved.json');assert smoke['complete']
        assert smoke['source']['sha256']==sha(HERE/'training-source.json')
        assert smoke['status']['stage']=='complete' and smoke['status']['step']==3612
        assert smoke['status']['optimizer_updates']==[3612] and smoke['status']['amp_skips']==0
        stage('evaluation-smoke',train_only=True)
        run_jobs([(f'eval-smoke-{i}',[str(HERE/'evaluate_pt.py'),'smoke','--gpu',str(i)]) for i in [0,1]])
        for i in [0,1]:assert read(HERE/'evaluation'/f'smoke-{i}'/'complete.json')['complete']
        stage('formal-training',model='mono-ft-pt',world_size=2,resumed_from_epoch=30)
        run_jobs([('formal-ddp',['-m','torch.distributed.run','--standalone','--nproc_per_node=2',str(HERE/'ddp_train.py')])])
        status=read(HERE/'formal/mono-ft-pt/status.json')
        if status['stage']=='paused':stage('paused',model='mono-ft-pt',epoch=status['epoch']);return
        assert status['stage']=='complete' and status['epoch']==400 and status['step']==48000
        for state in [status,read(ROOT/'formal/pa-pt/status.json')]:
            cp=state['checkpoint'];assert sha(cp['path'])==cp['sha256']
            saved=torch.load(cp['path'],map_location='cpu',weights_only=True)
            assert saved['epoch']==400 and saved['model_sha256']==state['model_sha256']
            assert all(bool(torch.isfinite(v).all()) for v in saved['model_state'].values())
        stage('test-preprocessing',world_size=2,pairs=160,exposure='noisy only')
        run_jobs([(f'prepare-test-{i}',[str(HERE/'evaluate_pt.py'),'prepare','--gpu',str(i)]) for i in [0,1]])
        for i in [0,1]:assert read(HERE/'evaluation'/f'prepared-{i}.json')['complete']
        stage('testing',world_size=2,scene='kitchen',pairs=160,models=['noisy','official-weight','pa-pt','mono-ft-pt'])
        run_jobs([(f'test-{i}',[str(HERE/'evaluate_pt.py'),'evaluate','--gpu',str(i)]) for i in [0,1]])
        stage('reporting');run_jobs([('report',[str(HERE/'evaluate_pt.py'),'merge'])])
        assert read(HERE/'evaluation/summary.json')['complete']
        stage('complete',mono_checkpoint=status['checkpoint'],report=str(HERE/'evaluation/REPORT.md'))
if __name__=='__main__':
    os.environ.update(CUDA_VISIBLE_DEVICES=','.join(GPUS),OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',
        NUMPY_MADVISE_HUGEPAGE='0',PYTHONDONTWRITEBYTECODE='1',TORCHINDUCTOR_COMPILE_THREADS='1')
    try:main()
    except BaseException as e:
        write(HERE/'failure.json',dict(error=repr(e),traceback=traceback.format_exc(),unix=time.time()));stage('failed',error=repr(e));raise
