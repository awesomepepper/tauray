"""Persistent fail-closed queue: approval gates precede all six formal runs."""
import subprocess,time,fcntl,traceback
from core import *

def run(label,command):
    write(ROOT/'logs'/(label+'.command.json'),command)
    with (ROOT/'logs'/(label+'.log')).open('a') as out:
        subprocess.run(command,env=os.environ.copy(),stdout=out,stderr=subprocess.STDOUT,check=True)

def main():
    lock=(ROOT/'pipeline.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    os.environ.update(CUDA_VISIBLE_DEVICES='GPU-e2d175d1-1274-a896-ab0d-9d3323a1ade6,GPU-17b043b5-1d91-1224-f151-ae4faeffe4fc',
        NUMPY_MADVISE_HUGEPAGE='0',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',
        PYTHONDONTWRITEBYTECODE='1',TORCHINDUCTOR_COMPILE_THREADS='1')
    try:
        # Preparation has its own durable worker. Do not run competing writers.
        write(ROOT/'queue-status.json',dict(stage='waiting-for-preprocessing',unix=time.time()))
        while not (ROOT/'audits/preprocessing.json').exists():
            assert subprocess.run(['pgrep','-f',r'python -B -u prepare.py prepare'],stdout=subprocess.DEVNULL).returncode==0,'Preparation stopped before completion'
            time.sleep(20)
        for gate in ['numerical','data_audit','optimization']:
            write(ROOT/'queue-status.json',dict(stage='preflight',gate=gate,unix=time.time()))
            run('preflight-'+gate,[PY,'-B','-u',str(ROOT/'preflight.py'),gate])
        for reuse in ['off','on']:
            for kind in ['mono-ft','pa','c']:
                name=f'{kind}-{reuse}'
                write(ROOT/'queue-status.json',dict(stage='ddp-smoke',name=name,unix=time.time()))
                existing=ROOT/'smoke'/name/'status.json'
                if existing.exists() and read(existing)['stage']=='complete':
                    for rel,h in read(existing.parent/'source.json').items():assert sha(ROOT/rel)==h,rel
                    continue
                run('smoke-'+name,[PY,'-B','-u','-m','torch.distributed.run','--standalone','--nproc_per_node=2',str(ROOT/'train.py'),name,'--smoke'])
        run('approve',[PY,'-B','-u',str(ROOT/'preflight.py'),'approve'])
        for reuse in ['off','on']:
            for kind in ['mono-ft','pa','c']:
                name=f'{kind}-{reuse}'
                write(ROOT/'queue-status.json',dict(stage='formal-training',name=name,unix=time.time()))
                run('formal-'+name,[PY,'-B','-u','-m','torch.distributed.run','--standalone','--nproc_per_node=2',str(ROOT/'train.py'),name])
                status=read(ROOT/'results'/name/'status.json');assert status['stage']=='complete' and status['epoch']==2000
        write(ROOT/'complete.json',dict(complete=True,unix=time.time(),results={f'{kind}-{reuse}':read(ROOT/'results'/f'{kind}-{reuse}'/'status.json') for reuse in ['off','on'] for kind in MODELS}))
        write(ROOT/'queue-status.json',dict(stage='complete',unix=time.time()))
    except BaseException as e:
        write(ROOT/'queue-status.json',dict(stage='failed',error=repr(e),traceback=traceback.format_exc(),unix=time.time()))
        raise

if __name__=='__main__':main()
