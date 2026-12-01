"""Run only after explicit resource reservation and pause audit. Does not stop other tasks."""
import json,os,subprocess,time,traceback,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parent
PY='/data3/syq/mono-oidn-official-20260918/env/bin/python'
SCENES=('bathroom','living-room-2','modern-hall','staircase','bathroom2','living-room','kitchen')
ENV=dict(os.environ,CUDA_VISIBLE_DEVICES='GPU-9b007ef7-fb93-d395-3913-b87617b626b3',PYTHONDONTWRITEBYTECODE='1',
         NUMPY_MADVISE_HUGEPAGE='0',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',
         TMPDIR=str(ROOT/'tmp'),XDG_CACHE_HOME=str(ROOT/'cache'))
def status(stage,**kw):
    p=ROOT/'status.json';q=p.with_suffix('.tmp');q.write_text(json.dumps(dict(stage=stage,pid=os.getpid(),unix=time.time(),**kw),indent=2)+'\n');q.replace(p)
def run(script,args,log):
    with (ROOT/log).open('a') as f:subprocess.run([PY,str(script),*args],env=ENV,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=3600)
def main():
    assert (ROOT/'paused.json').exists(),'Must reserve/pause GPU jobs first'
    for n in ('tmp','cache'):(ROOT/n).mkdir(exist_ok=True)
    (ROOT/'sources.json').write_text(json.dumps({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in ROOT.glob('*.py')},indent=2)+'\n')
    status('parity');run(ROOT/'parity.py',[],'parity.log')
    status('live_preflight')
    run(ROOT/'live_run.py',['--name','verify-native-ft','--model','mono-ft','--small','--verify','--frames','1'],'preflight.log')
    run(Path('/data2/syq/stereo-oidn-scf-canvas-perf-20261020/check_live_output.py'),[str(ROOT/'live/verify-native-ft')],'preflight.log')
    run(ROOT/'live_run.py',['--name','fullcheck-native-ft','--model','mono-ft','--frames','2'],'preflight.log')
    status('quality',pairs=104);run(ROOT/'quality.py',[],'quality.log')
    for i,scene in enumerate(SCENES):
        for j,pose in enumerate(('p00','p08')):
            status('latency',completed=i*2+j,total=14,scene=scene,pose=pose)
            name=f'perf-{scene}-{pose}-mono-ft-native'
            if (ROOT/'live'/name/'complete.json').exists():continue
            run(ROOT/'live_run.py',['--name',name,'--model','mono-ft','--scene',scene,'--pose',pose],'latency.log')
    status('report');run(ROOT/'report.py',[],'report.log');status('complete',report=str(ROOT/'RESULTS-with-native-ft.txt'))
if __name__=='__main__':
    try:main()
    except BaseException:status('failed',traceback=traceback.format_exc());raise
