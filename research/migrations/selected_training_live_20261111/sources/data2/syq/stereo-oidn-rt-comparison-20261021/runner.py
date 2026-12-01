"""Persistent bounded test suite; always resume the explicitly paused jobs."""
import hashlib,json,os,signal,subprocess,time,traceback
from pathlib import Path
P=Path(__file__).resolve().parent
OLD=Path('/data2/syq/stereo-oidn-scf-canvas-perf-20261020')
PY='/data3/syq/mono-oidn-official-20260918/env/bin/python'
UUID='GPU-9b007ef7-fb93-d395-3913-b87617b626b3'
SCENES=('bathroom','living-room-2','modern-hall','staircase','bathroom2','living-room','kitchen')
METHODS=('none','rt-balanced','rt-high','mono-ft','scf-h4-wide')
def read(p):return json.loads(p.read_text())
def write(p,d):
    t=p.with_name(p.name+'.tmp');t.write_text(json.dumps(d,indent=2)+'\n');t.replace(p)
def status(stage,**kw):write(P/'status.json',dict(stage=stage,pid=os.getpid(),unix=time.time(),**kw))
def run(cmd,log):
    with (P/log).open('a') as f:subprocess.run(cmd,env=ENV,stdout=f,stderr=subprocess.STDOUT,check=True)
ENV=dict(os.environ,CUDA_VISIBLE_DEVICES=UUID,PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='4',
    MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',NUMPY_MADVISE_HUGEPAGE='0',TMPDIR=str(P/'tmp'),XDG_CACHE_HOME=str(P/'cache'))
def main():
    try:
        sources=[*P.glob('*.py'),OLD/'live_worker.py',OLD/'live-build/tauray']
        write(P/'sources.json',{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
        status('preflight')
        for method in METHODS[1:]:
            name='verify-v2-'+method
            if not (P/'live'/name/'complete.json').exists():
                run([PY,str(P/'live_run.py'),'--name',name,'--model',method,'--verify','--small','--frames','1'],'preflight.log')
            run([PY,str(OLD/'check_live_output.py'),str(P/'live'/name)],'preflight.log')
        # Full resolution once for every method, validates startup/memory/output before the broad suite.
        for method in METHODS[1:]:
            name='fullcheck-'+method
            if not (P/'live'/name/'complete.json').exists():
                run([PY,str(P/'live_run.py'),'--name',name,'--model',method,'--frames','2'],'preflight.log')
        status('quality',pairs=104)
        run([PY,str(P/'quality.py')],'quality.log')
        tasks=[]
        for si,scene in enumerate(SCENES):
            for pi,pose in enumerate(('p00','p08')):
                shift=(si+pi)%5;order=METHODS[shift:]+METHODS[:shift]
                for method in order:
                    name=f'perf-{scene}-{pose}-{method}'
                    tasks.append(dict(name=name,scene=scene,pose=pose,method=method))
        write(P/'tasks.json',tasks)
        for i,t in enumerate(tasks):
            status('latency',completed=i,total=len(tasks),task=t)
            if (P/'live'/t['name']/'complete.json').exists():continue
            telemetry=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,utilization.gpu,memory.used,temperature.gpu,power.draw','--format=csv,noheader'],text=True)
            with (P/'telemetry.jsonl').open('a') as f:f.write(json.dumps(dict(task=t,unix=time.time(),before=telemetry))+'\n')
            run([PY,str(P/'live_run.py'),'--name',t['name'],'--scene',t['scene'],'--pose',t['pose'],'--model',t['method']],'latency.log')
        status('report');run([PY,str(P/'report.py')],'report.log');status('complete',report=str(P/'RESULTS.txt'))
    except BaseException:
        status('failed',traceback=traceback.format_exc());raise
    finally:
        resumed={}
        for name,j in read(P/'paused.json').items():
            pid=j['pgid']
            try:
                assert os.getpgid(pid)==pid and b'controller.py' in Path(f'/proc/{pid}/cmdline').read_bytes()
                os.killpg(pid,signal.SIGCONT);resumed[name]=dict(pgid=pid,unix=time.time())
            except Exception as e:resumed[name]=dict(error=repr(e))
        write(P/'resumed.json',resumed)
        # The chain's temporary pause marker is removed after root agent checks resumed training.
if __name__=='__main__':main()
