import json,os,subprocess,time,traceback,hashlib
from pathlib import Path
P=Path(__file__).resolve().parent
PY='/data3/syq/mono-oidn-official-20260918/env/bin/python'
SCENES=('bathroom','living-room-2','modern-hall','staircase','bathroom2','living-room','kitchen')
METHODS=('none','rt-balanced','rt-high','mono-ft','high-ft','scf-original','scf-h2-wide','scf-h4-wide')
def write(name,d):
    p=P/name;t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(d,indent=2)+'\n');t.replace(p)
def run(script,args=(),log=None):
    with (P/(log or script+'.log')).open('a') as f:
        subprocess.run([PY,str(P/script),*args],cwd=P,env=os.environ,stdout=f,stderr=subprocess.STDOUT,check=True)
def main():
    assert json.loads((P/'preflight.json').read_text())['complete']
    tasks=[]
    for si,scene in enumerate(SCENES):
        for pi,pose in enumerate(('p00','p08')):
            # Deterministic rotating order limits a monotonic clock/temperature bias.
            shift=(2*si+pi)%len(METHODS)
            for method in METHODS[shift:]+METHODS[:shift]:
                tasks.append(dict(scene=scene,pose=pose,method=method,name=f'perf-{scene}-{pose}-{method}'))
    write('tasks.json',tasks)
    write('sources.json',{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in P.glob('*.py')})
    try:
        write('status.json',dict(stage='live_writeback_verification',started=time.time(),pid=os.getpid()))
        for method in METHODS[1:]:
            name='verify-'+method
            if not (P/'live'/name/'complete.json').exists():
                run('live_run.py',('--name',name,'--model',method,'--frames','1','--verify'),log='verify.log')
            if not (P/'live'/name/'renderer-output-parity.json').exists():
                run('check_output.py',(str(P/'live'/name),),log='verify.log')
        priority=[t for t in tasks if t['scene']=='kitchen']
        for i,t in enumerate(priority):
            write('status.json',dict(stage='kitchen_priority',completed=i,total=len(priority),current=t,unix=time.time(),pid=os.getpid()))
            if not (P/'live'/t['name']/'complete.json').exists():
                run('live_run.py',('--name',t['name'],'--scene',t['scene'],'--pose',t['pose'],'--model',t['method']),log='latency.log')
            if (i+1)%8==0:run('kitchen_report.py',log='kitchen-report.log')
        write('status.json',dict(stage='quality',started=time.time(),pid=os.getpid()))
        run('quality_run.py',log='quality.log')
        for i,t in enumerate(tasks):
            write('status.json',dict(stage='performance',completed=i,total=len(tasks),current=t,unix=time.time(),pid=os.getpid()))
            if not (P/'live'/t['name']/'complete.json').exists():
                run('live_run.py',('--name',t['name'],'--scene',t['scene'],'--pose',t['pose'],'--model',t['method']),log='latency.log')
        run('report.py',log='report.log')
        write('status.json',dict(stage='complete',unix=time.time(),pid=os.getpid()))
    except BaseException:
        write('status.json',dict(stage='failed',error=traceback.format_exc(),unix=time.time(),pid=os.getpid()))
        raise
    finally:
        from resume import resume
        restored=resume();deadline=time.time()+240
        while time.time()<deadline:
            latest={n:json.loads((Path('/data2/syq/stereo-oidn-pa-ablation-20261007/results')/n/'status.json').read_text()) for n in restored}
            if all(latest[n]['epoch']>r['paused_epoch'] for n,r in restored.items()):
                write('resume-verified.json',dict(complete=True,statuses=latest,unix=time.time()));break
            time.sleep(5)
        else:write('resume-verified.json',dict(complete=False,statuses=latest,unix=time.time()))
if __name__=='__main__':main()
