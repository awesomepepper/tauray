"""Persistent preflight: no formal launch until every real check passes."""
import os,time,json,subprocess,traceback
from pathlib import Path
import controller as c
P=c.P
def run_many(stage,commands):
    c.write(P/'audits/preflight-status.json',dict(stage=stage,unix=time.time()))
    ps=[]
    for tag,args,gpu in commands:
        log=P/'logs'/f'{tag}.log'
        with log.open('a') as f:p=subprocess.Popen([c.PY,*args],env=c.env(gpu),stdout=f,stderr=subprocess.STDOUT)
        ps.append((tag,p));print('LAUNCHED',tag,p.pid,flush=True)
    failed=[]
    for tag,p in ps:
        rc=p.wait();print('FINISHED',tag,rc,flush=True)
        if rc:failed.append((tag,rc))
    assert not failed,failed
def main():
    assert c.read(P/'audits/model-check.json')['complete']
    run_many('training-smoke',[(f'smoke-{m}-initial',[str(P/'train_dc6.py'),'dc6-'+m,'--smoke'],c.GPUS[i]) for i,m in enumerate(('on','off'))])
    run_many('resume-smoke',[(f'smoke-{m}-resume',[str(P/'train_dc6.py'),'dc6-'+m,'--smoke'],c.GPUS[i]) for i,m in enumerate(('on','off'))])
    run_many('evaluation-smoke',[(f'eval-smoke-{m}',[str(P/'evaluate_dc6.py'),'smoke',m],c.GPUS[i]) for i,m in enumerate(('on','off'))])
    run_many('performance-smoke',[('benchmark-smoke',[str(P/'benchmark_dc6.py'),'on','--smoke'],c.GPUS[0])])
    run_many('controller-check',[('controller-check',[str(P/'check_controller.py')],c.GPUS[0])])
    assert c.read(P/'audits/data-check.json')['complete']
    run_many('approval',[('approval',[str(P/'approve.py')],c.GPUS[0])])
    run_many('install-schedule',[('schedule-install',[str(P/'controller.py'),'install'],c.GPUS[0])])
    run_many('formal-launch',[('formal-launch',[str(P/'controller.py'),'tick'],c.GPUS[0])])
    c.write(P/'audits/preflight-status.json',dict(stage='complete',complete=True,unix=time.time()))
if __name__=='__main__':
    try:main()
    except BaseException:
        c.write(P/'audits/preflight-status.json',dict(stage='blocked',traceback=traceback.format_exc(),unix=time.time()))
        raise
