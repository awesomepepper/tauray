import argparse,json,os,subprocess,time,hashlib
from pathlib import Path
P=Path(__file__).resolve().parent
OLD=Path('/data2/syq/stereo-oidn-scf-canvas-perf-20261020')
REPO=Path('/data2/syq/code/tauray-stereo-oidn-rig-replay-data')
PY='/data3/syq/mono-oidn-official-20260918/env/bin/python'
UUID='GPU-9b007ef7-fb93-d395-3913-b87617b626b3'
SCENES=['kitchen','bathroom','living-room-2','modern-hall','staircase','bathroom2','living-room']
def write(p,d):p.write_text(json.dumps(d,indent=2)+'\n')
def task(scene,pose,model):
    name=f'{scene}-{pose}-{model}';out=P/'live'/name
    if (out/'complete.json').exists():return
    out.mkdir(parents=True,exist_ok=False);sock=str(P/('s'+str(os.getpid())+'.sock'))
    for n in ('tmp','cache'):(P/n).mkdir(exist_ok=True)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=UUID,PYTHONDONTWRITEBYTECODE='1',NUMPY_MADVISE_HUGEPAGE='0',
        OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',TMPDIR=str(P/'tmp'),XDG_CACHE_HOME=str(P/'cache'))
    env.pop('TAURAY_SCF_SOCKET',None);worker=None
    with (out/'worker.log').open('w') as workerlog:
        try:
            worker=subprocess.Popen([PY,str(P/'worker.py'),'--socket',sock,'--output',str(out),'--model',model,'--scene',scene,'--pose',pose],env=env,cwd=REPO,stdout=workerlog,stderr=subprocess.STDOUT)
            for _ in range(1800):
                if Path(sock).exists():break
                if worker.poll() is not None:raise RuntimeError('worker startup failed: '+name)
                time.sleep(.1)
            else:raise TimeoutError('worker startup')
            env['TAURAY_SCF_SOCKET']=sock
            old=Path('/data2/syq/stereo-oidn-seven-comparison-20261022/live')/f"perf-{scene}-{pose}-{'scf-h4-wide' if model=='scf-h8-wide' else model}"/'command.json'
            saved=json.loads(old.read_text());cmd=saved['command']
            cmd=[('--frames=66' if t.startswith('--frames=') else '--headless='+str(out/'eye_') if t.startswith('--headless=') else '--timing-output='+str(out/'vulkan-timing.log') if t.startswith('--timing-output=') else t) for t in cmd]
            # Preserve scene-specific lighting switches; legacy live_run omitted them.
            profile=json.loads(Path('/data2/syq/stereo-oidn-quest3-d1-small-v1/config/renderer.json').read_text())
            entry=next(s for s in profile['scenes'] if s['scene_family']==scene and s['pose_id']==pose)
            scene_args=entry.get('arguments',[])
            for arg in scene_args:
                if arg not in cmd:cmd.insert(-1,arg)
            assert '--filetype=none' in cmd and '--devices=0' in cmd and '--width=1680' in cmd
            env['TAURAY_FRAME_TIMING']=str(out/'frame-timing.jsonl')
            write(out/'command.json',dict(command=cmd,uuid=UUID,scene=scene,pose=pose,model=model,scene_arguments=scene_args,
                renderer_sha256=hashlib.sha256(Path(cmd[0]).read_bytes()).hexdigest()))
            print('START',name,flush=True)
            with (out/'renderer.log').open('w') as log:
                r=subprocess.run(cmd,env=env,cwd=REPO,stdout=log,stderr=subprocess.STDOUT,timeout=1800)
            assert r.returncode==0,('renderer failed',name)
            assert worker.wait(timeout=60)==0,('worker failed',name)
            assert len((out/'frame-timing.jsonl').read_text().splitlines())==66
            write(out/'complete.json',dict(complete=True,frames=66,unix=time.time()))
            print('DONE',name,flush=True)
        finally:
            if worker and worker.poll() is None:
                worker.terminate()
                try:worker.wait(timeout=20)
                except subprocess.TimeoutExpired:worker.kill();worker.wait()
            Path(sock).unlink(missing_ok=True)
def main():
    a=argparse.ArgumentParser();a.add_argument('--smoke',action='store_true');args=a.parse_args()
    assert (P/'training-paused.json').exists()
    tasks=[(s,p,m) for s in SCENES for p in ('p00','p08') for m in (('rt-balanced','scf-h8-wide') if p=='p00' else ('scf-h8-wide','rt-balanced'))]
    if args.smoke:tasks=tasks[:2]
    for i,t in enumerate(tasks):
        write(P/'status.json',dict(stage='running',completed=i,total=len(tasks),task=t,pid=os.getpid(),unix=time.time()));task(*t)
    write(P/'status.json',dict(stage='complete',completed=len(tasks),total=len(tasks),unix=time.time()))
if __name__=='__main__':main()
