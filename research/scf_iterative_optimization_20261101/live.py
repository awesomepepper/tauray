"""Serial paired live-frame testing; each task has its own persistent evidence."""
import argparse,json,os,subprocess,time,hashlib
from pathlib import Path
P=Path(__file__).resolve().parent
R=Path('/data2/syq/code/tauray-stereo-oidn-rig-replay-data')
PY='/data3/syq/mono-oidn-official-20260918/env/bin/python'
UUID='GPU-9b007ef7-fb93-d395-3913-b87617b626b3'
def write(p,d):p.write_text(json.dumps(d,indent=2)+'\n')
def task(scene,pose,variant,tag,vis,worker_script='live_worker.py'):
    out=P/'live'/f'{tag}-{scene}-{pose}-{variant}'
    if (out/'complete.json').exists():return
    out.mkdir(parents=True,exist_ok=False)
    sock=str(P/f's{os.getpid()}.sock');worker=None
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=UUID,PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',NUMPY_MADVISE_HUGEPAGE='0',TORCH_DISABLE_ADDR2LINE='1',VIS_LIBRARY=vis)
    env.pop('TAURAY_SCF_SOCKET',None)
    with (out/'worker.log').open('w') as log:
        try:
            cmd=[PY,str(P/worker_script),'--socket',sock,'--output',str(out),'--scene',scene,'--pose',pose,'--variant',variant]
            worker=subprocess.Popen(cmd,env=env,cwd=R,stdout=log,stderr=subprocess.STDOUT)
            for _ in range(1800):
                if Path(sock).exists():break
                if worker.poll() is not None:raise RuntimeError('worker startup failed '+str(out))
                time.sleep(.1)
            else:raise TimeoutError('worker startup')
            env['TAURAY_SCF_SOCKET']=sock
            old=Path('/data2/syq/stereo-oidn-seven-comparison-20261022/live')/f'perf-{scene}-{pose}-scf-h4-wide'/'command.json'
            renderer=json.loads(old.read_text())['command']
            renderer=[('--frames=66' if a.startswith('--frames=') else '--headless='+str(out/'eye_') if a.startswith('--headless=') else '--timing-output='+str(out/'vulkan-timing.log') if a.startswith('--timing-output=') else a) for a in renderer]
            config=json.loads(Path('/data2/syq/stereo-oidn-quest3-d1-small-v1/config/renderer.json').read_text())
            for arg in next(s for s in config['scenes'] if s['scene_family']==scene and s['pose_id']==pose).get('arguments',[]):
                if arg not in renderer:renderer.insert(-1,arg)
            assert '--filetype=none' in renderer and '--devices=0' in renderer
            env['TAURAY_FRAME_TIMING']=str(out/'frame-timing.jsonl')
            write(out/'command.json',dict(worker=cmd,renderer=renderer,uuid=UUID,vis=vis,renderer_sha256=hashlib.sha256(Path(renderer[0]).read_bytes()).hexdigest()))
            print('START',out.name,flush=True)
            with (out/'renderer.log').open('w') as f:r=subprocess.run(renderer,env=env,cwd=R,stdout=f,stderr=subprocess.STDOUT,timeout=1200)
            assert r.returncode==0,('renderer failed',out)
            assert worker.wait(timeout=60)==0,('worker failed',out)
            assert len((out/'frame-timing.jsonl').read_text().splitlines())==66
            assert json.loads((out/'quality.json').read_text())['passed']
            write(out/'complete.json',dict(complete=True,unix=time.time()));print('DONE',out.name,flush=True)
        finally:
            if worker and worker.poll() is None:
                worker.terminate()
                try:worker.wait(timeout=20)
                except subprocess.TimeoutExpired:worker.kill();worker.wait()
            Path(sock).unlink(missing_ok=True)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--scenes',nargs='+',default=['kitchen']);ap.add_argument('--poses',nargs='+',default=['p00']);ap.add_argument('--tag',default='v4');ap.add_argument('--vis',default='libvisibility_v4.so');ap.add_argument('--worker',default='live_worker.py');ap.add_argument('--variants',nargs='+',choices=['before','after']);a=ap.parse_args()
    assert (Path('/data2/syq/stereo-oidn-scf-h8-localskip-direct-20261101')/'PAUSE_AFTER_EPOCH').exists()
    for scene in a.scenes:
        for pose in a.poses:
            for variant in (a.variants or (('before','after') if pose=='p00' else ('after','before'))):task(scene,pose,variant,a.tag,a.vis,a.worker)
    print('COMPLETE',flush=True)
if __name__=='__main__':main()
