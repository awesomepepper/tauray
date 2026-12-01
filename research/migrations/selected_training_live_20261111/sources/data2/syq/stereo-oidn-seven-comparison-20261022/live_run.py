import argparse,json,os,subprocess,time
from pathlib import Path
P=Path(__file__).resolve().parent
OLD=Path('/data2/syq/stereo-oidn-scf-canvas-perf-20261020')
REPO=Path('/data2/syq/code/tauray-stereo-oidn-rig-replay-data')
PY='/data3/syq/mono-oidn-official-20260918/env/bin/python'
UUID='GPU-9b007ef7-fb93-d395-3913-b87617b626b3'
def main():
    p=argparse.ArgumentParser();p.add_argument('--name',required=True);p.add_argument('--scene',default='bathroom')
    p.add_argument('--model',choices=('none','rt-balanced','rt-high','mono-ft','high-ft','scf-original','scf-h2-wide','scf-h4-wide'),required=True)
    p.add_argument('--pose',default='p00');p.add_argument('--frames',type=int,default=46)
    p.add_argument('--verify',action='store_true');p.add_argument('--small',action='store_true')
    a=p.parse_args();out=P/'live'/a.name;out.mkdir(parents=True,exist_ok=False)
    sock=str(P/('s'+str(os.getpid())+'.sock'))
    for n in ('tmp','cache'):(P/n).mkdir(exist_ok=True)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=UUID,PYTHONDONTWRITEBYTECODE='1',NUMPY_MADVISE_HUGEPAGE='0',
        OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',TMPDIR=str(P/'tmp'),XDG_CACHE_HOME=str(P/'cache'))
    env.pop('TAURAY_SCF_SOCKET',None);worker=None
    with (out/'worker.log').open('w') as workerlog:
        try:
            if a.model!='none':
                cmd=[PY,str(P/'worker.py'),'--socket',sock,'--output',str(out),'--model',a.model]
                if a.verify:cmd.append('--verify')
                worker=subprocess.Popen(cmd,env=env,cwd=REPO,stdout=workerlog,stderr=subprocess.STDOUT)
                for _ in range(1200):
                    if Path(sock).exists():break
                    if worker.poll() is not None:raise RuntimeError('worker startup failed: '+str(out))
                    time.sleep(.1)
                else:raise TimeoutError('worker startup timeout')
                env['TAURAY_SCF_SOCKET']=sock
            profile=json.loads(Path('/data2/syq/stereo-oidn-quest3-d1-small-v1/config/renderer.json').read_text())
            candidates=[s for s in profile['scenes'] if s['scene_family']==a.scene and s['pose_id']==a.pose];assert len(candidates)==1
            gltfs=[v for v in candidates[0].values() if isinstance(v,str) and v.endswith('.gltf')];assert len(gltfs)==1
            replay=Path('/data2/syq/stereo-oidn-quest3-d1-small-v1/config/replays')/a.scene/(a.pose+'.json')
            cmd=[str(OLD/'live-build/tauray'),'--preset=stereo-restir-v2.1-reuse-on','--rng-seed=330001',
                '--headless='+str(out/'eye_'),'--timing=on','--timing-output='+str(out/'vulkan-timing.log'),
                '--display=headless','--devices=0','--width='+('320' if a.small else '1680'),
                '--height='+('336' if a.small else '1760'),'--frames='+str(a.frames),'--force-double-sided=on',
                '--tonemap=linear','--exposure=1','--filetype='+('exr' if a.verify else 'none'),
                '--accumulation=off','--denoiser=none','--taa.sequence-length=1','--stereo-camera-replay='+str(replay),
                '--stereo-camera-replay-frame=16','--max-ray-depth=8','--restir.temporal-reuse=on',
                '--restir.canonical-samples=1','--restir.spatial-samples=2','--restir.shift-mapping-type=hybrid-shift',
                '--validation=off',gltfs[0]]
            env['TAURAY_FRAME_TIMING']=str(out/'frame-timing.jsonl')
            (out/'command.json').write_text(json.dumps(dict(args=vars(a),command=cmd,uuid=UUID),indent=2)+'\n')
            print('START',a.name,flush=True)
            with (out/'renderer.log').open('w') as log:
                r=subprocess.run(cmd,env=env,cwd=REPO,stdout=log,stderr=subprocess.STDOUT,timeout=1500)
            assert r.returncode==0,('Renderer failed',out)
            if worker:assert worker.wait(timeout=60)==0,('Worker failed',out)
            assert len((out/'frame-timing.jsonl').read_text().splitlines())==a.frames
            (out/'complete.json').write_text(json.dumps(dict(complete=True,frames=a.frames,unix=time.time()))+'\n')
            print('DONE',a.name,flush=True)
        finally:
            if worker and worker.poll() is None:
                worker.terminate()
                try:worker.wait(timeout=20)
                except subprocess.TimeoutExpired:worker.kill();worker.wait()
            Path(sock).unlink(missing_ok=True)
if __name__=='__main__':main()
