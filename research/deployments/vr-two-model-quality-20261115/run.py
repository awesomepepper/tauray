"""Resumable two-condition, three-short-trajectory quality queue on GPU1."""
import fcntl,shutil,subprocess,sys,time,traceback
from common import *

def job(folder,cmd,timeout=10800):
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/'complete.json').exists():return
    if shutil.disk_usage(OUT).free<40*1024**3:raise RuntimeError('Test volume has less than 40 GiB free')
    status('running',job=str(folder.relative_to(OUT)))
    write(folder/'command.json',dict(argv=cmd));start=time.time()
    env=os.environ.copy()
    for k in ('TAURAY_SCF_SOCKET','TAURAY_FRAME_TIMING','TAURAY_WALL_MOTION_LOG'):env.pop(k,None)
    with (folder/'run.log').open('a') as log:subprocess.run(cmd,cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=timeout)
    write(folder/'complete.json',dict(complete=True,seconds=time.time()-start))
    print('PASS',str(folder.relative_to(OUT)),round(time.time()-start,1),flush=True)

def capture(trajectory,name):
    old=read(ROOT/'outputs/scf-h16-nsight-20261111/final/kitchen-p00-scf-h16-on/command.json')['command']
    folder=OUT/'capture'/trajectory/name
    remove=('--headless=','--timing-output=','--stereo-camera-replay=','--stereo-camera-replay-frame=','--frames=','--devices=','--preset=')
    cmd=[v for v in old[:-1] if not v.startswith(remove)]
    reuse='on' if name=='h16-lsd-on' else 'off'
    cmd += [f'--preset=stereo-restir-v2.1-reuse-{reuse}',f'--headless={folder}/eye_',f'--timing-output={folder}/timing.log',f'--stereo-camera-replay={OUT}/config/{trajectory}.json','--frames=120','--devices=1',f'--stereo-oidn.capture-directory={folder}/capture','--stereo-oidn.capture-frames='+','.join(map(str,FRAMES)),old[-1]]
    job(folder,cmd)
    m=read(folder/'capture/manifest.json')
    assert [f['frame'] for f in m['frames']]==FRAMES
    assert m['renderer']['stereo_reuse']==(reuse=='on')
    return m

def reference(trajectory,frame,spp=512):
    dest=OUT/'reference'/trajectory/f'{frame:06d}.npy'
    if dest.exists():return
    old=read(ROOT/'outputs/scf-h16-nsight-20261111/final/kitchen-p00-scf-h16-on/command.json')['command'];arrays=[]
    for base_seed in (940001,940002):
        seed=base_seed+frame*100
        folder=OUT/'reference'/trajectory/f'f{frame:03d}-seed{seed}'
        cmd=[old[0],'--preset=reference','--renderer=path-tracer','--sampler=uniform-random','--film=point',f'--samples-per-pixel={spp}','--samples-per-pass=8',f'--rng-seed={seed}',f'--headless={folder}/eye_','--display=headless','--devices=1','--width=1680','--height=1760','--frames=1','--force-double-sided=on','--tonemap=linear','--exposure=1','--filetype=raw','--accumulation=off','--warmup-frames=0','--denoiser=none','--taa.sequence-length=1',f'--stereo-camera-replay={OUT}/config/{trajectory}.json',f'--stereo-camera-replay-frame={frame}','--max-ray-depth=8',old[-1]]
        job(folder,cmd)
        arrays.append(np.stack([np.fromfile(folder/f'eye_{eye}_0.raw',np.float32).reshape(H,W,4)[...,:3].transpose(2,0,1) for eye in range(2)]))
    avg=(arrays[0]+arrays[1])*.5;diff=(arrays[0]-arrays[1])*.5
    assert np.isfinite(avg).all()
    noise=np.sqrt(np.mean(diff.astype(np.float64)**2,axis=(1,2,3)))
    signal=np.sqrt(np.mean(avg.astype(np.float64)**2,axis=(1,2,3)))
    write(dest.with_suffix('.json'),dict(samples_per_seed=spp,seeds=[940001+frame*100,940002+frame*100],total_spp=2*spp,estimated_reference_noise_hdr_rmse=noise.tolist(),estimated_reference_noise_relative_rmse=(noise/signal).tolist(),note='Independent-seed variance estimate, not a proof of convergence'))
    save_array(dest,avg)
    # Only remove our intermediate raw files after the averaged reference is durable.
    for base_seed in (940001,940002):
        for eye in range(2):(dest.parent/f'f{frame:03d}-seed{base_seed+frame*100}'/f'eye_{eye}_0.raw').unlink()

def main():
    lock=(ROOT/'outputs/gpu-benchmark.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    (OUT/'config').mkdir(exist_ok=True)
    for trajectory in TRAJECTORIES:shutil.copy2(ROOT/f'outputs/vr-motion-quality-20261112/config/{trajectory}.json',OUT/'config'/f'{trajectory}.json')
    write(OUT/'protocol.json',dict(models={'h16-lsd-on':'frozen epoch2000 H16 LS-D, stereo reuse on','mono-ft-off':'frozen epoch2000 Mono-FT off weights, native OIDN custom archive, stereo reuse off'},scene='kitchen',trajectories=TRAJECTORIES,resolution=[W,H],fps=90,frames=120,warmup=30,measured=MEASURE,temporal_support_frame=29,reference=dict(spp_per_seed=512,seeds=2,independent_per_frame=True,noise_report=True),display=dict(exposure=EXPOSURE,transform='fixed Reinhard then sRGB',peak_cd_m2=100,contrast=1000,ambient_lux=0,assumption='synthetic display, not a calibrated headset',foveated=False),metrics=['PSNR','SSIM','LPIPS-vgg','HDR relative RMSE','FovVideoVDP/JOD per eye','custom stereo reference-residual warp difference','custom temporal reference-residual warp difference','newly visible region errors'],comparison_scope='combined renderer+denoiser; not isolated network attribution',gpu_index=1,gpu_uuid=os.environ.get('CUDA_VISIBLE_DEVICES'),renderer_sha256=sha(ROOT/'build/renderer/tauray')))
    for trajectory in TRAJECTORIES:
        manifests={name:capture(trajectory,name) for name in MODELS}
        assert all(a['cameras']==b['cameras'] for a,b in zip(manifests[MODELS[0]]['frames'],manifests[MODELS[1]]['frames']))
        for name in MODELS:job(OUT/'jobs'/f'infer-{trajectory}-{name}',[PY,str(HERE/'infer.py'),name,trajectory])
        # Early sampled image-quality results before generating all references.
        for i in (30,60,90,119):reference(trajectory,i)
        job(OUT/'jobs'/f'pilot-metrics-{trajectory}',[PY,'-u',str(HERE/'metrics.py'),trajectory,'--pilot'],timeout=None)
        for i in FRAMES:reference(trajectory,i)
        job(OUT/'jobs'/f'metrics-{trajectory}',[PY,'-u',str(HERE/'metrics.py'),trajectory],timeout=None)
    # Video export cannot block collection of another motion trajectory.
    for trajectory in TRAJECTORIES:
        job(OUT/'jobs'/f'previews-{trajectory}',[PY,'-u',str(HERE/'metrics.py'),trajectory,'--previews'],timeout=None)
    results={t:read(OUT/'metrics'/t/'summary.json') for t in TRAJECTORIES}
    write(OUT/'summary.json',dict(complete=True,trajectories=results,protocol=str(OUT/'protocol.json')))
    status('complete',quality_test_complete=True,summary=str(OUT/'summary.json'))

if __name__=='__main__':
    try:main()
    except Exception:
        status('failed',error=traceback.format_exc(),quality_test_complete=False);raise
