"""Fail-closed PT capture and authenticated, non-destructive preprocessing."""
from pt_common import *
import subprocess,argparse

def authenticated(rec):
    assert Path(rec['path']).stat().st_size==rec['bytes'] and sha(rec['path'])==rec['sha256'],rec['path']

def render(state,sample,folder=None,extra=None):
    folder=Path(folder or sample['raw']);marker=folder/'complete.json'
    if marker.exists():
        done=read(marker)
        assert done['sample']==sample
        for rec in done['outputs']:authenticated(rec)
        return raw_pair(folder)
    assert not folder.exists(),f'Incomplete render needs inspection: {folder}'
    reserve();folder.mkdir(parents=True);authenticated(state['replay'])
    cmd=[str(RUNTIME/'build/tauray'),'--preset=reference','--renderer=path-tracer',
         '--sampler=uniform-random','--film=point',f"--samples-per-pixel={sample['spp']}",
         f"--samples-per-pass={sample['spp']}",f"--rng-seed={sample['seed']}",
         f'--headless={folder}/eye_','--display=headless','--devices=0','--width=1680','--height=1760',
         '--frames=1','--force-double-sided=on','--tonemap=linear','--exposure=1','--filetype=raw',
         '--accumulation=off','--warmup-frames=0','--denoiser=none','--taa.sequence-length=1',
         f"--stereo-camera-replay={state['replay']['path']}",'--stereo-camera-replay-frame=16','--max-ray-depth=8']
    cmd+=state['scene_args']+(extra or [])+[state['scene_path']]
    write(folder/'command.json',dict(argv=cmd,cwd=str(RUNTIME),gpu_uuid=os.environ['CUDA_VISIBLE_DEVICES'],unix=time.time()))
    start=time.time()
    with (folder/'render.log').open('w') as log:subprocess.run(cmd,cwd=RUNTIME,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=900)
    a=raw_pair(folder)
    if '--renderer=view-normal' not in cmd:assert a.min()>=-1e-6
    write(marker,dict(complete=True,sample=sample,outputs=[record(folder/f'eye_{i}_0.raw') for i in range(2)],seconds=time.time()-start))
    print('RENDER',sample['id'],round(time.time()-start,2),flush=True)
    return a

def prepare_static(state):
    d=cache_state(state);d.mkdir(parents=True,exist_ok=True);marker=d/'state.json'
    if marker.exists():
        m=read(marker)
        for r in m['records']:authenticated(r)
        return m
    source=state['source']
    for k in ['static_archive','sample_archive','geometry_archive']:authenticated(source[k])
    with np.load(source['static_archive']['path']) as z:target=z['target']
    exposure,eyes=official.pair_exposure(target)
    if state['split']=='train':
        old=official.CACHE/'states'/state['name'];done=old/'complete.json'
        approved=read(BASE/'audits/preprocessing.json')
        assert sha(done)==approved['states_sha256'][state['name']]
        m=read(done);assert m['complete'] and exposure==m['exposure']
        names=['target.npy',source['id']+'.npy']+[k+'.npy' for k in GEO]
        recs=[m['arrays'][k] for k in names]
        for r in recs:authenticated(r)
        assert np.array_equal(np.load(old/'target.npy'),official.official_color(target,exposure))
        target_path=old/'target.npy';aux_path=old/(source['id']+'.npy');geo={k:str(old/(k+'.npy')) for k in GEO}
    else:
        target_path=d/'target.npy';aux_path=d/'aux.npy';save_array(target_path,official.official_color(target,exposure))
        with np.load(source['sample_archive']['path']) as z:
            alb=z['albedo'];nrm=z['normal']
        aux=np.concatenate([np.clip(alb,0,1).astype(np.float16),(np.clip(nrm,-1,1)*.5+.5).astype(np.float16)],1)
        assert np.isfinite(aux).all();save_array(aux_path,aux);geo={}
        with np.load(source['geometry_archive']['path']) as z:
            for k in GEO:
                a=z[k];assert a.dtype==np.float32 and np.isfinite(a).all();save_array(d/(k+'.npy'),a);geo[k]=str(d/(k+'.npy'))
        recs=[record(p) for p in [target_path,aux_path]+list(geo.values())]
    m=dict(state=state['name'],split=state['split'],exposure=exposure,eye_exposures=eyes,
        target_cache=str(target_path),aux_cache=str(aux_path),geometry=geo,records=recs,
        old_noisy_used=False,aux_channels='3:9 if old nine-channel archive, otherwise 0:6',source=source)
    write(marker,m);return m

def reference_check(state):
    pairs=[]
    for branch in state['references']:
        eyes=[]
        for r in branch:
            authenticated(r);a=np.fromfile(r['path'],dtype='<f4').reshape(1760,1680,4)[...,:3].transpose(2,0,1).copy();eyes.append(a)
        pairs.append(np.stack(eyes))
    a,b=pairs
    with np.load(state['source']['static_archive']['path']) as z:target=z['target']
    assert np.allclose(target,(a+b)*.5,rtol=2e-6,atol=1e-7),'Reference/target mismatch'
    var=np.mean((a.astype(np.float64)-b)**2,axis=(1,2,3))/4
    errors=[]
    for s in state['samples']:
        if s['spp']==16:errors.append(np.mean((raw_pair(s['raw']).astype(np.float64)-target)**2,axis=(1,2,3)))
    noise=np.mean(errors,axis=0);ratio=var/noise
    assert np.isfinite(ratio).all() and (ratio<=.01).all(),f'Reference insufficient: {state["name"]} {ratio}'
    return dict(reference_mse_estimate_per_eye=var.tolist(),noisy16_mse_per_eye=noise.tolist(),fraction=ratio.tolist(),passed=True)

def process(state):
    done=cache_state(state)/'complete.json'
    if done.exists():
        m=read(done);assert m['complete'];return
    start=time.time();meta=prepare_static(state)
    for s in state['samples']:
        a=render(state,s)
        p=Path(s['color_cache'])
        if p.exists():assert np.array_equal(np.load(p),official.official_color(a,meta['exposure']))
        else:save_array(p,official.official_color(a,meta['exposure']))
    ref=reference_check(state)
    write(done,dict(complete=True,state=state['name'],split=state['split'],samples=state['samples'],
        colors=[record(s['color_cache']) for s in state['samples']],static=record(cache_state(state)/'state.json'),
        reference=ref,seconds=time.time()-start))
    print('STATE PASS',state['name'],ref,flush=True)

def auxiliary_audit(state):
    # The retained AOV contract is the original raster G-buffer (including its
    # texture derivatives and world-space normal), NOT the separate ray-traced
    # feature renderer (different texture LOD and optionally view-space normal).
    # Re-run only a diagnostic capture, never use its ReSTIR beauty as PT input.
    import OpenEXR
    d=ROOT/'pilots'/state['name']/'original-gbuffer'
    if not (d/'oidn-capture/manifest.json').exists():
        assert not d.exists();d.mkdir(parents=True)
        cmd=[str(RUNTIME/'build/tauray'),'--preset=stereo-restir-v2.1-reuse-off','--rng-seed=330001',
            '--display=headless','--devices=0','--width=1680','--height=1760','--frames=1',
            '--force-double-sided=on','--tonemap=linear','--exposure=1','--filetype=none','--accumulation=off',
            '--denoiser=none','--taa.sequence-length=1',f'--headless={d}/eye_',
            f"--stereo-camera-replay={state['replay']['path']}",'--stereo-camera-replay-frame=16',
            f'--stereo-oidn.capture-directory={d}/oidn-capture','--stereo-oidn.capture-frames=0']
        cmd+=read(read(ROOT/'plan.json')['source_profile']['path'])['common_args']+state['scene_args']+[state['scene_path']]
        write(d/'command.json',cmd)
        with (d/'render.log').open('w') as log:subprocess.run(cmd,cwd=RUNTIME,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=900)
    with np.load(state['source']['sample_archive']['path']) as z:targets={'albedo':z['albedo'],'shading_normal':z['normal']}
    errors={}
    for name,target in targets.items():
        arr=[]
        for eye in ['left','right']:
            f=d/'oidn-capture'/eye/name/(name+'_000000.exr')
            with OpenEXR.File(str(f)) as exr:a=exr.channels()['RGB'].pixels.transpose(2,0,1).copy()
            arr.append(np.nan_to_num(a,nan=0.0))
        arr=np.stack(arr);err=float(np.max(np.abs(arr-target)));assert np.array_equal(arr,target),(name,err)
        errors[name]=err
    old=read('/data2/syq/stereo-oidn-quest3-d1-training-mask-fixed-20260916/dataset/capture_manifest.json')
    src=next(s for s in old['samples'] if s['scene']==state['name'] and s['seed']==330001 and s['algorithm']=='B')
    cameras=read(d/'oidn-capture/manifest.json')['frames'][0]['cameras']
    for eye in ['left','right']:
        for k in ['view','projection','jitter']:
            assert np.array_equal(cameras[eye][k],src['cameras'][eye][k]),(eye,k)
    return dict(original_gbuffer_exact=True,errors=errors,camera_matrices_and_jitter_exact=True,
        retained_normal_space='world',ray_feature_renderer_is_not_the_retained_aux_contract=True,
        diagnostic_beauty_excluded_from_dataset=True)

def pilot(state):
    marker=ROOT/'audits'/f'pilot-{state["gpu"]}.json'
    if marker.exists():assert read(marker)['complete'];return
    process(state);s=state['samples'][-2];d=ROOT/'pilots'/state['name']
    a=raw_pair(s['raw']);repeat=render(state,s,d/'repeat')
    assert np.array_equal(a,repeat),'Non-deterministic same-seed rendering'
    other=raw_pair(state['samples'][-1]['raw']);assert not np.array_equal(a,other),'Seed ignored'
    partition=render(state,s,d/'partition',['--samples-per-pass=8'])
    # Use the frozen renderer's own pt_seed_gpu_regression.py tolerance: changing
    # dispatch size is not bitwise invariant (rare ~0.1% radiance differences).
    delta=float(np.max(np.abs(a-partition)));assert np.allclose(a,partition,rtol=.002,atol=2e-5),delta
    feature_errors=auxiliary_audit(state)
    write(marker,dict(complete=True,state=state['name'],same_seed_exact=True,changed_seed_changes_output=True,
        partition_max_error=delta,partition_rtol=.002,partition_atol=2e-5,point_aux_errors=feature_errors,unix=time.time()))

def main(gpu,pilots):
    configure_gpu(gpu);torch.set_num_threads(4);verify_sources(True)
    assert torch.cuda.device_count()==1
    states=[s for s in read(ROOT/'plan.json')['states'] if s['gpu']==gpu]
    if pilots:states=[s for s in states if s['name'] in ['bathroom-d1-p00','living-room-d1-p00']]
    for i,s in enumerate(states):
        write(ROOT/f'capture-status-{gpu}.json',dict(stage='pilot' if pilots else 'capture',state=s['name'],completed=i,total=len(states),unix=time.time()))
        (pilot if pilots else process)(s)
    write(ROOT/f'capture-status-{gpu}.json',dict(stage='complete',pilot=pilots,states=len(states),unix=time.time()))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--gpu',type=int,required=True);p.add_argument('--pilot',action='store_true');args=p.parse_args();main(args.gpu,args.pilot)
