"""PT kitchen evaluation with authenticated linear noisy RAW and independent output."""
import argparse,math,statistics
from pathlib import Path
from mono_ft_pt import *
from dataset import transform_feature
from image import compare_images

DATA=Path(REGISTRY['data_root']);META=DATA/'source-metadata'
DEPLOY=core_path.parents[3]
HEIGHT,WIDTH=1760,1680

def shared_path(original):
    if not original.startswith(('/data1/','/data2/','/data3/')):raise ValueError(original)
    return DEPLOY/original.lstrip('/')

def cohort():
    samples=read(META/'config/test.json')['samples']
    assert samples==read(META/'dataset_manifest.json')['test']
    assert len(samples)==160 and len({s['id'] for s in samples})==160
    assert all(s['split']=='test' and s['scene']=='kitchen' for s in samples)
    return samples,{s['name']:s for s in read(META/'plan.json')['states']}

def raw_folder(raw_root,s):return Path(raw_root)/s['state']/s['id']

def preflight(raw_root):
    samples,states=cohort();missing=[];shared=set()
    for s in samples:
        folder=raw_folder(raw_root,s)
        for name in ('complete.json','eye_0_0.raw','eye_1_0.raw'):
            if not (folder/name).is_file():missing.append(str(folder/name))
        for name in ('sample_archive','static_archive'):
            path=shared_path(states[s['state']]['source'][name]['path'])
            if not path.is_file():shared.add(str(path))
    return dict(complete=not missing and not shared,baseline='mono-ft-pt',pairs=len(samples),
        raw_root=str(raw_root),missing_raw_files=[p for p in missing if p.endswith('.raw')],
        missing_raw_authentication=[p for p in missing if p.endswith('.json')],missing_shared_files=sorted(shared),
        training_cache_accepted=False,exposure_source='noisy input only',evaluation_started=False)

def authenticated_raw(s,raw_root):
    folder=raw_folder(raw_root,s);marker=folder/'complete.json'
    if not marker.is_file():raise FileNotFoundError(f'Authenticated linear PT RAW required: {marker}; training PU cache is not accepted')
    done=read(marker);assert done['complete'] and done['sample']==s
    recs={r['path']:r for r in done['outputs']}
    names=[f'eye_{eye}_0.raw' for eye in range(2)]
    assert set(recs)=={str(Path(s['raw'])/name) for name in names}
    arrays=[]
    for name in names:
        p=folder/name;rec=recs[str(Path(s['raw'])/name)]
        assert p.stat().st_size==rec['bytes']==HEIGHT*WIDTH*4*4 and sha(p)==rec['sha256'],p
        a=np.fromfile(p,dtype='<f4').reshape(HEIGHT,WIDTH,4)[...,:3].transpose(2,0,1).copy()
        if not np.isfinite(a).all() or a.min()<0:raise ValueError(f'Invalid linear noisy RAW: {p}')
        arrays.append(a)
    return np.stack(arrays),record(marker)

def authenticated_archive(rec):
    p=shared_path(rec['path']);assert p.stat().st_size==rec['bytes'] and sha(p)==rec['sha256'],p
    return p

def metrics(output,target):
    a=transform_feature(output,'hdr','srgb',1.);b=transform_feature(target,'hdr','srgb',1.)
    rows=[]
    for eye in range(2):
        mse=float((output[eye].double()-target[eye].double()).square().mean())
        row=dict(eye=['left','right'][eye],hdr_mse=mse,hdr_rmse=math.sqrt(mse),
                 srgb_psnr=float(compare_images(a[eye:eye+1],b[eye:eye+1],'psnr')),
                 srgb_ssim=float(compare_images(a[eye:eye+1],b[eye:eye+1],'ssim')))
        assert all(math.isfinite(row[k]) for k in ('hdr_mse','hdr_rmse','srgb_psnr','srgb_ssim'))
        rows.append(row)
    return rows

def evaluate(raw_root,device):
    ready=preflight(raw_root)
    if not ready['complete']:raise FileNotFoundError('PT RAW or source archives missing; run --preflight for exact filenames. Training cache fallback is disabled.')
    if not device.startswith('cuda') or not torch.cuda.is_available():raise RuntimeError('Original FP16 evaluation requires an available CUDA device')
    verify_package();torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.cuda.set_device(torch.device(device))
    # A unique result directory prevents mixing or overwriting existing baselines.
    import time
    dest=Path(REGISTRY['runtime'])/'evaluation'/str(time.time_ns());dest.mkdir(parents=True)
    net=load_baseline(device=device,dtype=torch.float16);samples,states=cohort();rows=[]
    write(dest/'protocol.json',dict(baseline='mono-ft-pt',weights=record(REGISTRY['weights']['path']),
        code=record(__file__),adapter=record(HERE/'mono_ft_pt.py'),epoch=400,pairs=160,
        exposure='geometric mean of per-eye official autoexposure from linear noisy PT only',
        preprocess='official FP32 PU without max clamp; original raster albedo and world-space normal; FP16 cast',
        metrics='linear HDR RMSE and official Hable+sRGB exposure1 PSNR/SSIM; full frame',
        aggregation='mean per-eye metrics; equal test-eye weighting; separate SPP groups',native_rt_performance_claim=False))
    with torch.inference_mode():
        for s in samples:
            noisy,raw_provenance=authenticated_raw(s,raw_root);source=states[s['state']]['source']
            with np.load(authenticated_archive(source['sample_archive']),allow_pickle=False) as z:albedo=z['albedo'];normal=z['normal']
            x,exposure,eyes=prepare_input(noisy,albedo,normal,device=device,dtype=torch.float16)
            # Load reference only AFTER noisy exposure/input construction.
            with np.load(authenticated_archive(source['static_archive']),allow_pickle=False) as z:reference=z['target']
            target=torch.from_numpy(reference).to(device=device,dtype=torch.float32)
            y=infer(net,x,exposure)
            row=dict(sample=s['id'],state=s['state'],spp=s['spp'],slot=s['slot'],model='mono-ft-pt',exposure=exposure,
                eye_exposures=eyes,raw=raw_provenance,source_aux=source['sample_archive'],reference=source['static_archive'],metrics=metrics(y,target))
            write(dest/f'{s["id"]}.json',row);rows.append(row)
            print('EVALUATED',len(rows),len(samples),s['id'],flush=True)
            del x,y,noisy,albedo,normal,reference,target
    def aggregate(group):
        eyes=[eye for row in group for eye in row['metrics']]
        return {key:statistics.mean(v[key] for v in eyes) for key in ('hdr_rmse','srgb_psnr','srgb_ssim')}
    write(dest/'summary.json',dict(complete=True,model='mono-ft-pt',epoch=400,pairs=160,overall=aggregate(rows),
        by_spp={str(spp):aggregate([r for r in rows if r['spp']==spp]) for spp in (1,2,4,8,16)}))
    return dest

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--raw-root',type=Path,default=DATA/'raw')
    ap.add_argument('--preflight',action='store_true');ap.add_argument('--run',action='store_true');ap.add_argument('--device',default='cuda:0');args=ap.parse_args()
    if args.run and args.preflight:ap.error('Choose --preflight or --run')
    if args.run:print(evaluate(args.raw_root,args.device))
    else:
        report=preflight(args.raw_root);write(Path(REGISTRY['runtime'])/'audits/evaluation-readiness.json',report)
        print(json.dumps({k:(len(v) if isinstance(v,list) else v) for k,v in report.items()},indent=2))
