from adapter import *
import time,importlib.util,statistics
spec=importlib.util.spec_from_file_location('prior_spot',BASE/'evaluation-train-spot-20260923/run.py')
spot=importlib.util.module_from_spec(spec);spec.loader.exec_module(spot);ev=spot.evaluation

def cohort(layer,mode):
    if layer=='kitchen':return BASE/'config'/f'test-{mode}.json',BASE/'evaluation-hdr-20260923'/mode
    if layer=='oldnoise':
        d=BASE/'evaluation-train-spot-20260923'/mode;return d/'manifest.json',d
    return BASE/'three-layer-spot-20260923/manifests'/f'{layer}-{mode}.json',BASE/'three-layer-spot-20260923/evaluation'/layer/mode

def main(layer,mode):
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=True
    smoke=layer=='smoke'
    if not smoke:
        audit()
        for job in read(OUT/'plan.json')['jobs']:
            s=read(OUT/'results'/job/'status.json');assert s['stage']=='complete' and s['epoch']==2000
    manifest,previous=cohort('oldnoise' if smoke else layer,mode)
    samples=read(manifest)['samples'];samples=samples[:1] if smoke else samples
    dest=OUT/('evaluation-smoke' if smoke else 'evaluation')/layer/mode;dest.mkdir(parents=True,exist_ok=True)
    if (dest/'summary.json').exists() and read(dest/'summary.json')['complete']:return
    models={};sources={}
    for kind in ('pa-v','pa-w','pa-vw'):
        name=kind+'-'+mode;net=VariantPair(kind)
        if not smoke:
            status=read(OUT/'results'/name/'status.json');cp=Path(status['checkpoint'])
            assert sha(cp)==status['checkpoint_sha256']
            weights=torch.load(cp,map_location='cpu',weights_only=True)
            assert weights['epoch']==2000 and weights['config']['kind']==kind and weights['config']['reuse']==mode
            net.load_state_dict(weights['model_state'],strict=True);assert state_hash(net)==weights['model_sha256']==status['model_sha256']
            sources[name]=record(cp)
        models[name]=net.cuda().half().eval()
    protocol=dict(sources=sources,manifest=record(manifest),prior=record(previous/'samples.jsonl'),
        metrics='mean per-eye linear HDR RMSE; official Hable display-exposure1 sRGB PSNR and SSIM',
        exposure='noisy-only geometric-mean shared pair exposure',python=sys.executable,gpu=os.environ['CUDA_VISIBLE_DEVICES'],
        script=record(__file__),inference=record(BASE/'evaluation-20260923/evaluate.py'))
    if (dest/'protocol.json').exists():
        old=read(dest/'protocol.json');assert old['sources']==sources and old['manifest']==protocol['manifest']
    write(dest/'protocol.json',protocol)
    # One atomically written file/sample allows interruption without duplicate rows.
    rows=[];verified={};begin=time.time()
    with torch.inference_mode():
        for i,s in enumerate(samples):
            rp=dest/'samples'/f'{i:03d}.json'
            if rp.exists():
                r=read(rp);assert len(r)==3 and all(x['sample']==s['id'] for x in r);rows.extend(r);continue
            x,g,noisy,target,e,eyes=ev.load_sample(s,verified);target_srgb=ev.transform_feature(target,'hdr','srgb',1.)
            one=[]
            for name,net in models.items():
                if i==0:ev.infer(net,x,g,e)
                torch.cuda.synchronize();t=time.perf_counter();y=ev.infer(net,x,g,e);torch.cuda.synchronize();ms=(time.perf_counter()-t)*1000
                a=ev.transform_feature(y,'hdr','srgb',1.);values=[]
                for eye in range(2):
                    mse=float((y[eye].double()-target[eye].double()).square().mean())
                    v=dict(eye=eye,hdr_mse=mse,hdr_rmse=math.sqrt(mse),
                        psnr=float(ev.compare_images(a[eye:eye+1],target_srgb[eye:eye+1],'psnr')),
                        ssim=float(ev.compare_images(a[eye:eye+1],target_srgb[eye:eye+1],'ssim')))
                    assert all(math.isfinite(v[k]) for k in ('hdr_mse','hdr_rmse','psnr','ssim'));values.append(v)
                one.append(dict(sample=s['id'],scene=s['scene'],model=name,reuse=mode,layer=layer,metrics=values,forward_ms_pair=ms))
                del y,a
            write(rp,one);rows.extend(one);del x,g,noisy,target,target_srgb
            write(dest/'status.json',dict(stage='testing',completed=i+1,total=len(samples),seconds=time.time()-begin))
            print('TESTED',layer,mode,i+1,len(samples),flush=True)
    assert len(rows)==3*len(samples)
    aggregate=spot.aggregate(rows)
    for name in aggregate:aggregate[name]['median_forward_ms_pair']=statistics.median(r['forward_ms_pair'] for r in rows if r['model']==name)
    write(dest/'summary.json',dict(complete=True,layer=layer,reuse=mode,results=aggregate,
        by_scene={scene:spot.aggregate([r for r in rows if r['scene']==scene]) for scene in sorted({r['scene'] for r in rows})},
        verified=list(verified.values()),seconds=time.time()-begin))
    write(dest/'status.json',dict(stage='complete',completed=len(samples),total=len(samples)))

if __name__=='__main__':main(sys.argv[1],sys.argv[2])
