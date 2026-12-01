"""Read-only four-cohort official-weight concat experiment; independent outputs."""
import sys, time, importlib.util, statistics, csv, traceback
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core import *
OUT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('prior_eval', ROOT/'evaluation-train-spot-20260923/run.py')
spot = importlib.util.module_from_spec(spec); spec.loader.exec_module(spot)
ev = spot.evaluation

def rf_bounds():
    # Backward support through longest encoder/bottleneck/decoder path.
    bounds=[]
    for p in range(16):
        a,b=p-3,p+3  # three final 3x3 convolutions
        for _ in range(3):
            a,b=a//2,b//2  # nearest upsample
            a,b=a-2,b+2   # two decoder convolutions
        a,b=a//2,b//2
        a,b=a-2,b+2       # bottleneck
        for _ in range(3):
            a,b=2*a,2*b+1 # pooling backward
            a,b=a-1,b+1
        a,b=2*a,2*b+1
        a,b=a-2,b+2       # enc_conv1 and enc_conv0
        bounds.append(dict(phase=p,left=p-a,right=b-p,span=b-a+1))
    return bounds

def forward(net,x,layout):
    z=x[0]
    with torch.autocast('cuda',dtype=torch.float16):
        if layout=='batch2': return net(z)
        if layout=='sequential': return torch.cat([net(z[0:1]),net(z[1:2])],0)
        gap=int(layout.removeprefix('gap'))
        blank=z.new_zeros((1,9,z.shape[-2],gap))
        packed=torch.cat([z[0:1],blank,z[1:2]],-1)
        output=net(packed);w=z.shape[-1]
        return torch.cat([output[...,:w],output[...,w+gap:w+gap+w]],0)

def hdr(y,e): return PUTransferFunction().inverse(y.float().clamp(min=0))/e

def measures(y,target):
    a=ev.transform_feature(y,'hdr','srgb',1.);b=ev.transform_feature(target,'hdr','srgb',1.)
    values=[]
    for eye in range(2):
        mse=float((y[eye].double()-target[eye].double()).square().mean())
        sl=slice(-128,None) if eye==0 else slice(0,128)
        d=dict(eye=eye,hdr_mse=mse,hdr_rmse=math.sqrt(mse),
            psnr=float(ev.compare_images(a[eye:eye+1],b[eye:eye+1],'psnr')),
            ssim=float(ev.compare_images(a[eye:eye+1],b[eye:eye+1],'ssim')),
            inner_edge_psnr=float(ev.compare_images(a[eye:eye+1,...,sl],b[eye:eye+1,...,sl],'psnr')),
            inner_edge_ssim=float(ev.compare_images(a[eye:eye+1,...,sl],b[eye:eye+1,...,sl],'ssim')))
        assert all(math.isfinite(v) for v in d.values()); values.append(d)
    return values

def cohorts():
    for layer in ['kitchen','oldnoise','newnoise','newpose']:
        for mode in ['off','on']:
            if layer=='kitchen':
                manifest=ROOT/'config'/f'test-{mode}.json';old=ROOT/'evaluation-hdr-20260923'/mode
            elif layer=='oldnoise':
                old=ROOT/'evaluation-train-spot-20260923'/mode;manifest=old/'manifest.json'
            else:
                manifest=ROOT/'three-layer-spot-20260923/manifests'/f'{layer}-{mode}.json'
                old=ROOT/'three-layer-spot-20260923/evaluation'/layer/mode
            samples=read(manifest)['samples'];assert len(samples)==(32 if layer=='kitchen' else 24)
            yield layer,mode,manifest,old,samples

def probe(net,x,e):
    bounds=rf_bounds();assert max(max(v['left'],v['right']) for v in bounds)<128
    ys={k:forward(net,x,k) for k in ['batch2','gap0','gap256','gap512']}
    changed=x.clone();changed[:,1]=0
    changed2=x.clone();changed2[:,0]=0
    isolation={}
    for k in ['gap0','gap256','gap512']:
        left=float((forward(net,changed,k)[0]-ys[k][0]).abs().max())
        right=float((forward(net,changed2,k)[1]-ys[k][1]).abs().max())
        isolation[k]=dict(left_max_pu_change=left,right_max_pu_change=right)
    assert isolation['gap256']['left_max_pu_change']==0 and isolation['gap256']['right_max_pu_change']==0
    diff=(ys['gap256'].float()-ys['batch2'].float()).abs()
    stability=float((ys['gap256'].float()-ys['gap512'].float()).abs().max())
    details=dict(rf=bounds,isolation=isolation,gap256_vs512_max_pu=stability,
        gap256_vs_batch2_max_pu=float(diff.max()),gap256_vs_batch2_mean_pu=float(diff.mean()),
        beyond_inner128_max_pu=max(float(diff[0,...,:-128].max()),float(diff[1,...,128:].max())))
    assert stability<.003
    write(OUT/'isolation.json',details)
    del ys,changed,changed2,diff
    timings={}
    # Resident input, uncompiled eager, warmup and CUDA synchronization. Includes
    # packing, network, unpacking, inverse PU; excludes I/O/exposure/metrics.
    for k in ['sequential','batch2','gap0','gap256','gap512']:
        for _ in range(3): y=hdr(forward(net,x,k),e);del y
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
        resident=torch.cuda.memory_allocated();times=[]
        for _ in range(15):
            torch.cuda.synchronize();t=time.perf_counter()
            y=hdr(forward(net,x,k),e);torch.cuda.synchronize()
            times.append((time.perf_counter()-t)*1000);del y
        timings[k]=dict(median_ms=statistics.median(times),min_ms=min(times),max_ms=max(times),
            repetitions=15,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
            peak_extra_mib=(torch.cuda.max_memory_allocated()-resident)/2**20)
    write(OUT/'performance.json',timings)
    print('PROBE',json.dumps(details), 'PERFORMANCE',json.dumps(timings),flush=True)

def main():
    assert not (OUT/'samples.jsonl').exists()
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=True
    ev.check_source(True);assert torch.cuda.device_count()==1
    net,initialization=build_model('mono-ft');net=net.eval().cuda().half()
    cs=list(cohorts())
    write(OUT/'protocol.json',dict(script=record(__file__),official_code=record(ROOT/'upstream/training/model.py'),
        core=record(ROOT/'core.py'),initialization=initialization,python=sys.executable,torch=torch.__version__,
        gpu=os.environ['CUDA_VISIBLE_DEVICES'],device=torch.cuda.get_device_name(),
        gap=256,gap_fill='zero in all nine preprocessed PU/albedo/normal channels',
        input_shape=[1,9,1760,3616],source_eye_shape=[1760,1680],alignment=16,
        exposure='fixed noisy-only shared geometric mean; no exposure estimation on packed canvas',
        inference='official Balanced UNet/TZA, FP16 eager; not native RT API; no training',
        metrics='previous official HDR RMSE/Hable display1 sRGB PSNR/SSIM, mean per eye',
        cohorts=[dict(layer=l,reuse=m,manifest=record(p),pairs=len(s),prior=record(o/'samples.jsonl')) for l,m,p,o,s in cs],
        comparison='noisy, Mono-FT, PA, C prior exact-cohort results; official batch2 and gap256 freshly measured'))
    rows=[];verified={};start=time.time();done=0;results={};sanity=[]
    with torch.inference_mode():
        s=read(ROOT/'config/train-off.json')['samples'][0]
        x,g,noisy,target,e,eyes=ev.load_sample(s,verified);probe(net,x,e)
        del x,g,noisy,target
        for layer,mode,manifest,old,samples in cs:
            previous=[json.loads(line) for line in (old/'samples.jsonl').read_text().splitlines()]
            ids={s['id'] for s in samples};assert {r['sample'] for r in previous}==ids
            group=[]
            for s in samples:
                x,g,noisy,target,e,eyes=ev.load_sample(s,verified)
                for layout in ['batch2','gap256']:
                    t=time.perf_counter();y=hdr(forward(net,x,layout),e)
                    vals=measures(y,target)
                    row=dict(layer=layer,reuse=mode,sample=s['id'],scene=s['scene'],model=layout,metrics=vals)
                    if layout=='batch2':
                        prior=next(r for r in previous if r['sample']==s['id'] and r['model']=='official-weight')
                        diffs={k:max(abs(vals[j][k]-prior['metrics'][j][k]) for j in range(2)) for k in ['hdr_rmse','psnr','ssim']}
                        assert diffs['psnr']<.003 and diffs['ssim']<.00003 and diffs['hdr_rmse']<.0003,diffs
                        sanity.append(diffs)
                    with (OUT/'samples.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
                    group.append(row);rows.append(row);del y
                del x,g,noisy,target
                done+=1;write(OUT/'status.json',dict(stage='testing',completed=done,total=208,layer=layer,reuse=mode,seconds=time.time()-start))
                print('TESTED',done,208,layer,mode,s['id'],flush=True)
            ag=spot.aggregate(group)
            for layout in ag:
                values=[v for r in group if r['model']==layout for v in r['metrics']]
                for metric in ['inner_edge_psnr','inner_edge_ssim']:ag[layout][metric]=statistics.mean(v[metric] for v in values)
            prev=spot.aggregate(previous)
            results[f'{layer}-{mode}']=dict(fresh=ag,prior=prev)
            write(OUT/'partial-summary.json',results)
    write(OUT/'summary.json',dict(complete=True,results=results,seconds=time.time()-start,
        verified=list(verified.values()),max_prior_discrepancy={k:max(r[k] for r in sanity) for k in sanity[0]}))
    with (OUT/'summary.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['cohort','method','hdr_rmse','psnr','ssim'])
        for cohort,result in results.items():
            for name,v in {**result['prior'],**result['fresh']}.items():w.writerow([cohort,name,v['hdr_rmse'],v['psnr'],v['ssim']])
    write(OUT/'status.json',dict(stage='complete',completed=done,total=208,seconds=time.time()-start))
    print('COMPLETE',time.time()-start,flush=True)

if __name__=='__main__':
    try: main()
    except Exception:
        write(OUT/'failure.json',dict(time=time.time(),traceback=traceback.format_exc()));raise
