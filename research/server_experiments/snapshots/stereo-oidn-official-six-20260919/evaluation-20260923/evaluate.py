"""Frozen-final kitchen evaluation. No checkpoint selection or training mutation."""
import sys,time,statistics
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from core import *
sys.path.insert(0,str(ROOT))
from train import check_source
from dataset import transform_feature
from image import compare_images
from ssim import ms_ssim
OUT=Path(__file__).resolve().parent

def load_sample(s,verified):
    for key in ['sample_archive','static_archive','geometry_archive']:
        r=s[key]
        if r['path'] not in verified:
            assert sha(r['path'])==r['sha256'],r['path']
            verified[r['path']]=r
    with np.load(s['sample_archive']['path'],allow_pickle=False) as z:
        color=z['color'];alb=z['albedo'];nrm=z['normal']
    with np.load(s['static_archive']['path'],allow_pickle=False) as z:target=z['target']
    with np.load(s['geometry_archive']['path'],allow_pickle=False) as z:
        g={k:torch.from_numpy(z[k]).unsqueeze(0).cuda().float() for k in GEO_FIELDS}
    assert all(np.isfinite(a).all() for a in [color,alb,nrm,target])
    exposure,eyes=pair_exposure(color)
    noisy=torch.from_numpy(np.maximum(color,0)).cuda().float()
    target=torch.from_numpy(np.maximum(target,0)).cuda().float()
    x=torch.cat([PUTransferFunction().forward(noisy*exposure),
        torch.from_numpy(np.clip(alb,0,1)).cuda().float(),
        torch.from_numpy(np.clip(nrm,-1,1)*.5+.5).cuda().float()],1).unsqueeze(0).half()
    assert x.shape==(1,2,9,1760,1680)
    return x,g,noisy,target,exposure,eyes

def infer(net,x,g,exposure):
    # Convolutions FP16, preserved FP32 geometry wrappers. No crop or augmentation.
    with torch.autocast('cuda',dtype=torch.float16):y=net(x,g)
    y=PUTransferFunction().inverse(y[0].float().clamp(min=0))/exposure
    assert torch.isfinite(y).all()
    return y

def metrics(output,target):
    # Upstream infer.py default display exposure=1, Hable tonemap then sRGB.
    a=transform_feature(output,'hdr','srgb',1.);b=transform_feature(target,'hdr','srgb',1.)
    out=[]
    for eye in range(2):
        x=a[eye:eye+1];y=b[eye:eye+1]
        row={m:float(compare_images(x,y,m)) for m in ['psnr','ssim','msssim']}
        row['msssim_rt_weights']=float(ms_ssim(x,y,data_range=1.,weights=x.new_tensor([.2]*5)))
        assert all(math.isfinite(v) for v in row.values())
        out.append(dict(eye=['left','right'][eye],**row))
    return out

def main(reuse,smoke=False):
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=True
    check_source(True);assert torch.cuda.device_count()==1
    dest=OUT/('smoke-2' if smoke else reuse);assert not dest.exists(),dest
    dest.mkdir(parents=True)
    manifest=ROOT/'config'/f'test-{reuse}.json'
    samples=read(manifest)['samples'];assert len(samples)==32 and all(s['scene']=='kitchen' for s in samples)
    # Train sample only for implementation smoke, never tune on kitchen.
    if smoke:samples=read(ROOT/'config'/f'train-{reuse}.json')['samples'][:1]
    nets={};sources={};missing=[]
    for kind in ['mono-ft','pa','c']:
        name=f'{kind}-{reuse}';status=read(ROOT/'results'/name/'status.json')
        resolved=ROOT/'recovery-20260923/resolution.json'
        if name=='pa-on' and resolved.exists():
            resolution=read(resolved);assert resolution['complete']
            status=read(Path(resolution['result'])/'status.json')
        if status['stage']!='complete' or status['epoch']!=2000:
            missing.append(dict(name=name,epoch=status['epoch'],reason='final epoch2000 unavailable'));continue
        cp=Path(status['checkpoint']);saved=torch.load(cp,map_location='cpu',weights_only=True)
        assert saved['epoch']==2000 and saved['config']['kind']==kind and saved['config']['reuse']==reuse
        net=PairNetwork(kind);net.load_state_dict(saved['model_state'],strict=True)
        assert state_hash(net)==status['model_sha256']==saved['model_sha256']
        nets[name]=net.eval().cuda().half();sources[name]=record(cp)
    nets['official-weight']=PairNetwork('mono-ft').eval().cuda().half()
    sources['official-weight']=record(WEIGHT)
    write(dest/'protocol.json',dict(manifest=record(manifest),sources=sources,missing=missing,
        python=sys.executable,torch=torch.__version__,gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),
        code=record(__file__),upstream=read(ROOT/'plan.json')['upstream'],
        inference='full-frame half weights+FP16 autocast, FP32 geometry, noisy-only geometric-mean pair autoexposure, official PU forward/inverse',
        metrics='unmodified official compare_images: Hable+sRGB, display exposure=1; additional ms_ssim RT weights [.2]*5',
        aggregation='arithmetic mean over all 64 eye images per reuse; no masks or crops',
        official_weight='official UNet and TZA, shared pair exposure; NOT native OIDN RT API',
        timings='eager GPU forward+inversePU only, synchronized; not optimized deployment benchmarks'))
    verified={};rows=[];begin=time.time()
    with torch.inference_mode():
        for i,s in enumerate(samples):
            x,g,noisy,target,exposure,eyes=load_sample(s,verified)
            for name in ['noisy']+list(nets):
                if name=='noisy':y=noisy;elapsed=None
                else:
                    if i==0:
                        warm=infer(nets[name],x,g,exposure);del warm
                    torch.cuda.synchronize();t=time.perf_counter()
                    y=infer(nets[name],x,g,exposure)
                    torch.cuda.synchronize();elapsed=(time.perf_counter()-t)*1000
                values=metrics(y,target)
                row=dict(sample=s['id'],model=name,reuse=reuse,exposure=exposure,eye_exposures=eyes,
                         metrics=values,forward_ms_pair=elapsed)
                rows.append(row)
                with (dest/'samples.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
                del y
            del x,g,noisy,target
            write(dest/'status.json',dict(stage='testing',completed=i+1,total=len(samples),seconds=time.time()-begin))
            print('TESTED',reuse,i+1,len(samples),s['id'],flush=True)
    summary={}
    for name in ['noisy']+list(nets):
        group=[r for r in rows if r['model']==name];vals=[v for r in group for v in r['metrics']]
        summary[name]={k:statistics.mean(v[k] for v in vals) for k in ['psnr','ssim','msssim','msssim_rt_weights']}
        timings=[r['forward_ms_pair'] for r in group if r['forward_ms_pair'] is not None]
        summary[name].update(pairs=len(group),eye_images=len(vals),median_forward_ms_pair=statistics.median(timings) if timings else None)
    write(dest/'summary.json',dict(complete=True,reuse=reuse,missing=missing,results=summary,verified=list(verified.values()),seconds=time.time()-begin))
    write(dest/'status.json',dict(stage='complete',completed=len(samples),total=len(samples),seconds=time.time()-begin))
    print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':main(sys.argv[1],smoke='--smoke' in sys.argv)
