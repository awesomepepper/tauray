"""Small predeclared, seen-training-data fit audit. Not a generalization test."""
import sys,time,importlib.util,statistics,csv
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from core import *
source=ROOT/'evaluation-20260923/evaluate.py'
spec=importlib.util.spec_from_file_location('kitchen_evaluator',source)
evaluation=importlib.util.module_from_spec(spec);spec.loader.exec_module(evaluation)
OUT=Path(__file__).resolve().parent

def aggregate(rows):
    result={}
    for name in sorted({r['model'] for r in rows}):
        group=[r for r in rows if r['model']==name]
        values=[v for r in group for v in r['metrics']]
        result[name]={key:statistics.mean(v[key] for v in values) for key in ['hdr_rmse','psnr','ssim']}
        result[name].update(pairs=len(group),eye_images=len(values),
            hdr_rmse_global=math.sqrt(statistics.mean(v['hdr_mse'] for v in values)))
    return result

def main(mode):
    assert mode in ['off','on'];torch.set_num_threads(4);torch.backends.cudnn.benchmark=True
    evaluation.check_source(True);assert torch.cuda.device_count()==1
    dest=OUT/mode;assert not dest.exists();dest.mkdir(parents=True)
    manifest=ROOT/'config'/f'train-{mode}.json'
    samples=[s for s in read(manifest)['samples'] if s['pose_id'] in ['p00','p08']]
    samples=sorted(samples,key=lambda s:(s['scene'],s['pose_id'],s['seed']))
    assert len(samples)==24 and {s['scene'] for s in samples}==set(FAMILIES)
    assert all(s['split']=='train' and s['reuse']==mode for s in samples)
    assert {s['seed'] for s in samples}=={330001,330002}
    write(dest/'manifest.json',dict(samples=samples,source=record(manifest),
        selection='All six train scenes; fixed p00 and p08; both original seeds; 24/192 pairs per reuse',
        interpretation='Seen training noisy inputs and poses. Fit audit ONLY, not independent noise/pose/scene generalization.'))
    nets={};sources={}
    for kind in ['mono-ft','pa','c']:
        name=f'{kind}-{mode}';path=ROOT/'results'/name
        if name=='pa-on':
            resolution=read(ROOT/'recovery-20260923/resolution.json');assert resolution['complete'];path=Path(resolution['result'])
        status=read(path/'status.json');assert status['stage']=='complete' and status['epoch']==2000
        cp=Path(status['checkpoint']);saved=torch.load(cp,map_location='cpu',weights_only=True)
        assert saved['epoch']==2000 and saved['config']['kind']==kind and saved['config']['reuse']==mode
        net=PairNetwork(kind);net.load_state_dict(saved['model_state'],strict=True)
        assert state_hash(net)==status['model_sha256']==saved['model_sha256']
        nets[name]=net.eval().cuda().half();sources[name]=record(cp)
    nets['official-weight']=PairNetwork('mono-ft').eval().cuda().half();sources['official-weight']=record(WEIGHT)
    write(dest/'protocol.json',dict(script=record(__file__),inference=record(source),sources=sources,
        python=sys.executable,torch=torch.__version__,gpu=os.environ['CUDA_VISIBLE_DEVICES'],
        inference_policy='Identical to final kitchen: full-frame FP16 convolutions/FP32 geometry, shared noisy-only exposure, official PU inverse.',
        hdr_rmse='Original linear radiance; per-eye RGB/pixel RMSE then eye average; no highlight clipping or mask.',
        srgb='Official Hable tonemap exposure1 then sRGB; official compare_images PSNR and SSIM.',
        aggregation='48 eye images per reuse, balanced six scenes; also per-scene results.',
        training_changed=False,source_data_changed=False,new_rendering=False))
    rows=[];verified={};start=time.time()
    with torch.inference_mode():
        for i,s in enumerate(samples):
            x,g,noisy,target,exposure,eye_exposures=evaluation.load_sample(s,verified)
            target_srgb=evaluation.transform_feature(target,'hdr','srgb',1.)
            for name in ['noisy']+list(nets):
                y=noisy if name=='noisy' else evaluation.infer(nets[name],x,g,exposure)
                srgb=evaluation.transform_feature(y,'hdr','srgb',1.)
                values=[]
                for eye in range(2):
                    a=srgb[eye:eye+1];b=target_srgb[eye:eye+1]
                    mse=float((y[eye].double()-target[eye].double()).square().mean())
                    v=dict(eye=['left','right'][eye],hdr_mse=mse,hdr_rmse=math.sqrt(mse),
                        psnr=float(evaluation.compare_images(a,b,'psnr')),ssim=float(evaluation.compare_images(a,b,'ssim')))
                    assert all(math.isfinite(v[k]) for k in ['hdr_mse','hdr_rmse','psnr','ssim']);values.append(v)
                row=dict(sample=s['id'],scene=s['scene'],pose=s['pose_id'],seed=s['seed'],reuse=mode,model=name,
                    exposure=exposure,eye_exposures=eye_exposures,metrics=values)
                rows.append(row)
                with (dest/'samples.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
                del y,srgb
            del x,g,noisy,target,target_srgb
            write(dest/'status.json',dict(stage='testing',completed=i+1,total=24,seconds=time.time()-start))
            print('TESTED',mode,i+1,24,s['id'],flush=True)
    assert len(rows)==120
    summary=dict(complete=True,reuse=mode,results=aggregate(rows),
        by_scene={scene:aggregate([r for r in rows if r['scene']==scene]) for scene in FAMILIES},
        verified=list(verified.values()),seconds=time.time()-start,
        caveat='Seen training samples, not independent generalization. Fixed subset, not full training set.')
    write(dest/'summary.json',summary)
    with (dest/'summary.csv').open('w') as f:
        writer=csv.writer(f);writer.writerow(['scope','model','pairs','hdr_rmse','srgb_psnr','srgb_ssim'])
        for scope,group in [('all',summary['results'])]+list(summary['by_scene'].items()):
            for model,v in group.items():writer.writerow([scope,model,v['pairs'],v['hdr_rmse'],v['psnr'],v['ssim']])
    write(dest/'status.json',dict(stage='complete',completed=24,total=24,seconds=time.time()-start))
    print(json.dumps(summary['results'],indent=2),flush=True)

if __name__=='__main__':main(sys.argv[1])
