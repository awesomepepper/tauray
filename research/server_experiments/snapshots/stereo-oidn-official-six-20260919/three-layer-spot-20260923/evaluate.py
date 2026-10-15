"""Evaluate only the frozen small new-noise/new-pose cohorts, unchanged final models."""
import sys,time,importlib.util,statistics,csv
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from core import *
OUT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('small_train_evaluation',ROOT/'evaluation-train-spot-20260923/run.py')
spot=importlib.util.module_from_spec(spec);spec.loader.exec_module(spot)
evaluation=spot.evaluation

def main(layer,mode):
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=True;evaluation.check_source(True)
    assert layer in ['newnoise','newpose'] and mode in ['off','on'] and torch.cuda.device_count()==1
    manifest=OUT/'manifests'/f'{layer}-{mode}.json';samples=read(manifest)['samples']
    assert len(samples)==24 and {s['scene'] for s in samples}==set(FAMILIES)
    assert all(s['reuse']==mode and s['split']=='test' for s in samples)
    dest=OUT/'evaluation'/layer/mode;assert not dest.exists();dest.mkdir(parents=True)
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
    write(dest/'protocol.json',dict(script=record(__file__),inference=record(ROOT/'evaluation-20260923/evaluate.py'),
        manifest=record(manifest),sources=sources,python=sys.executable,gpu=os.environ['CUDA_VISIBLE_DEVICES'],
        hdr='per-eye original linear HDR RMSE then mean over 48 eyes; no masks or highlight clipping',
        srgb='official Hable, fixed display exposure1, official PSNR and SSIM',
        exposure='noisy-only official autoexposure per eye then geometric mean shared by both eyes',
        independent='new noisy not used for training; newpose cameras absent from all 16 training cameras per scene',
        full_frame=True,model_selection=False))
    rows=[];verified={};start=time.time()
    with torch.inference_mode():
        for i,s in enumerate(samples):
            x,g,noisy,target,exposure,eye_exposures=evaluation.load_sample(s,verified)
            target_srgb=evaluation.transform_feature(target,'hdr','srgb',1.)
            for name in ['noisy']+list(nets):
                y=noisy if name=='noisy' else evaluation.infer(nets[name],x,g,exposure)
                srgb=evaluation.transform_feature(y,'hdr','srgb',1.);values=[]
                for eye in range(2):
                    mse=float((y[eye].double()-target[eye].double()).square().mean())
                    v=dict(eye=['left','right'][eye],hdr_mse=mse,hdr_rmse=math.sqrt(mse),
                        psnr=float(evaluation.compare_images(srgb[eye:eye+1],target_srgb[eye:eye+1],'psnr')),
                        ssim=float(evaluation.compare_images(srgb[eye:eye+1],target_srgb[eye:eye+1],'ssim')))
                    assert all(math.isfinite(v[k]) for k in ['hdr_mse','hdr_rmse','psnr','ssim']);values.append(v)
                row=dict(sample=s['id'],scene=s['scene'],pose=s['pose_id'],seed=s['seed'],reuse=mode,model=name,
                    exposure=exposure,eye_exposures=eye_exposures,metrics=values)
                rows.append(row)
                with (dest/'samples.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
                del y,srgb
            del x,g,noisy,target,target_srgb
            write(dest/'status.json',dict(stage='testing',completed=i+1,total=24,seconds=time.time()-start))
            print('TESTED',layer,mode,i+1,24,s['id'],flush=True)
    assert len(rows)==120
    summary=dict(complete=True,layer=layer,reuse=mode,results=spot.aggregate(rows),
        by_scene={scene:spot.aggregate([r for r in rows if r['scene']==scene]) for scene in FAMILIES},
        verified=list(verified.values()),seconds=time.time()-start)
    write(dest/'summary.json',summary)
    write(dest/'status.json',dict(stage='complete',completed=24,total=24,seconds=time.time()-start))

if __name__=='__main__':main(sys.argv[1],sys.argv[2])
