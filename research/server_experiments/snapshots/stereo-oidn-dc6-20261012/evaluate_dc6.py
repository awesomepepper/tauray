"""Fixed final, identical four cohorts; no geometric input to DC6."""
from common import *
import importlib.util,statistics
spec=importlib.util.spec_from_file_location('dc6_prior_evaluation',BASE/'evaluation-20260923/evaluate.py')
ev=importlib.util.module_from_spec(spec);spec.loader.exec_module(ev)

def aggregate(rows,eye=None):
    vals=[v for r in rows for v in r['metrics'] if eye is None or v['eye']==eye]
    return dict(hdr_rmse=statistics.mean(v['hdr_rmse'] for v in vals),psnr=statistics.mean(v['psnr'] for v in vals),
        ssim=statistics.mean(v['ssim'] for v in vals),pairs=len(rows),eye_images=len(vals))

def main(layer,mode):
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=True
    assert torch.cuda.device_count()==1
    smoke=layer=='smoke';name='dc6-'+mode
    if not smoke:audit()
    status=read(OUT/('smoke' if smoke else 'results')/name/'status.json')
    cp=Path(status['checkpoint']);assert sha(cp)==status['checkpoint_sha256']
    saved=torch.load(cp,map_location='cpu',weights_only=True)
    assert saved['smoke']==smoke and saved['config']['reuse']==mode and saved['config']['model_id']==MODEL_ID
    if not smoke:assert saved['epoch']==2000 and status['stage']=='complete'
    net=Pair();net.load_state_dict(saved['model_state'],strict=True);assert state_hash(net)==saved['model_sha256']
    net=net.cuda().half().eval();mf,prior=cohort('oldnoise' if smoke else layer,mode)
    samples=read(mf)['samples'];samples=samples[:1] if smoke else samples
    assert all(s['reuse']==mode for s in samples)
    dest=OUT/('eval-smoke' if smoke else 'evaluation')/layer/mode;dest.mkdir(parents=True,exist_ok=True)
    verified={};rows=[];seen=set()
    protocol=dict(checkpoint=record(cp),manifest=record(mf),exposure='noisy-only shared geometric mean',
        metrics='official Hable exposure1+sRGB PSNR/SSIM; mean per-eye HDR RMSE',model_id=MODEL_ID,mode=mode,
        python=sys.executable,geometry_used_by_model=False,diagnostics='fixed exposure, distribution-shift sensitivity only')
    if (dest/'protocol.json').exists():assert read(dest/'protocol.json')==protocol
    else:write(dest/'protocol.json',protocol)
    with torch.inference_mode():
        for i,s in enumerate(samples):
            extra=layer=='oldnoise' and s['scene'] not in seen;seen.add(s['scene'])
            f=dest/'samples'/f'{i:03d}.json'
            if f.exists():
                row=read(f);assert row['sample']==s['id'] and row['checkpoint_sha256']==status['checkpoint_sha256'];rows.append(row);continue
            x,oldg,noisy,target,exposure,eyes=ev.load_sample(s,verified);del oldg,noisy
            target_srgb=ev.transform_feature(target,'hdr','srgb',1.)
            def infer(xx):return ev.infer(net,xx,{},exposure)
            def metrics(y):
                a=ev.transform_feature(y,'hdr','srgb',1.);out=[]
                for eye in range(2):
                    mse=float((y[eye].double()-target[eye].double()).square().mean())
                    v=dict(eye=eye,hdr_rmse=math.sqrt(mse),psnr=float(ev.compare_images(a[eye:eye+1],target_srgb[eye:eye+1],'psnr')),
                        ssim=float(ev.compare_images(a[eye:eye+1],target_srgb[eye:eye+1],'ssim')))
                    assert all(math.isfinite(v[k]) for k in ('hdr_rmse','psnr','ssim'));out.append(v)
                return out
            y=infer(x);row=dict(sample=s['id'],scene=s['scene'],model=name,reuse=mode,metrics=metrics(y),checkpoint_sha256=status['checkpoint_sha256'])
            if extra:
                swapped=infer(x.flip(1)).flip(0)
                row['diagnostic_swap']=dict(metrics=metrics(swapped),hdr_mean_abs_difference=float((swapped-y).abs().mean()))
                diagnostics={}
                for target_eye in (0,1):
                    source_eye=1-target_eye;zero=x.clone();zero[:,source_eye]=0
                    shifted=x.clone();shifted[:,source_eye]=torch.roll(x[:,source_eye],shifts=8,dims=-1)
                    shifted[:,source_eye,:,:,:8]=0
                    diagnostics[str(target_eye)]=dict(other_eye_zero=metrics(infer(zero))[target_eye],other_eye_shift8=metrics(infer(shifted))[target_eye])
                row['diagnostic_unmodified_target_eye']=diagnostics
            write(f,row);rows.append(row)
            write(dest/'status.json',dict(stage='testing',done=i+1,total=len(samples),unix=time.time()))
            print('TESTED',layer,mode,i+1,len(samples),flush=True)
            del x,target,target_srgb,y
    write(dest/'summary.json',dict(complete=True,checkpoint=record(cp),results={name:aggregate(rows)},
        by_eye={str(e):aggregate(rows,e) for e in (0,1)},samples=[r['sample'] for r in rows],
        by_scene={scene:aggregate([r for r in rows if r['scene']==scene]) for scene in sorted({r['scene'] for r in rows})}))
if __name__=='__main__':main(sys.argv[1],sys.argv[2])
