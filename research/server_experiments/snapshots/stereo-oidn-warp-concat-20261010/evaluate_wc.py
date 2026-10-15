from common import *
import importlib.util,statistics
spec=importlib.util.spec_from_file_location('wc_previous_evaluation',BASE/'evaluation-20260923/evaluate.py')
ev=importlib.util.module_from_spec(spec);spec.loader.exec_module(ev)

def aggregate(rows):
    vals=[v for r in rows for v in r['metrics']]
    return dict(hdr_rmse=statistics.mean(v['hdr_rmse'] for v in vals),psnr=statistics.mean(v['psnr'] for v in vals),
                ssim=statistics.mean(v['ssim'] for v in vals),pairs=len(rows),eye_images=len(vals))

def main(layer,mode):
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=True
    smoke=layer=='smoke';name='wc-'+mode
    if not smoke:audit()
    status=read(OUT/('smoke' if smoke else 'results')/name/'status.json')
    cp=Path(status['checkpoint']);assert sha(cp)==status['checkpoint_sha256']
    saved=torch.load(cp,map_location='cpu',weights_only=True)
    assert saved['smoke']==smoke and saved['config']['reuse']==mode and saved['config']['model_id']==MODEL_ID
    if not smoke:assert saved['epoch']==2000 and status['stage']=='complete'
    net=Pair();net.load_state_dict(saved['model_state'],strict=True);assert state_hash(net)==saved['model_sha256']
    net=net.cuda().half().eval();mf,prior=cohort('oldnoise' if smoke else layer,mode)
    samples=read(mf)['samples'];samples=samples[:1] if smoke else samples
    dest=OUT/('eval-smoke' if smoke else 'evaluation')/layer/mode;dest.mkdir(parents=True,exist_ok=True)
    index=read(OUT/'geometry-index.json')['samples'];verified={};rows=[];seen_scenes=set()
    protocol=dict(checkpoint=record(cp),manifest=record(mf),geometry_index=record(OUT/'geometry-index.json'),
        exposure='noisy-only shared geometric mean',metrics='official Hable exposure1+sRGB PSNR/SSIM; mean per-eye linear HDR RMSE',
        mode=mode,model_id=MODEL_ID,python=sys.executable,gpu=os.environ['CUDA_VISIBLE_DEVICES'],timing='not a controlled performance benchmark')
    if (dest/'protocol.json').exists():assert read(dest/'protocol.json')['checkpoint']==protocol['checkpoint']
    write(dest/'protocol.json',protocol)
    with torch.inference_mode():
        for i,s in enumerate(samples):
            extra=layer=='oldnoise' and s['scene'] not in seen_scenes;seen_scenes.add(s['scene'])
            path=dest/'samples'/f'{i:03d}.json'
            if path.exists():
                old=read(path);assert old['sample']==s['id'] and old['checkpoint_sha256']==status['checkpoint_sha256'];rows.append(old);continue
            x,oldg,noisy,target,exposure,eyes=ev.load_sample(s,verified);del oldg,noisy
            g={k:v[None].cuda().float() for k,v in load_geometry(s,index).items()}
            target_srgb=ev.transform_feature(target,'hdr','srgb',1.)
            def run(gg):
                y=ev.infer(net,x,gg,exposure);a=ev.transform_feature(y,'hdr','srgb',1.);values=[]
                for eye in range(2):
                    mse=float((y[eye].double()-target[eye].double()).square().mean())
                    v=dict(eye=eye,hdr_mse=mse,hdr_rmse=math.sqrt(mse),
                        psnr=float(ev.compare_images(a[eye:eye+1],target_srgb[eye:eye+1],'psnr')),
                        ssim=float(ev.compare_images(a[eye:eye+1],target_srgb[eye:eye+1],'ssim')))
                    assert all(math.isfinite(v[k]) for k in ('hdr_rmse','psnr','ssim'));values.append(v)
                return values
            values=run(g);row=dict(sample=s['id'],scene=s['scene'],model=name,metrics=values,checkpoint_sha256=status['checkpoint_sha256'])
            if extra:
                zero=dict(grid=g['grid'],mask=torch.zeros_like(g['mask']))
                shifted=dict(grid=g['grid'].clone(),mask=g['mask'].clone());shifted['grid'][...,0]+=16/x.shape[-1]
                inside=(shifted['grid'].abs()<=1).all(-1).unsqueeze(2);shifted['mask']*=inside
                row['diagnostic_source_zero']=run(zero);row['diagnostic_source_shift_8px']=run(shifted)
            write(path,row);rows.append(row)
            write(dest/'status.json',dict(stage='testing',done=i+1,total=len(samples),unix=time.time()))
            print('TESTED',layer,mode,i+1,len(samples),flush=True)
            del x,target,target_srgb,g
    write(dest/'summary.json',dict(complete=True,checkpoint=record(cp),results={name:aggregate(rows)},
        by_scene={scene:aggregate([r for r in rows if r['scene']==scene]) for scene in sorted({r['scene'] for r in rows})},samples=[r['sample'] for r in rows]))

if __name__=='__main__':main(sys.argv[1],sys.argv[2])
