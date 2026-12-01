"""Automatic epoch-2000 comparison, four immutable cohorts; no model selection."""
from common import *
import statistics
from dataset import transform_feature
from image import compare_images

def load_sample(s):
    # Same official preprocessing as the migrated evaluation-20260923/evaluate.py.
    for key in ('sample_archive','static_archive','geometry_archive'):
        r=s[key];assert sha(r['path'])==r['sha256'],r['path']
    with np.load(s['sample_archive']['path'],allow_pickle=False) as z:
        color=z['color'];alb=z['albedo'];nrm=z['normal']
    with np.load(s['static_archive']['path'],allow_pickle=False) as z:target=z['target']
    assert all(np.isfinite(a).all() for a in (color,alb,nrm,target))
    exposure,eyes=base.pair_exposure(color)
    noisy=torch.from_numpy(np.maximum(color,0)).cuda().float();target=torch.from_numpy(np.maximum(target,0)).cuda().float()
    x=torch.cat([base.PUTransferFunction().forward(noisy*exposure),torch.from_numpy(np.clip(alb,0,1)).cuda().float(),torch.from_numpy(np.clip(nrm,-1,1)*.5+.5).cuda().float()],1).unsqueeze(0).half()
    assert x.shape==(1,2,9,1760,1680)
    return x,noisy,target,exposure,eyes

def metrics(y,target):
    a=transform_feature(y,'hdr','srgb',1.);b=transform_feature(target,'hdr','srgb',1.)
    rows=[]
    for eye in range(2):
        v=dict(eye=eye,hdr_rmse=float((y[eye].double()-target[eye].double()).square().mean().sqrt()),srgb_psnr=float(compare_images(a[eye:eye+1],b[eye:eye+1],'psnr')),srgb_ssim=float(compare_images(a[eye:eye+1],b[eye:eye+1],'ssim')))
        assert all(math.isfinite(v[k]) for k in ('hdr_rmse','srgb_psnr','srgb_ssim'));rows.append(v)
    return rows

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--smoke',action='store_true');args=ap.parse_args()
    torch.set_num_threads(4);torch.cuda.set_device(0);torch.backends.cudnn.benchmark=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    source_audit()
    result=RUN/('smoke' if args.smoke else 'results');status=read(result/'status.json')
    assert status['stage']=='complete' and (args.smoke or status['epoch']==2000)
    cp=Path(status['checkpoint']);assert sha(cp)==status['checkpoint_sha256']
    state=torch.load(cp,map_location='cpu',weights_only=True)
    assert state['smoke']==args.smoke and state['config']['model_id']==MODEL_ID
    new=Pair();new.load_state_dict(state['model_state'],strict=True)
    assert state_hash(new)==state['model_sha256']
    nets={'h8-local-direct':Pair(baseline=True).cuda().half().eval(),'kernel5':new.cuda().half().eval()}
    index=read(PARENT/'geometry-index.json')['samples']
    dest=RUN/('eval-smoke' if args.smoke else 'evaluation/epoch-2000');dest.mkdir(parents=True,exist_ok=True)
    layers=['train-smoke'] if args.smoke else ['kitchen','oldnoise','newnoise','newpose']
    protocol=dict(checkpoint=record(cp),parent=record(CHECKPOINT),cohort_sizes={'kitchen':32,'oldnoise':24,'newnoise':24,'newpose':24},metrics='linear HDR RMSE; official Hable display exposure1 then sRGB PSNR/SSIM; mean over eyes',exposure='noisy-only geometric-mean official pair autoexposure',precision='FP16 convolutions and inputs; FP32 geometry/softmax/filter/inverse PU',real_renderer_frame_latency='not measured',no_checkpoint_selection=True)
    if (dest/'protocol.json').exists():assert read(dest/'protocol.json')==protocol
    else:write(dest/'protocol.json',protocol)
    summaries={}
    with torch.inference_mode():
        for layer in layers:
            samples=read(base.ROOT/'config/train-on.json')['samples'][:1] if args.smoke else read(cohort(layer)[0])['samples']
            rows=[]
            for i,s in enumerate(samples):
                path=dest/layer/f'{i:03d}.json'
                if path.exists():
                    row=read(path);assert row['sample']==s['id'] and row['checkpoint_sha256']==status['checkpoint_sha256'];rows.append(row);continue
                x,noisy,target,exposure,eyes=load_sample(s)
                g={k:v[None].cuda().float() for k,v in load_geometry(s,index).items()}
                values={'noisy':metrics(noisy,target)}
                for name,net in nets.items():
                    with torch.autocast('cuda',dtype=torch.float16):y=net(x,g)
                    y=base.PUTransferFunction().inverse(y[0].float().clamp(min=0))/exposure
                    assert torch.isfinite(y).all()
                    values[name]=metrics(y,target)
                row=dict(sample=s['id'],scene=s['scene'],checkpoint_sha256=status['checkpoint_sha256'],exposure=exposure,eye_exposures=eyes,metrics=values)
                write(path,row);rows.append(row)
                print('EVALUATED',layer,i+1,len(samples),flush=True)
                del x,noisy,target,g,y
            summaries[layer]={name:{metric:statistics.mean(v[metric] for row in rows for v in row['metrics'][name]) for metric in ('hdr_rmse','srgb_psnr','srgb_ssim')} for name in ('noisy','h8-local-direct','kernel5')}
            write(dest/layer/'summary.json',dict(complete=True,pairs=len(samples),samples=[s['id'] for s in samples],results=summaries[layer]))
    write(dest/'summary.json',dict(complete=True,results=summaries,protocol=protocol))
if __name__=='__main__':main()
