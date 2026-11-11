"""Fresh evaluation on all 104 established pairs; no model selection."""
from suite_common import *
import importlib.util,math
spec=importlib.util.spec_from_file_location('metrics_existing',c.BASE/'evaluation-20260923/evaluate.py')
ev=importlib.util.module_from_spec(spec);spec.loader.exec_module(ev)
def metrics(y,t):
    a=ev.transform_feature(y,'hdr','srgb',1.);b=ev.transform_feature(t,'hdr','srgb',1.)
    rows=[]
    for eye in range(2):
        d=dict(eye=eye,hdr_rmse=float((y[eye].double()-t[eye].double()).square().mean().sqrt()),
            psnr=float(ev.compare_images(a[eye:eye+1],b[eye:eye+1],'psnr')),
            ssim=float(ev.compare_images(a[eye:eye+1],b[eye:eye+1],'ssim')))
        assert all(math.isfinite(d[k]) for k in ('hdr_rmse','psnr','ssim'));rows.append(d)
    return rows
@torch.inference_mode()
def main():
    setup();assert_paused();verified={};index=read(c.OUT/'geometry-index.json')['samples']
    nets={m:Denoiser(m,1760,1680) for m in METHODS}
    write(ROOT/'quality/protocol.json',dict(models={m:n.metadata for m,n in nets.items()},
        metrics='unmodified upstream Hable display exposure1 -> sRGB PSNR/SSIM; linear HDR RMSE; arithmetic eye-image means',
        input='same immutable NPZ RGB/albedo/normal per sample, no resampling',
        scf_geometry='validated existing geometry, excluded from quality timing; live latency recomputes geometry',
        manifests={layer:c.record(c.cohort(layer)[0]) for layer in ('kitchen','oldnoise','newnoise','newpose')},
        geometry_index=c.record(c.OUT/'geometry-index.json'),quality_only=True,source=sha(__file__)))
    for layer in ('kitchen','oldnoise','newnoise','newpose'):
        mf,_=c.cohort(layer);samples=read(mf)['samples']
        for i,s in enumerate(samples):
            dest=ROOT/'quality'/layer/f'{i:03d}.json'
            if dest.exists():assert read(dest)['sample']==s['id'];continue
            for key in ('sample_archive','static_archive'):
                r=s[key]
                if r['path'] not in verified:
                    assert sha(r['path'])==r['sha256'];verified[r['path']]=r
            with np.load(s['sample_archive']['path'],allow_pickle=False) as z:
                a={k:torch.from_numpy(z[k].copy()).cuda().float() for k in ('color','albedo','normal')}
            with np.load(s['static_archive']['path'],allow_pickle=False) as z:t=torch.from_numpy(z['target'].copy()).cuda().float().clamp_min(0)
            for v in a.values():assert torch.isfinite(v).all()
            g={k:v[None].cuda().float() for k,v in c.load_geometry(s,index).items()}
            geo=c.geometry_bundle(g,(1760,1680));results={'noisy':metrics(a['color'].clamp_min(0),t)}
            for m,n in nets.items():
                prepared=n.prepare(a,geometry=geo);y=n.finish(n.forward(prepared),prepared)
                assert torch.isfinite(y).all();results[m]=metrics(y,t);del y,prepared
            write(dest,dict(sample=s['id'],scene=s['scene'],pose=s['pose_id'],layer=layer,results=results))
            print('QUALITY',layer,i+1,len(samples),s['id'],flush=True)
            del a,t,g,geo
    write(ROOT/'quality/complete.json',dict(complete=True,verified=list(verified.values()),unix=time.time()))
    for n in nets.values():
        if n.native:n.native.close()
if __name__=='__main__':main()
