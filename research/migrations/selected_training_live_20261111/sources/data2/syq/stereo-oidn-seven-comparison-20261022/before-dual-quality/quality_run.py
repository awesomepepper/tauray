from seven_common import *
import importlib.util
spec=importlib.util.spec_from_file_location('existing_quality',old.ROOT/'quality.py')
ev=importlib.util.module_from_spec(spec);spec.loader.exec_module(ev)
@torch.inference_mode()
def main():
    setup();assert_paused();assert read(ROOT/'preflight.json')['complete']
    verified={};indices={wide:read(p)['samples'] for wide,p in (
        (True,c.OUT/'geometry-index.json'),(False,Path('/data2/syq/stereo-oidn-scf-20261008/geometry-index.json')))}
    nets={m:Denoiser(m,1760,1680) for m in METHODS}
    write(ROOT/'quality/protocol.json',dict(models={m:n.metadata for m,n in nets.items()},
        metrics='unchanged official Hable exposure1 then sRGB PSNR/SSIM; linear HDR RMSE; arithmetic per-eye means',
        manifests={layer:c.record(c.cohort(layer)[0]) for layer in ('kitchen','oldnoise','newnoise','newpose')},
        geometry='validated immutable geometry caches for quality only; online latency recomputes from current AOVs'))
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
            with np.load(s['static_archive']['path'],allow_pickle=False) as z:
                target=torch.from_numpy(z['target'].copy()).cuda().float().clamp_min(0)
            for v in a.values():assert torch.isfinite(v).all()
            geos={}
            for wide,index in indices.items():
                directory=Path(index[s['id']]['ready']['path']).parent
                levels={}
                for scale in (2,4):
                    tensors=[torch.from_numpy(np.load(directory/f'{scale}_{field}.npy').copy())[None].cuda().float()
                             for field in ('grid','valid','center_depth','visibility')]
                    levels[scale]=SCFLevel(*tensors)
                geos[wide]=SCFGeometry(levels,(1760,1680),center_size=(1760,2704 if wide else 1680))
            results={'noisy':ev.metrics(a['color'].clamp_min(0),target)}
            for method,n in nets.items():
                p=n.prepare(a,geometry=geos[n.padding>0] if n.scf else None)
                y=n.finish(n.forward(p),p);assert torch.isfinite(y).all()
                results[method]=ev.metrics(y,target);del y,p
            write(dest,dict(sample=s['id'],scene=s['scene'],pose=s['pose_id'],layer=layer,results=results))
            print('QUALITY',layer,i+1,len(samples),s['id'],flush=True);del a,target,geos
    write(ROOT/'quality/complete.json',dict(complete=True,verified=list(verified.values()),unix=time.time()))
    for n in nets.values():
        if n.native:n.native.close()
if __name__=='__main__':main()
