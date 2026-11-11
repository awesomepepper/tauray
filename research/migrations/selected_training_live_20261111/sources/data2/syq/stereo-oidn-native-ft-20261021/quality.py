from native_ft_common import *
import importlib.util,time
spec=importlib.util.spec_from_file_location('previous_quality',PRIOR/'quality.py')
ev=importlib.util.module_from_spec(spec);spec.loader.exec_module(ev)
@torch.inference_mode()
def main():
    setup();assert_paused();verified={}
    net=NativeFT(1760,1680)
    write(ROOT/'quality/protocol.json',dict(backend=net.metadata,previous_protocol=old.c.record(PRIOR/'quality/protocol.json'),
        metrics_source=old.c.record(PRIOR/'quality.py'),only_new_method=True,quality_only=True))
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
            net.prepare(a);y=net.forward();assert torch.isfinite(y).all()
            results={'mono-ft-native':ev.metrics(y,t)}
            write(dest,dict(sample=s['id'],scene=s['scene'],pose=s['pose_id'],layer=layer,results=results))
            print('QUALITY',layer,i+1,len(samples),s['id'],flush=True)
            del a,t,y
    net.close();write(ROOT/'quality/complete.json',dict(complete=True,verified=list(verified.values()),unix=time.time()))
if __name__=='__main__':main()
