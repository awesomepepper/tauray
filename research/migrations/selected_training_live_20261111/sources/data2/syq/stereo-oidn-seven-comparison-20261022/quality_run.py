from seven_common import *
import importlib.util,argparse
spec=importlib.util.spec_from_file_location('existing_quality',old.ROOT/'quality.py')
ev=importlib.util.module_from_spec(spec);spec.loader.exec_module(ev)
@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--shard',type=int,choices=(0,1),required=True)
    shard=parser.parse_args().shard
    plan=read(ROOT/'quality/dual-plan.json');assigned=plan['shards'][str(shard)]
    selected={(r['layer'],r['index']):r['sample'] for r in assigned}
    assert len(selected)==len(assigned)
    assert os.environ['CUDA_VISIBLE_DEVICES']==plan['gpus'][shard]
    setup();assert_paused();assert read(ROOT/'preflight.json')['complete']
    actual_gpu='GPU-'+str(torch.cuda.get_device_properties(0).uuid).removeprefix('GPU-')
    assert actual_gpu==plan['gpus'][shard],(actual_gpu,plan['gpus'][shard])
    done=0
    write(ROOT/f'quality/shards/{shard}-status.json',dict(stage='loading',pid=os.getpid(),gpu=actual_gpu,total=len(assigned),completed=0,unix=time.time()))
    verified={};indices={wide:read(p)['samples'] for wide,p in (
        (True,c.OUT/'geometry-index.json'),(False,Path('/data2/syq/stereo-oidn-scf-20261008/geometry-index.json')))}
    nets={m:Denoiser(m,1760,1680) for m in METHODS}
    write(ROOT/f'quality/shards/{shard}-protocol.json',dict(shard=shard,gpu=actual_gpu,pid=os.getpid(),source_sha256=sha(__file__),models={m:n.metadata for m,n in nets.items()},
        metrics='unchanged official Hable exposure1 then sRGB PSNR/SSIM; linear HDR RMSE; arithmetic per-eye means',
        manifests={layer:c.record(c.cohort(layer)[0]) for layer in ('kitchen','oldnoise','newnoise','newpose')},
        geometry='validated immutable geometry caches for quality only; online latency recomputes from current AOVs'))
    for layer in ('kitchen','oldnoise','newnoise','newpose'):
        mf,_=c.cohort(layer);samples=read(mf)['samples']
        for i,s in enumerate(samples):
            if (layer,i) not in selected:continue
            assert selected[(layer,i)]==s['id']
            dest=ROOT/'quality'/layer/f'{i:03d}.json'
            if dest.exists():
                assert read(dest)['sample']==s['id'];done+=1;continue
            write(ROOT/f'quality/shards/{shard}-status.json',dict(stage='evaluating',pid=os.getpid(),gpu=actual_gpu,total=len(assigned),completed=done,current=s['id'],unix=time.time()))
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
            done+=1
            print('QUALITY',shard,done,len(assigned),layer,i+1,len(samples),s['id'],flush=True);del a,target,geos
    assert done==len(assigned)
    for n in nets.values():
        if n.native:n.native.close()
    torch.cuda.synchronize()
    write(ROOT/f'quality/shards/{shard}-complete.json',dict(complete=True,shard=shard,gpu=actual_gpu,completed=done,assigned=assigned,verified=list(verified.values()),unix=time.time()))
    write(ROOT/f'quality/shards/{shard}-status.json',dict(stage='complete',pid=os.getpid(),gpu=actual_gpu,total=len(assigned),completed=done,unix=time.time()))
if __name__=='__main__':main()
