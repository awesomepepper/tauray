"""Only geometry is new. Reuse approved normalized input/target caches read-only."""
from common import *
from stereo_oidn.preprocess import read_exr
import fcntl
def main():
    torch.set_num_threads(2)
    lock=(OUT/'prepare.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    training=read(BASE/'config/train-on.json')['samples']
    assert len(training)==192 and {s['scene'] for s in training}==set(base.FAMILIES)
    cfg=read('/data2/syq/stereo-oidn-pa-ablation-20261007/config/pa-v-on.json')
    for k in ('private_fallback','soft_splat','soft_relative_window','soft_depth_temperature','source_importance_bound','variant_source'):cfg.pop(k,None)
    cfg.update(name='scf-on',model_id=MODEL_ID,kind='scf',world_size=2,per_rank_pair_batch=4,
               gradient_accumulation=4,execution='two-GPU DDP; global8 pairs',output=str(OUT/'results/scf-on'),
               geometry_contract='scf-physical-center-v1',resume_training_checkpoint=None,
               source=str(OUT/'code/stereo_oidn/scf_model.py'))
    config_path=OUT/'config/scf-on.json'
    if config_path.exists():assert read(config_path)==cfg
    else:write(config_path,cfg)
    selections={'train':(BASE/'config/train-on.json',training)}
    for layer in ('kitchen','oldnoise','newnoise','newpose'):
        mf,_=cohort(layer);selections[layer]=(mf,read(mf)['samples'])
    capture_main=Path('/data2/syq/stereo-oidn-quest3-d1-training-mask-fixed-20260916/dataset/capture_manifest.json')
    records={};capture_files={};verified={};index={};manifests={}
    def capture(path):
        if str(path) not in records:
            d=read(path);records[str(path)]=d['samples'];capture_files[str(path)]=sha(path)
        return records[str(path)]
    def verify(r,parent):
        path=Path(r['path']);path=path if path.is_absolute() else parent/path
        if str(path) not in verified:assert sha(path)==r['sha256'];verified[str(path)]=r['sha256']
        return path
    for layer,(mf,samples) in selections.items():
        manifests[str(mf)]=sha(mf)
        for i,s in enumerate(samples):
            if s['id'] in index:continue
            if layer in ('newnoise','newpose'):
                root=Path('/data1/syq/stereo-oidn-trainscene-newnoise-20260917' if layer=='newnoise' else '/data2/syq/stereo-oidn-trainscene-newpose-20260917')
                cp=root/'raw'/s['capture_scene']/'stereo_oidn_capture_manifest.json'
                if s['scene'] in ('bathroom2','living-room'):
                    cp=BASE/'three-layer-spot-20260923/raw'/layer/s['capture_scene']/'stereo_oidn_capture_manifest.json'
            else:cp=capture_main
            matches=[r for r in capture(cp) if r['scene']==s['capture_scene'] and r['seed']==s['seed'] and r['reuse']=='on' and r['frame']==s['source_frame']]
            assert len(matches)==1,(layer,s['id'],len(matches))
            r=matches[0];raw=[verify(r['files'][eye]['depth'],cp.parent) for eye in ('left','right')]
            geo=verify(s['geometry_archive'],mf.parent)
            identity=dict(cameras=r['cameras'],raw_depth=[verified[str(p)] for p in raw],geometry=verified[str(geo)])
            key=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:24]
            dest=CACHE/key;done=dest/'ready.json'
            if done.exists():
                meta=read(done)
                assert meta['identity']==identity
                for f,h in meta['files'].items():assert sha(dest/f)==h
            else:
                assert shutil.disk_usage(CACHE).free>45*1024**3
                dest.mkdir(parents=True,exist_ok=True)
                depth=torch.from_numpy(np.stack([read_exr(p,1) for p in raw]))[None]
                with np.load(geo) as z:visibility=torch.from_numpy(z['target_to_source_confidence'].copy())[None]
                bundle=geometry_from_ndc_capture(depth,r['cameras'],visibility=visibility)
                hashes={}
                for scale,level in bundle.levels.items():
                    for field in ('grid','valid','center_depth','visibility'):
                        a=getattr(level,field)[0].numpy();assert np.isfinite(a).all()
                        f=dest/f'{scale}_{field}.npy';temp=f.with_suffix('.tmp')
                        with temp.open('wb') as stream:np.save(stream,a,allow_pickle=False)
                        temp.replace(f);hashes[f.name]=sha(f)
                write(done,dict(identity=identity,files=hashes,size=bundle.image_size))
            index[s['id']]=dict(key=key,capture=record(cp),source_frame=s['source_frame'],ready=record(done))
            # Publish partial index for an early train-only smoke, no formal approval yet.
            write(OUT/'geometry-index.json',dict(complete=False,samples=index))
            write(OUT/'audits/preparation-status.json',dict(layer=layer,done=i+1,total=len(samples),cached_samples=len(index),unix=time.time()))
            print('PREPARED',layer,i+1,len(samples),s['id'],key,flush=True)
    write(OUT/'geometry-index.json',dict(complete=True,samples=index,manifests=manifests,capture_files=capture_files))
    write(OUT/'audits/geometry-prepared.json',dict(complete=True,train_pairs=192,test_pairs=104,
        unique_geometries=len({r['key'] for r in index.values()}),index=record(OUT/'geometry-index.json'),verified_sources=verified,
        source_code=record(OUT/'code/stereo_oidn/scf_geometry.py')))
if __name__=='__main__':main()
