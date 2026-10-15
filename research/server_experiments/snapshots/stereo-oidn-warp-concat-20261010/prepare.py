from common import *
from stereo_oidn.preprocess import read_exr
import fcntl

def main():
    torch.set_num_threads(4)
    lock=(OUT/'prepare.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    records={};verified={};index={};manifests={};geometries={}
    capture_main=Path('/data2/syq/stereo-oidn-quest3-d1-training-mask-fixed-20260916/dataset/capture_manifest.json')
    selections=[]
    for mode in ('on','off'):
        selections.append(('train',mode,BASE/f'config/train-{mode}.json'))
        selections.extend((layer,mode,cohort(layer,mode)[0]) for layer in ('kitchen','oldnoise','newnoise','newpose'))
    for layer,mode,mf in selections:
        samples=read(mf)['samples'];manifests[str(mf)]=sha(mf)
        if layer=='train':assert len(samples)==192 and {s['scene'] for s in samples}==set(base.FAMILIES)
        for i,s in enumerate(samples):
            if s['id'] in index:continue
            if layer in ('newnoise','newpose'):
                root=Path('/data1/syq/stereo-oidn-trainscene-newnoise-20260917' if layer=='newnoise' else '/data2/syq/stereo-oidn-trainscene-newpose-20260917')
                cp=root/'raw'/s['capture_scene']/'stereo_oidn_capture_manifest.json'
                if s['scene'] in ('bathroom2','living-room'):
                    cp=BASE/'three-layer-spot-20260923/raw'/layer/s['capture_scene']/'stereo_oidn_capture_manifest.json'
            else:cp=capture_main
            if str(cp) not in records:records[str(cp)]=read(cp)['samples']
            matches=[r for r in records[str(cp)] if r['scene']==s['capture_scene'] and r['seed']==s['seed'] and r['reuse']==mode and r['frame']==s['source_frame']]
            assert len(matches)==1,(layer,mode,s['id'],len(matches))
            r=matches[0];paths=[]
            for eye in ('left','right'):
                rec=r['files'][eye]['depth'];p=Path(rec['path']);p=p if p.is_absolute() else cp.parent/p
                if str(p) not in verified:assert sha(p)==rec['sha256'];verified[str(p)]=rec['sha256']
                paths.append(p)
            identity=dict(cameras=r['cameras'],depth_sha=[verified[str(p)] for p in paths],schema=GEOMETRY_SCHEMA,rtol=.02,atol=.0001)
            key=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:24]
            dest=CACHE/key;done=dest/'ready.json'
            if key not in geometries:
                if done.exists():
                    meta=read(done);assert meta['identity']==identity
                    for f,h in meta['files'].items():assert sha(dest/f)==h
                else:
                    assert shutil.disk_usage(CACHE).free>45*1024**3
                    dest.mkdir(parents=True,exist_ok=True)
                    depth=torch.from_numpy(np.stack([read_exr(p,1) for p in paths]))
                    geo=direct_geometry(depth,r['cameras']);hashes={}
                    for field,a in geo.items():
                        array=a.numpy();assert np.isfinite(array).all()
                        path=dest/(field+'.npy');tmp=path.with_suffix('.tmp')
                        with tmp.open('wb') as stream:np.save(stream,array,allow_pickle=False)
                        tmp.replace(path);hashes[path.name]=sha(path)
                    meta=dict(identity=identity,files=hashes,coverage=[float(a.mean()) for a in geo['mask']],size=list(depth.shape[-2:]))
                    write(done,meta)
                geometries[key]=meta
            index[s['id']]=dict(key=key,capture=record(cp),ready=record(done),scene=s['scene'],reuse=mode)
            write(OUT/'geometry-index.json',dict(complete=False,samples=index))
            write(OUT/'audits/preparation-status.json',dict(layer=layer,reuse=mode,done=i+1,total=len(samples),unique=len(geometries),unix=time.time()))
            print('PREPARED',layer,mode,i+1,len(samples),geometries[key]['coverage'],flush=True)
    write(OUT/'geometry-index.json',dict(complete=True,samples=index,manifests=manifests))
    write(OUT/'audits/geometry-prepared.json',dict(complete=True,unique=len(geometries),verified_raw_depth=verified,
        index=record(OUT/'geometry-index.json'),coverage={k:v['coverage'] for k,v in geometries.items()},
        schema=GEOMETRY_SCHEMA,reference_rgb_used=False,relative_depth_tolerance=.02,absolute_depth_tolerance=.0001))

if __name__=='__main__':main()
