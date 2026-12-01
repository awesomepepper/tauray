"""Build real H geometry from recorded NDC depth, never upsample H2 maps."""
import os,sys,json,hashlib,importlib.util,concurrent.futures,time
from pathlib import Path
P=Path(__file__).resolve().parent
os.environ['NUMPY_MADVISE_HUGEPAGE']='0'
sys.path.insert(0,str(P/'code'))
from stereo_oidn.scf_geometry import geometry_from_ndc_capture
spec=importlib.util.spec_from_file_location('old_prepare','/ssd7/syq/stereo-oidn-migration/repo/research/deployments/rtx4090/data2/syq/stereo-oidn-scf-wide-20261018/prepare.py')
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
import numpy as np
import torch
from stereo_oidn.scf_geometry import geometry_from_ndc_capture
read,write,sha=old.read,old.write,old.sha
index,unique=old.records('on');out=P/'on';padding=tuple(read(P/'canvas.json')['padding_yx'])
samples={s['id']:s for mf in old.manifest_paths('on') for s in read(mf)['samples']}
def one(item):
    oldkey,v=item
    ident=dict(**v['identity'],schema='scf-wide-canvas-v2',scales=[1],padding_yx=list(padding),geometry_code=sha(P/'code/stereo_oidn/scf_geometry.py'))
    key=hashlib.sha256(json.dumps(ident,sort_keys=True).encode()).hexdigest()[:24];dest=out/'geometry'/key
    if (dest/'ready.json').exists():
        meta=read(dest/'ready.json');assert meta['identity']==ident
        for f,h in meta['files'].items():assert sha(dest/f)==h
    else:
        depth=old.raw_depth(v);s=samples[v['ids'][0]];geo=Path(s['geometry_archive']['path'])
        assert sha(geo)==s['geometry_archive']['sha256']
        with np.load(geo) as z:vis=torch.from_numpy(z['target_to_source_confidence'].copy())[None]
        g=geometry_from_ndc_capture(depth,v['identity']['cameras'],visibility=vis,canvas_padding=padding,scales=(1,))
        dest.mkdir(parents=True,exist_ok=True);hashes={}
        for k in ('grid','valid','center_depth','visibility'):
            a=getattr(g.levels[1],k)[0].numpy();assert np.isfinite(a).all()
            f=dest/f'1_{k}.npy'
            with f.with_suffix('.tmp').open('wb') as stream:np.save(stream,a,allow_pickle=False)
            f.with_suffix('.tmp').replace(f);hashes[f.name]=sha(f)
        write(dest/'ready.json',dict(identity=ident,files=hashes,size=g.image_size,center_size=g.center_size))
    return oldkey,key,dest/'ready.json'
mapping={}
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
    for oldkey,key,ready in pool.map(one,unique.items()):
        mapping[oldkey]=(key,ready);print('PREPARED',len(mapping),len(unique),flush=True)
for sid,v in index['samples'].items():
    key,ready=mapping[v['key']];v['key']=key;v['ready']=dict(path=str(ready),sha256=sha(ready),bytes=ready.stat().st_size)
write(out/'geometry-index.json',index)
write(out/'audits/geometry-prepared.json',dict(complete=True,unique=len(mapping),samples=len(index['samples']),scale=1,from_raw_depth=True,unix=time.time()))
