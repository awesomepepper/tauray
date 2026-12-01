"""Check fixed WideCanvas against H8 training rays without clipping or GT."""
from pathlib import Path
import sys,importlib.util,json,concurrent.futures
P=Path(__file__).resolve().parent;sys.path.insert(0,str(P/'code'))
from stereo_oidn.scf_geometry import geometry_from_ndc_capture
spec=importlib.util.spec_from_file_location('raw_prepare','/data2/syq/stereo-oidn-scf-wide-20261018/prepare.py')
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
read=old.read;index,unique=old.records('on')
ids={s['id'] for s in read(old.BASE/'config/train-on.json')['samples']}
selected=[v for v in unique.values() if ids.intersection(v['ids'])]
padding=tuple(read(P/'canvas.json')['padding_yx'])
def one(v):
    g=geometry_from_ndc_capture(old.raw_depth(v),v['identity']['cameras'],canvas_padding=padding,clip_to_canvas=False,scales=(8,))
    level=g.levels[8];xy=level.grid[level.valid[:,:,0]>0]
    return dict(sample=v['ids'][0],valid_sources=len(xy),outside=int((xy.abs()>1).any(-1).sum()),max_abs_xy=xy.abs().amax(0).tolist())
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
    rows=[]
    for row in pool.map(one,selected):rows.append(row)
r=dict(complete=True,training_only=True,scales=[8],padding_yx=padding,unique=len(rows),outside=sum(v['outside'] for v in rows),rows=rows)
old.write(P/'audits/h8-bounds.json',r)
assert r['outside']==0,'H8 training rays exceed fixed canvas; inspect before training'
print('H8_CANVAS_PASS',r['unique'],'training geometries, outside',r['outside'],flush=True)
