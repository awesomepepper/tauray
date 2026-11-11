"""Independently check image tiles against stored raw error arrays."""
from pathlib import Path
import json,sys
import numpy as np
from PIL import Image
P=Path(__file__).resolve().parent
OLD=Path('/data3/syq/stereo-oidn-error-maps-20261018/scf-h4-trained-20261026')
sys.path.insert(0,str(OLD));from export import palette
read=lambda p:json.loads(Path(p).read_text())
r=read(P/'local-results.json');arrays={}
for s,v in r['sources'].items():
    arrays[s]={}
    for k in ('mono','h4','h8','h16'):
        a=np.load(v['baselines'][k]['path'],mmap_mode='r');arrays[s][k]=a[1] if k=='mono' else a
    arrays[s]['local']=np.load(v['local']['path'],mmap_mode='r')
def heat(a):return Image.fromarray(palette()[(np.clip(a/.1,0,1)*255).astype(np.uint8)])
def diff(a):
    v=np.clip(a/.02,-1,1);rgb=np.ones((*v.shape,3),np.float32)
    rgb[...,0]-=np.maximum(-v,0)*.85;rgb[...,1]-=np.abs(v)*.75;rgb[...,2]-=np.maximum(v,0)*.85
    return Image.fromarray((rgb*255).astype(np.uint8))
tiles=0
groups=[(f'historical-{i*5+1:02d}-{i*5+5:02d}.png',r['historical30']['regions'][i*5:i*5+5]) for i in range(6)]
groups += [(f'h8-regression-{i*5+1:02d}-{i*5+5:02d}.png',r['h8_regression30']['regions'][i*5:i*5+5]) for i in range(6)]
groups.append(('kitchen-AF.png',r['kitchen_AF']))
for name,rows in groups:
    im=Image.open(P/name)
    for i,row in enumerate(rows):
        x,y,x1,y1=row['box'];eye=row['eye'];e=0 if eye=='left' else 1;s=row['scene'];a=arrays[s]
        layer='kitchen' if s=='kitchen' else 'newnoise'
        ref=Image.open(OLD.parent/'on'/layer/s/f'{eye}-reference.png').crop(row['box'])
        expected=[ref]+[heat(a[k][e,y:y1,x:x1]) for k in ('mono','h4','h8','h16','local')]+[diff(a['local'][e,y:y1,x:x1]-a['h16'][e,y:y1,x:x1])]
        yy=128+390*i
        for j,t in enumerate(expected):
            assert np.array_equal(np.asarray(t.resize((320,320),Image.Resampling.NEAREST)),np.asarray(im.crop((j*320,yy,(j+1)*320,yy+320)))),(name,i,j)
            tiles+=1
delta=[]
for s in arrays:
    row=read(P/'local'/s/'sample.json');prior=read(row['prior_evaluation'])
    for m,old in zip(row['metrics'],prior['metrics']):delta.append(abs(m['psnr']-old['psnr']))
out=dict(complete=True,pixel_exact_tiles=tiles,max_psnr_difference_from_final_eval=max(delta),gpu_used=False)
(P/'validation.json').write_text(json.dumps(out,indent=2)+'\n');print(out)
