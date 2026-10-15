import sys, json, hashlib
from pathlib import Path
import numpy as np
sys.path.insert(0,'/data3/syq/stereo-oidn-prepare-gpu1-20260916/code')
from stereo_oidn.preprocess import read_raw_rgba, read_exr
root=Path('/data2/syq/stereo-oidn-quest3-d1-training-mask-fixed-20260916/dataset')
dataset=json.loads((root/'dataset_manifest.json').read_text())
capture=json.loads((root/'capture_manifest.json').read_text())
raw={s['id']:s for s in capture['samples']}
veach=json.loads(Path('/data1/syq/stereo-oidn-veach-npz-65536-20260916/selected-capture.json').read_text())
rows=[]
for scene in ['coffee-maker','veach-ajar']:
 for pose in ['p00','p08']:
  for reuse in ['on','off']:
   s=next(s for s in dataset['samples'] if s['scene']==scene and s['pose_id']==pose and s['reuse']==reuse)
   r=raw[s['id']]
   source_scene=next(x for x in (veach if scene=='veach-ajar' else capture)['scenes'] if x['name']==r['scene'])
   references=source_scene.get('references_by_frame',{}).get(str(r['frame']),source_scene['references'])
   with np.load(s['static_archive']['path'],allow_pickle=False) as z: target=z['target']
   with np.load(s['sample_archive']['path'],allow_pickle=False) as z: color=z['color'];albedo=z['albedo'];normal=z['normal']
   h,w=target.shape[-2:]
   refs=[]
   for branch in references:
    eyes=[]
    for f in branch:
     assert hashlib.sha256(Path(f['path']).read_bytes()).hexdigest()==f['sha256']
     eyes.append(read_raw_rgba(f['path'],w,h))
    refs.append(np.stack(eyes))
   expected=np.mean(np.stack(refs)[:,:,:3],axis=0).astype(np.float32)
   differences={}
   for field,data,key in [('color',color,'beauty'),('albedo',albedo,'albedo'),('normal',normal,'shading_normal')]:
    source=[]
    for eye in ['left','right']:
     f=r['files'][eye][key]
     assert hashlib.sha256(Path(f['path']).read_bytes()).hexdigest()==f['sha256']
     source.append(np.nan_to_num(read_exr(f['path'])[:3]))
    differences[field]=float(np.max(np.abs(np.stack(source)-data)))
   row={'id':s['id'],'target_max_abs_diff':float(np.max(np.abs(expected-target))),'features_max_abs_diff':differences,'target_finite':bool(np.isfinite(target).all()),'target_mean':float(target.mean()),'target_zero_fraction':float((target==0).mean()),'target_rgb_quantiles':np.quantile(target,[0,.5,.9,.99,.999,1]).tolist(),'reference_paths':[[f['path'] for f in b] for b in references]}
   rows.append(row);print(json.dumps(row),flush=True)
Path('/data2/syq/stereo-oidn-validation-diagnosis-20260916/data-check.json').write_text(json.dumps(rows,indent=2)+'\n')
