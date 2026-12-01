"""Freeze isolated H16 source, official protocol, geometry and input identities."""
import json,hashlib,subprocess,time
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent
R=Path('/data2/syq/code/tauray-stereo-oidn-rig-replay-data')
OLD=Path('/data3/syq/stereo-oidn-scf-h8-20261028')
BASE=Path('/data2/syq/stereo-oidn-official-six-20260919')
read=lambda p:json.loads(p.read_text())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert not (P/'audits/frozen.json').exists()
for name in ('model-tests.json','repo-model-tests.json'):
    a=read(P/'audits'/name);assert a['complete'] and a['skipped']==0 and len(a['tests'])>=6
assert read(P/'on/audits/data-check.json')['complete']
g=read(P/'on/audits/geometry-prepared.json')
assert g['complete'] and g['scale']==16 and g['from_raw_depth'] and g['unique']==124
cfg=read(P/'on/config/scf-h16-on.json');old=read(OLD/'on/config/scf-h8-on.json')
changed={'name','model_id','output','source','cut','initialization','source_scale','return_scale','source_channels','return_channels'}
assert {k:v for k,v in cfg.items() if k not in changed}=={k:v for k,v in old.items() if k not in changed}
assert cfg['resume_training_checkpoint'] is None and not Path(cfg['output']).exists()
assert Path(cfg['output']).is_relative_to(P) and Path(cfg['source']).is_relative_to(P)
for name in ('__init__.py','train.py','oidn_weights.py','scf_h16_model.py'):
    assert sha(P/'code/stereo_oidn'/name)==sha(R/'research/stereo_oidn/stereo_oidn'/name)
files=list((P/'code').rglob('*.py'))+list(P.glob('*.py'))+list((P/'on').glob('*.py'))
files += [P/'on/config/scf-h16-on.json',P/'on/geometry-index.json',P/'canvas.json',BASE/'core.py',BASE/'config/train-on.json',BASE/'audits/preprocessing.json',Path('/data2/syq/weights/oidn-2.5.1/rt_hdr_calb_cnrm.tza')]
for rel,h in read(BASE/'plan.json')['upstream'].items():
    assert sha(BASE/rel)==h;files.append(BASE/rel)
checked=set()
for v in read(P/'on/geometry-index.json')['samples'].values():
    ready=Path(v['ready']['path']);assert ready.is_relative_to(P/'on/geometry')
    if ready in checked:continue
    assert sha(ready)==v['ready']['sha256'];files.append(ready);checked.add(ready)
    meta=read(ready);assert meta['identity']['scales']==[16]
    assert meta['size']==[1760,1680] and meta['center_size']==[1760,2704]
    for f,h in meta['files'].items():
        path=ready.parent/f;assert sha(path)==h;files.append(path)
        a=np.load(path,mmap_mode='r');assert np.isfinite(a).all()
        expected=(2,110,105,2) if f=='16_grid.npy' else (2,1,110,105)
        assert a.shape==expected,(path,a.shape)
assert len(checked)==124
files=set(files)
data=dict(complete=True,files={str(f):sha(f) for f in sorted(files)},unix=time.time(),
    git_head=subprocess.check_output(['git','-C',str(R),'rev-parse','HEAD'],text=True).strip(),
    git_diff_sha256=hashlib.sha256(subprocess.check_output(['git','-C',str(R),'diff','HEAD','--binary'])).hexdigest(),
    fullframe_gpu_checks='required in workflow before approval; not yet passed',
    hyperparameters_identical_to_h8=True,initialization='fresh-official-balanced',geometry_checks=dict(scale=16,unique=124,source_shape=[110,105],center_shape=[110,169]))
(P/'audits/final-repository.patch').write_bytes(subprocess.check_output(['git','-C',str(R),'diff','HEAD','--binary']))
(P/'audits/frozen.json').write_text(json.dumps(data,indent=2)+'\n')
print('FROZEN',len(files),flush=True)
