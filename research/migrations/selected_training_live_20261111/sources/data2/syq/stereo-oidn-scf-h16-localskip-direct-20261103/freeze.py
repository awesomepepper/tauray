"""Verify fixed data/geometry, official source and unchanged training protocol."""
import json,hashlib,subprocess,time
from pathlib import Path
P=Path(__file__).resolve().parent
R=Path('/data2/syq/code/tauray-stereo-oidn-rig-replay-data')
OLD=Path('/data2/syq/stereo-oidn-scf-h16-20261102')
BASE=Path('/data2/syq/stereo-oidn-official-six-20260919')
read=lambda p:json.loads(p.read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    return h.hexdigest()
assert not (P/'audits/frozen.json').exists()
for name in ('model-tests.json','repo-model-tests.json','baseline-tests.json'):
    a=read(P/'audits'/name);assert a['complete'] and a['skipped']==0
assert read(P/'on/audits/data-check.json')['complete']
assert read(P/'audits/local-report-selftest.json')['complete']
cfg=read(P/'on/config/scf-h16-local-direct-on.json');old=read(OLD/'on/config/scf-h16-on.json')
changed={'name','model_id','output','source','cut','local_fusion','initialization'}
assert {k:v for k,v in cfg.items() if k not in changed}=={k:v for k,v in old.items() if k not in changed}
assert cfg['resume_training_checkpoint'] is None and not Path(cfg['output']).exists()
assert Path(cfg['output']).is_relative_to(P) and Path(cfg['source']).is_relative_to(P)
for name in ('__init__.py','train.py','oidn_weights.py','scf_h16_model.py','scf_h16_localskip_model.py'):
    assert sha(P/'code/stereo_oidn'/name)==sha(R/'research/stereo_oidn/stereo_oidn'/name)
files=list((P/'code').rglob('*.py'))+list(P.glob('*.py'))+list((P/'on').glob('*.py'))
files+=list((P/'local-test').glob('*.py'))
files += [P/'on/config/scf-h16-local-direct-on.json',P/'on/geometry-index.json',P/'canvas.json',BASE/'core.py',BASE/'config/train-on.json',BASE/'audits/preprocessing.json',Path('/data2/syq/weights/oidn-2.5.1/rt_hdr_calb_cnrm.tza')]
for rel,h in read(BASE/'plan.json')['upstream'].items():
    assert sha(BASE/rel)==h;files.append(BASE/rel)
assert sha(P/'on/geometry-index.json')==sha(OLD/'on/geometry-index.json')
checked={}
for v in read(P/'on/geometry-index.json')['samples'].values():
    ready=Path(v['ready']['path']);assert ready.is_relative_to(OLD/'on/geometry')
    if ready in checked:continue
    assert sha(ready)==v['ready']['sha256'];files.append(ready);checked[ready]=True
    for f,h in read(ready)['files'].items():
        path=ready.parent/f;assert sha(path)==h;files.append(path)
for layer in ('kitchen','oldnoise','newnoise','newpose'):
    h8=OLD/'on/evaluation/epoch-2000'/layer/'summary.json'
    assert read(h8)['complete'];files.append(h8)
(P/'on/audits/geometry-reused.json').write_text(json.dumps(dict(complete=True,scale=16,unique=len(checked),source=str(OLD/'on/geometry'),all_hashes_verified=True),indent=2)+'\n')
files=set(files)
data=dict(complete=True,files={str(f):sha(f) for f in sorted(files)},unix=time.time(),
    git_head=subprocess.check_output(['git','-C',str(R),'rev-parse','HEAD'],text=True).strip(),
    git_diff_sha256=hashlib.sha256(subprocess.check_output(['git','-C',str(R),'diff','HEAD','--binary'])).hexdigest(),
    fullframe_gpu_checks='required in workflow before approval; not yet passed',
    hyperparameters_identical_to_h16=True,initialization='fresh-official-balanced')
(P/'audits/final-repository.patch').write_bytes(subprocess.check_output(['git','-C',str(R),'diff','HEAD','--binary']))
(P/'audits/frozen.json').write_text(json.dumps(data,indent=2)+'\n')
print('FROZEN',len(files),flush=True)
