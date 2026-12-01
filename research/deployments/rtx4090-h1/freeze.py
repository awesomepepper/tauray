"""Freeze code/config/input provenance before full-frame DDP smoke."""
import json,hashlib,subprocess,time
from pathlib import Path
P=Path(__file__).resolve().parent
R=Path('/ssd7/syq/stereo-oidn-migration/repo')
BASE=Path('/ssd7/syq/stereo-oidn-migration/repo/research/deployments/rtx4090/data2/syq/stereo-oidn-official-six-20260919')
read=lambda p:json.loads(p.read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    return h.hexdigest()
assert not (P/'audits/frozen.json').exists()
for name in ('model-tests.json','repo-model-tests.json','fullframe-probe.json'):
    assert read(P/'audits'/name)['complete']
assert read(P/'on/audits/data-check.json')['complete']
assert read(P/'on/audits/geometry-prepared.json')['scale']==1
cfg=read(P/'on/config/scf-h1-on.json');old=read(Path('/ssd7/syq/stereo-oidn-migration/repo/research/deployments/rtx4090/data3/syq/stereo-oidn-scf-h2-20261024/on/config/scf-h2-on.json'))
for key in ('epochs','global_pair_batch','gradient_accumulation','learning_rate_max','lr_warmup','seed','freeze','loss','msssim_weights','exposure','width','height'):
    assert cfg[key]==old[key],key
assert cfg['resume_training_checkpoint'] is None and not Path(cfg['output']).exists()
assert sha(P/'code/stereo_oidn/scf_h1_model.py')==sha(R/'research/stereo_oidn/stereo_oidn/scf_h1_model.py')
files=list((P/'code').rglob('*.py'))+list(P.glob('*.py'))+list((P/'on').glob('*.py'))
files += [P/'on/config/scf-h1-on.json',P/'on/geometry-index.json',P/'canvas.json',BASE/'core.py',BASE/'config/train-on.json',BASE/'audits/preprocessing.json',Path('/ssd7/syq/stereo-oidn-migration/repo/research/deployments/rtx4090/data2/syq/weights/oidn-2.5.1/rt_hdr_calb_cnrm.tza')]
for rel,h in read(BASE/'plan.json')['upstream'].items():
    assert sha(BASE/rel)==h;files.append(BASE/rel)
for v in read(P/'on/geometry-index.json')['samples'].values():
    ready=Path(v['ready']['path']);assert sha(ready)==v['ready']['sha256'];files.append(ready)
    for f,h in read(ready)['files'].items():
        path=ready.parent/f
        # Prepared and hashed from original depth; checked once per unique file.
        files.append(path)
files=set(files)
data=dict(complete=True,files={str(f):sha(f) for f in sorted(files)},unix=time.time(),
    git_head=subprocess.check_output(['git','-C',str(R),'rev-parse','HEAD'],text=True).strip(),
    git_diff_sha256=hashlib.sha256(subprocess.check_output(['git','-C',str(R),'diff','HEAD','--binary'])).hexdigest())
(P/'audits/final-repository.patch').write_bytes(subprocess.check_output(['git','-C',str(R),'diff','HEAD','--binary']))
(P/'audits/frozen.json').write_text(json.dumps(data,indent=2)+'\n')
print('FROZEN',len(files),flush=True)
