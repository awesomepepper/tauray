from pathlib import Path
import json,hashlib,subprocess,time
P=Path(__file__).resolve().parent
R=Path('/data2/syq/code/tauray-stereo-oidn-rig-replay-data')
BASE=Path('/data2/syq/stereo-oidn-official-six-20260919')
def read(p):return json.loads(p.read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    return h.hexdigest()
assert not (P/'audits/frozen.json').exists()
for name in ('model-tests.json','repo-model-tests.json','workflow-tests.json'):assert read(P/'audits'/name)['complete']
files=list((P/'code').rglob('*.py'))+list(P.glob('*.py'))+[P/'canvas.json',BASE/'core.py',BASE/'config/train-on.json',BASE/'audits/preprocessing.json',Path('/data2/syq/weights/oidn-2.5.1/rt_hdr_calb_cnrm.tza')]
for mode in ('direct','residual'):
    out=P/mode;assert read(out/'audits/data-check.json')['complete']
    name=f'scf-h4-local-{mode}-on';cfg=read(out/'config'/f'{name}.json')
    old=read(Path('/data2/syq/stereo-oidn-scf-h4-20261020/on/config/scf-h4-on.json'))
    for key in ('epochs','global_pair_batch','gradient_accumulation','learning_rate_max','lr_warmup','seed','freeze','loss','msssim_weights','exposure','width','height','world_size'):
        assert cfg[key]==old[key],key
    assert cfg['resume_training_checkpoint'] is None and not Path(cfg['output']).exists()
    files+=list(out.glob('*.py'))+[out/'config'/f'{name}.json',out/'geometry-index.json']
    for v in read(out/'geometry-index.json')['samples'].values():
        ready=Path(v['ready']['path']);assert sha(ready)==v['ready']['sha256'];files.append(ready)
        for f,h in read(ready)['files'].items():files.append(ready.parent/f)
for rel,h in read(BASE/'plan.json')['upstream'].items():assert sha(BASE/rel)==h;files.append(BASE/rel)
for layer in ('kitchen','oldnoise','newnoise','newpose'):
    mf=BASE/'config/test-on.json' if layer=='kitchen' else BASE/'evaluation-train-spot-20260923/on/manifest.json' if layer=='oldnoise' else BASE/'three-layer-spot-20260923/manifests'/f'{layer}-on.json'
    files.append(mf)
files=set(files);hashes={str(p):sha(p) for p in sorted(files)}
for mode in ('direct','residual'):
    for v in read(P/mode/'geometry-index.json')['samples'].values():
        ready=Path(v['ready']['path'])
        for f,h in read(ready)['files'].items():assert hashes[str(ready.parent/f)]==h
for name in ('scf_h4_model.py','scf_h4_localskip_model.py'):
    assert sha(P/'code/stereo_oidn'/name)==sha(R/'research/stereo_oidn/stereo_oidn'/name)
patch=subprocess.check_output(['git','-C',str(R),'diff','HEAD','--binary'])
(P/'audits/final-repository.patch').write_bytes(patch)
(P/'audits/frozen.json').write_text(json.dumps(dict(complete=True,files=hashes,unix=time.time(),
    git_head=subprocess.check_output(['git','-C',str(R),'rev-parse','HEAD'],text=True).strip(),git_diff_sha256=hashlib.sha256(patch).hexdigest()),indent=2)+'\n')
print('FROZEN',len(files))
