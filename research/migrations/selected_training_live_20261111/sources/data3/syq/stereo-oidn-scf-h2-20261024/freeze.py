"""Freeze isolated final architecture and provenance after CPU/data checks."""
import ast,hashlib,json,subprocess,time
import xml.etree.ElementTree as ET
from pathlib import Path
P=Path(__file__).resolve().parent
BASE=Path('/data2/syq/stereo-oidn-official-six-20260919')
REPO=Path('/data2/syq/code/tauray-stereo-oidn-rig-replay-data')
read=lambda p:json.loads(p.read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    return h.hexdigest()
def write(p,d):p.write_text(json.dumps(d,indent=2)+'\n')
assert not (P/'audits/frozen.json').exists()
suite=ET.parse(P/'audits/repo-tests.xml').getroot()
assert suite.findall('.//testcase') and not any(suite.findall('.//'+tag) for tag in ('failure','error','skipped'))
for name in ('model-tests.json','repo-model-tests.json'):
    d=read(P/'audits'/name);assert d['complete'] and d['skipped']==0
    assert 'central_H2_decoder_then_gather_before_native_H_upsample_and_raw_skip' in d['tests']
assert sha(P/'code/stereo_oidn/scf_h2_model.py')==sha(REPO/'research/stereo_oidn/stereo_oidn/scf_h2_model.py')
for f,h in read(P/'audits/setup.json')['parent_files'].items():assert sha(f)==h,f
files=list((P/'code').rglob('*.py'))+list(P.glob('*.py'))+[P/'PROTOCOL.txt',P/'canvas.json',P/'audits/model-tests.json',P/'audits/repo-model-tests.json',P/'audits/repo-tests.xml']
files += [BASE/'core.py',BASE/'audits/preprocessing.json',Path('/data2/syq/weights/oidn-2.5.1/rt_hdr_calb_cnrm.tza'),BASE/'evaluation-20260923/evaluate.py']
for rel,h in read(BASE/'plan.json')['upstream'].items():
    assert sha(BASE/rel)==h;files.append(BASE/rel)
geofiles={}
for mode in ('on','off'):
    out=P/mode;cfg=read(out/'config'/f'scf-h2-{mode}.json')
    parent=Path('/data2/syq/stereo-oidn-scf-h4-20261020') if mode=='on' else Path('/data2/syq/stereo-oidn-scf-h4-off-20261022')
    old=read(parent/mode/'config'/f'scf-h4-{mode}.json')
    ignore={'name','model_id','source','output'}
    assert {k:v for k,v in cfg.items() if k not in ignore}=={k:v for k,v in old.items() if k not in ignore}
    assert cfg['resume_training_checkpoint'] is None and not Path(cfg['output']).exists()
    dc=read(out/'audits/data-check.json');assert dc['complete'] and dc['train_pairs']==192 and dc['test_pairs']==104
    files += list(out.glob('*.py'))+[out/'geometry-index.json',out/'config'/f'scf-h2-{mode}.json',out/'audits/data-check.json',BASE/'config'/f'train-{mode}.json']
    for x in read(out/'geometry-index.json')['samples'].values():
        ready=Path(x['ready']['path'])
        if ready in files:continue
        assert sha(ready)==x['ready']['sha256'];files.append(ready)
        for name,h in read(ready)['files'].items():
            if name.startswith('2_'):
                q=ready.parent/name;assert sha(q)==h,(q,'geometry changed');geofiles[str(q)]=h
    # Bind the exact four eval manifests and baseline reports copied by evaluator.
    for layer in ('kitchen','oldnoise','newnoise','newpose'):
        if layer=='kitchen':mf=BASE/'config'/f'test-{mode}.json';prior=BASE/'evaluation-hdr-20260923'/mode
        elif layer=='oldnoise':prior=BASE/'evaluation-train-spot-20260923'/mode;mf=prior/'manifest.json'
        else:mf=BASE/'three-layer-spot-20260923/manifests'/f'{layer}-{mode}.json';prior=BASE/'three-layer-spot-20260923/evaluation'/layer/mode
        files += [mf,prior/'summary.json']
        expected={s['id'] for s in read(mf)['samples']}
        scf=Path('/data2/syq/stereo-oidn-scf-20261008' if mode=='on' else '/data2/syq/stereo-oidn-scf-off-20261012')
        reports=[scf/'evaluation/epoch-2000'/layer/'summary.json',Path('/data2/syq/stereo-oidn-warp-concat-20261010/evaluation')/layer/mode/'summary.json',Path('/data2/syq/stereo-oidn-scf-wide-20261018')/mode/'evaluation/epoch-2000'/layer/'summary.json']
        for report in reports:
            d=read(report);assert d['complete'] and set(d['samples'])==expected
        files += reports
write(P/'audits/h2-geometry-verified.json',dict(complete=True,files=geofiles,unix=time.time()))
files.append(P/'audits/h2-geometry-verified.json')
for f in files:
    if f.suffix=='.py':ast.parse(f.read_text(),str(f))
write(P/'audits/frozen.json',dict(complete=True,files={str(f):sha(f) for f in files},
    architecture='scf-h2-parallel-return-v1',source_channels=32,return_channels=64,
    return_after='central dec_conv2b + ReLU',fullframe_gpu_smoke_pending=True,
    hyperparameters_match_H4=True,unix=time.time()))
(P/'audits/repository-final.patch').write_bytes(subprocess.check_output(['git','-C',str(REPO),'diff','HEAD','--binary']))
write(P/'audits/repository-final.json',dict(head=subprocess.check_output(['git','-C',str(REPO),'rev-parse','HEAD'],text=True).strip(),
    patch_sha256=sha(P/'audits/repository-final.patch'),new_model_source_sha256=sha(P/'code/stereo_oidn/scf_h2_model.py')))
print('FROZEN',len(set(files)),'files;',len(geofiles),'H2 geometry arrays verified')
