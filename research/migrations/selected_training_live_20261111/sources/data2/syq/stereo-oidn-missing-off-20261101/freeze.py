from pathlib import Path
import hashlib,json,time,ast
P=Path(__file__).resolve().parent
BASE=Path('/data2/syq/stereo-oidn-official-six-20260919')
def read(p):return json.loads(p.read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    return h.hexdigest()
assert not (P/'audits/frozen.json').exists()
assert read(P/'audits/workflow-tests.json')['complete']
files=set(P.glob('*.py'))
files.update([BASE/'core.py',BASE/'config/train-off.json',BASE/'audits/preprocessing.json',Path('/data2/syq/weights/oidn-2.5.1/rt_hdr_calb_cnrm.tza')])
for kind,src in read(P/'audits/origins.json').items():
    src=Path(src);out=P/kind
    assert read(out/'audits/model-tests.json')['complete'] and read(out/'audits/data-check.json')['complete']
    for f in (out/'code').rglob('*.py'):
        assert sha(f)==sha(src/'code'/f.relative_to(out/'code'));files.add(f)
    cfgpath=out/'config'/f'scf-{kind}-off.json';cfg=read(cfgpath);old=read(src/'on/config'/f'scf-{kind}-on.json')
    for k in old:
        if k not in ('name','reuse','output','source'):assert cfg[k]==old[k],k
    assert cfg['reuse']=='off' and cfg['resume_training_checkpoint'] is None and not Path(cfg['output']).exists()
    files.update(out.glob('*.py'));files.update([out/'canvas.json',cfgpath,out/'geometry-index.json'])
    idx=read(out/'geometry-index.json');assert idx['complete']
    for sid,v in idx['samples'].items():
        assert sid.endswith('reuse-off')
        r=Path(v['ready']['path']);assert sha(r)==v['ready']['sha256'];files.add(r)
        for name in read(r)['files']:files.add(r.parent/name)
    for layer in ('kitchen','oldnoise','newnoise','newpose'):
        mf=BASE/'config/test-off.json' if layer=='kitchen' else BASE/'evaluation-train-spot-20260923/off/manifest.json' if layer=='oldnoise' else BASE/'three-layer-spot-20260923/manifests'/f'{layer}-off.json'
        files.add(mf);ids={s['id'] for s in read(mf)['samples']};assert ids<=idx['samples'].keys()
        for root in (Path('/data2/syq/stereo-oidn-scf-off-20261012/evaluation/epoch-2000'),Path('/data2/syq/stereo-oidn-scf-wide-20261018/off/evaluation/epoch-2000')):
            f=root/layer/'summary.json';r=read(f);assert r['complete'] and set(r['samples'])==ids;files.add(f)
        f=Path('/data2/syq/stereo-oidn-warp-concat-20261010/evaluation')/layer/'off/summary.json';r=read(f);assert r['complete'] and set(r['samples'])==ids;files.add(f)
for rel,h in read(BASE/'plan.json')['upstream'].items():
    f=BASE/rel;assert sha(f)==h;files.add(f)
for f in files:
    if f.suffix=='.py':ast.parse(f.read_text(),filename=str(f))
hashes={str(f):sha(f) for f in sorted(files)}
for kind in ('h8','2slot'):
    for v in read(P/kind/'geometry-index.json')['samples'].values():
        r=Path(v['ready']['path'])
        for name,h in read(r)['files'].items():assert hashes[str(r.parent/name)]==h
(P/'audits/frozen.json').write_text(json.dumps(dict(complete=True,files=hashes,unix=time.time()),indent=2)+'\n')
print('FROZEN',len(files))
