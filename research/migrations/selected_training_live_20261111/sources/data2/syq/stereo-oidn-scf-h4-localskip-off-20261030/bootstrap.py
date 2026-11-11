"""Create isolated reuse-off experiments without modifying reuse-on artifacts."""
from pathlib import Path
import shutil,json,ast,hashlib
P=Path(__file__).resolve().parent
SRC=Path('/data2/syq/stereo-oidn-scf-h4-localskip-20261028')
OFF=Path('/data2/syq/stereo-oidn-scf-h4-off-20261022/off')
assert not (P/'code').exists()
for name in ('audits','logs','tmp'):(P/name).mkdir(exist_ok=True)
shutil.copytree(SRC/'code',P/'code',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
for name in ('canvas.json','test_model.py','check_workflow.py'):
    shutil.copy2(SRC/name,P/name)
def off(s):
    return s.replace('-on','-off').replace("'on'","'off'").replace('/on/','/off/').replace("/on'","/off'").replace("'on/","'off/").replace('| on |','| off |')
for variant in ('direct','residual'):
    out=P/variant;name=f'scf-h4-local-{variant}-off'
    for d in ('audits','logs','tmp','cache','config'):(out/d).mkdir(parents=True,exist_ok=True)
    for script in ('common.py','train.py','check_data.py','evaluate.py'):
        s=off((SRC/variant/script).read_text())
        if script=='evaluate.py':
            s=s.replace('/data2/syq/stereo-oidn-scf-20261008','/data2/syq/stereo-oidn-scf-off-20261012')
            needle="        lines += [title,"
            insert="        h4=read(Path('/data2/syq/stereo-oidn-scf-h4-off-20261022/off/evaluation/epoch-2000')/layer/'summary.json')\n        assert h4['complete'] and set(h4['samples'])==set(new['samples'])\n        merged.update(h4['results'])\n"
            assert needle in s;s=s.replace(needle,insert+needle)
            s=s.replace("('scf-wide-off','SCF-WideCanvas H4→H2'),", "('scf-wide-off','SCF-WideCanvas H4→H2'),('scf-h4-off','SCF H4→H4 WideCanvas'),")
        ast.parse(s);(out/script).write_text(s)
    shutil.copy2(OFF/'geometry-index.json',out/'geometry-index.json')
    cfg=json.loads((SRC/variant/'config'/f'scf-h4-local-{variant}-on.json').read_text())
    cfg.update(name=name,reuse='off',output=str(out/'results'/name),source=str(P/'code/stereo_oidn/scf_h4_localskip_model.py'))
    assert cfg['resume_training_checkpoint'] is None
    (out/'config'/f'{name}.json').write_text(json.dumps(cfg,indent=2)+'\n')
s=(SRC/'workflow.py').read_text().replace("SESSION='scf-h4-localskip-after-h8'","SESSION='scf-h4-localskip-off-20261030'")
s=s.replace("f'scf-h4-local-{variant}-on'","f'scf-h4-local-{variant}-off'")
(P/'workflow.py').write_text(s)
s=(SRC/'install_schedule.py').read_text().replace('scf-h4-localskip-after-h8-20261028','scf-h4-localskip-off-20261030')
(P/'install_schedule.py').write_text(s)
# Run the exact frozen model tests, rather than current mutable repository tests.
s=(SRC/'check_model.py').read_text().replace("R/'tests/test_scf_h4_localskip.py'","P/'test_model.py'")
s=s.replace("if not repo:shutil.copy2(P/'test_model.py',P/'test_model.py')",'')
(P/'check_model.py').write_text(s)
(P/'audits/origin.json').write_text(json.dumps(dict(source=str(SRC),geometry_source=str(OFF),fresh_official=True,reuse='off'),indent=2)+'\n')
print('CREATED',P)
