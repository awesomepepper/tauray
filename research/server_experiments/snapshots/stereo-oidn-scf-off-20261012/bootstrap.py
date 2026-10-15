"""Independent reuse-off copy of the verified SCF experiment; never edit on."""
import json,hashlib,shutil,subprocess,time
from pathlib import Path
OLD=Path('/data2/syq/stereo-oidn-scf-20261008')
P=Path(__file__).resolve().parent
assert not (P/'audits/bootstrap.json').exists()
for n in ('audits','config','logs','jobs','tmp','cache','tests'):(P/n).mkdir(parents=True,exist_ok=True)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
approval=json.loads((OLD/'audits/approved.json').read_text())
assert approval['complete']
for path,h in approval['files'].items():assert sha(path)==h,path
shutil.copytree(OLD/'code',P/'code',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
copied={str(f.relative_to(OLD)):sha(f) for f in (OLD/'code').rglob('*.py')}
scripts=('common.py','train.py','evaluate.py','prepare.py','check_data.py','controller.py')
for name in scripts:
    text=(OLD/name).read_text()
    text=text.replace('stereo-oidn-scf-20261008','stereo-oidn-scf-off-20261012')
    text=text.replace('-on','-off').replace("'on'","'off'").replace('"on"','"off"').replace('| on |','| off |')
    text=text.replace('scf-on-ddp-20261008','scf-off-ddp-20261012').replace('scf-off-ddp-20261008','scf-off-ddp-20261012')
    (P/name).write_text(text)
cfg=json.loads((OLD/'config/scf-on.json').read_text())
cfg.update(name='scf-off',reuse='off',output=str(P/'results/scf-off'),source=str(P/'code/stereo_oidn/scf_model.py'))
(P/'config/scf-off.json').write_text(json.dumps(cfg,indent=2)+'\n')
test=Path('/data2/syq/code/tauray-stereo-oidn-rig-replay-data/research/stereo_oidn/tests/test_scf_oidn.py')
shutil.copy2(test,P/'tests/test_scf_oidn.py')
Path('/data1/syq/stereo-oidn-scf-off-20261012/geometry').mkdir(parents=True,exist_ok=True)
snapshot={str(OLD/n):sha(OLD/n) for n in scripts}
snapshot.update({str(OLD/'config/scf-on.json'):sha(OLD/'config/scf-on.json'),str(OLD/'audits/approved.json'):sha(OLD/'audits/approved.json')})
for rel,h in copied.items():assert sha(P/rel)==h
(P/'audits/bootstrap.json').write_text(json.dumps(dict(unix=time.time(),parent=str(OLD),parent_files=snapshot,
   identical_architecture_files=copied,parent_config_sha256=sha(OLD/'config/scf-on.json'),new_config_sha256=sha(P/'config/scf-off.json'),
   changes='reuse-on -> reuse-off and independent output/cache paths; model/loss/hyperparameters unchanged',
   git_head=subprocess.check_output(['git','-C','/data2/syq/code/tauray-stereo-oidn-rig-replay-data','rev-parse','HEAD'],text=True).strip()),indent=2)+'\n')
print('BOOTSTRAP_OK',len(copied))
