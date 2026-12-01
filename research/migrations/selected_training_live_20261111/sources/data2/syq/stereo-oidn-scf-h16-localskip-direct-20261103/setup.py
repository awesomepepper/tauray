"""Derive isolated LocalSkip drivers, preserving completed H16 artifacts."""
from pathlib import Path
import shutil,json
P=Path(__file__).resolve().parent
OLD=Path('/data2/syq/stereo-oidn-scf-h16-20261102')
TEMPLATE=Path('/data2/syq/stereo-oidn-scf-h8-localskip-direct-20261101')
R=Path('/data2/syq/code/tauray-stereo-oidn-rig-replay-data/research/stereo_oidn')
assert (P/'audits/before/git.json').exists() and not (P/'code').exists()
shutil.copytree(OLD/'code',P/'code',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
for name in ('scf_h16_model.py','scf_h16_localskip_model.py','__init__.py','oidn_weights.py','train.py'):
    shutil.copy2(R/'stereo_oidn'/name,P/'code/stereo_oidn'/name)
shutil.copy2(OLD/'canvas.json',P/'canvas.json')
out=P/'on'
for name in ('config','audits','logs','tmp','cache'):(out/name).mkdir(parents=True,exist_ok=True)
(P/'logs').mkdir(exist_ok=True)
def derive(s):
    return s.replace('scf-h16-on','scf-h16-local-direct-on').replace('scf_h16_model','scf_h16_localskip_model').replace('H16StereoCenterFusionOIDN','H16LocalSkipDirectOIDN').replace('SCF-H16→H16','SCF-H16-LocalSkip-Direct')
for name in ('common.py','train.py','evaluate.py','check_data.py'):
    s=derive((OLD/'on'/name).read_text())
    if name=='common.py':s=s.replace("CACHE=OUT/'geometry'",f"CACHE=Path({str(OLD/'on/geometry')!r})")
    (out/name).write_text(s)
cfg=json.loads((OLD/'on/config/scf-h16-on.json').read_text())
cfg.update(name='scf-h16-local-direct-on',model_id='centered-trunk-h16-h16-scf-local-direct-splat',
    output=str(out/'results/scf-h16-local-direct-on'),source=str(P/'code/stereo_oidn/scf_h16_localskip_model.py'),
    cut='native pool4 -> H16 center bottleneck -> gather H16x96 -> concat native pool4 H16x80 -> Direct176-96-96 -> native H8/H4/H2/H decoders',
    local_fusion=dict(mode='direct',channels=[176,96,96],kernels=[3,3],hidden_activation='ReLU',output_activation=None,initialization='identity-center'),
    initialization='fresh-official-balanced-not-H16-checkpoint')
(out/'config/scf-h16-local-direct-on.json').write_text(json.dumps(cfg,indent=2)+'\n')
shutil.copy2(OLD/'on/geometry-index.json',out/'geometry-index.json')
for name in ('workflow.py','check_model.py'):(P/name).write_text(derive((OLD/name).read_text()))
shutil.copy2(R/'tests/test_scf_h16_localskip.py',P/'test_model.py')
shutil.copy2(R/'tests/test_scf_h16_oidn.py',P/'test_baseline.py')
shutil.copy2(TEMPLATE/'check_baseline.py',P/'check_baseline.py')
s=(TEMPLATE/'freeze.py').read_text().replace('/data3/syq/stereo-oidn-scf-h8-20261028',str(OLD))
s=s.replace('scf-h8','scf-h16').replace('scf_h8','scf_h16').replace('scale=8','scale=16').replace('identical_to_h8','identical_to_h16')
(P/'freeze.py').write_text(s)
print(P)
