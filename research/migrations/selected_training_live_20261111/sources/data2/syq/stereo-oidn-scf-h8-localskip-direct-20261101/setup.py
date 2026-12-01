"""Mechanically derive isolated drivers from completed H8; never alter old runs."""
from pathlib import Path
import shutil,json
P=Path(__file__).resolve().parent
OLD=Path('/data3/syq/stereo-oidn-scf-h8-20261028')
R=Path('/data2/syq/code/tauray-stereo-oidn-rig-replay-data/research/stereo_oidn')
assert (P/'audits/before/git.json').exists() and not (P/'code').exists()
shutil.copytree(OLD/'code',P/'code',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
for name in ('scf_h8_model.py','scf_h8_localskip_model.py','__init__.py','oidn_weights.py','train.py'):
    shutil.copy2(R/'stereo_oidn'/name,P/'code/stereo_oidn'/name)
shutil.copy2(OLD/'canvas.json',P/'canvas.json')
out=P/'on'
for name in ('config','audits','logs','tmp','cache'):(out/name).mkdir(parents=True,exist_ok=True)
(P/'logs').mkdir(exist_ok=True)
def derive(s):
    return s.replace('scf-h8-on','scf-h8-local-direct-on').replace('scf_h8_model','scf_h8_localskip_model').replace('H8StereoCenterFusionOIDN','H8LocalSkipDirectOIDN').replace('SCF-H8→H8','SCF-H8-LocalSkip-Direct')
for name in ('common.py','train.py','evaluate.py','check_data.py'):
    s=derive((OLD/'on'/name).read_text())
    if name=='common.py':s=s.replace("CACHE=OUT/'geometry'",f"CACHE=Path({str(OLD/'on/geometry')!r})")
    (out/name).write_text(s)
cfg=json.loads((OLD/'on/config/scf-h8-on.json').read_text())
cfg.update(name='scf-h8-local-direct-on',model_id='centered-trunk-h8-h8-scf-local-direct-splat',
    output=str(out/'results/scf-h8-local-direct-on'),source=str(P/'code/stereo_oidn/scf_h8_localskip_model.py'),
    cut='native pool3 -> H8 center -> gather H8x112 -> concat native pool3 H8x64 -> Direct176-112-112 -> unchanged native H4/H2/H decoders',
    local_fusion=dict(mode='direct',channels=[176,112,112],kernels=[3,3],hidden_activation='ReLU',output_activation=None,initialization='identity-center'),
    initialization='fresh-official-balanced-not-H8-checkpoint')
(out/'config/scf-h8-local-direct-on.json').write_text(json.dumps(cfg,indent=2)+'\n')
shutil.copy2(OLD/'on/geometry-index.json',out/'geometry-index.json')
for name in ('workflow.py','check_model.py'):(P/name).write_text(derive((OLD/name).read_text()))
shutil.copy2(R/'tests/test_scf_h8_localskip.py',P/'test_model.py')
shutil.copy2(R/'tests/test_scf_h8_oidn.py',P/'test_baseline.py')
print(P)
