"""Isolate H8 experiment; derive drivers without modifying earlier runs."""
from pathlib import Path
import shutil,json
P=Path(__file__).resolve().parent
OLD=Path('/data3/syq/stereo-oidn-scf-h1-20261027')
R=Path('/data2/syq/code/tauray-stereo-oidn-rig-replay-data/research/stereo_oidn')
assert (P/'audits/before').exists() and not (P/'code').exists()
shutil.copytree(OLD/'code',P/'code',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
for name in ('scf_h8_model.py','__init__.py','oidn_weights.py','train.py'):
    shutil.copy2(R/'stereo_oidn'/name,P/'code/stereo_oidn'/name)
shutil.copy2(OLD/'canvas.json',P/'canvas.json')
out=P/'on'
for name in ('config','audits','logs','tmp','cache','geometry'):(out/name).mkdir(parents=True,exist_ok=True)
(P/'logs').mkdir(exist_ok=True)
for name in ('common.py','train.py','evaluate.py','check_data.py'):
    s=(OLD/'on'/name).read_text().replace('scf-h1-on','scf-h8-on').replace('scf_h1_model','scf_h8_model').replace('H1StereoCenterFusionOIDN','H8StereoCenterFusionOIDN').replace('SCF-H→H','SCF-H8→H8')
    s=s.replace('for s in (1,)','for s in (8,)').replace('for scale in (1,)','for scale in (8,)')
    (out/name).write_text(s)
cfg=json.loads((OLD/'on/config/scf-h1-on.json').read_text())
cfg.update(name='scf-h8-on',model_id='centered-trunk-h8-h8-scf-splat',output=str(out/'results/scf-h8-on'),
    source=str(P/'code/stereo_oidn/scf_h8_model.py'),source_scale=8,return_scale=8,source_channels=64,return_channels=112,
    cut='native pool3 after enc_conv3_relu+pool -> center enc_conv4..dec_conv4b_relu -> H8 gather -> native dec_conv3a/b + dec_conv2a/b + H tail')
(out/'config/scf-h8-on.json').write_text(json.dumps(cfg,indent=2)+'\n')
for name in ('prepare.py','freeze.py','workflow.py'):
    s=(OLD/name).read_text().replace('scf-h1','scf-h8').replace('scf_h1','scf_h8')
    if name=='prepare.py':
        s=s.replace('scales=[1]','scales=[8]').replace('scales=(1,)','scales=(8,)').replace('g.levels[1]','g.levels[8]').replace("f'1_{k}.npy'","f'8_{k}.npy'").replace('scale=1','scale=8').replace('real H geometry','real H8 geometry').replace('Build real H from','Build real H8 from')
    if name=='freeze.py':
        s=s.replace("'fullframe-probe.json'","'cpu-fullframe.json'").replace("['scale']==1","['scale']==8")
    (P/name).write_text(s)
shutil.copy2(R/'tests/test_scf_h8_oidn.py',P/'test_model.py')
print('READY',P)
