"""Mechanical derivation of isolated H16 experiment from completed H8."""
from pathlib import Path
import shutil,json
P=Path(__file__).resolve().parent
OLD=Path('/data3/syq/stereo-oidn-scf-h8-20261028')
R=Path('/data2/syq/code/tauray-stereo-oidn-rig-replay-data/research/stereo_oidn')
assert (P/'audits/before/git.json').exists() and not (P/'code').exists()
shutil.copytree(OLD/'code',P/'code',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
for name in ('scf_h16_model.py','__init__.py','oidn_weights.py','train.py'):
    shutil.copy2(R/'stereo_oidn'/name,P/'code/stereo_oidn'/name)
shutil.copy2(OLD/'canvas.json',P/'canvas.json')
out=P/'on'
for name in ('config','audits','logs','tmp','cache','geometry'):(out/name).mkdir(parents=True,exist_ok=True)
(P/'logs').mkdir(exist_ok=True)
def derive(s):
    return s.replace('scf-h8','scf-h16').replace('scf_h8','scf_h16').replace('H8StereoCenterFusionOIDN','H16StereoCenterFusionOIDN').replace('SCF-H8→H8','SCF-H16→H16')
for name in ('common.py','train.py','evaluate.py','check_data.py'):
    s=derive((OLD/'on'/name).read_text()).replace('for s in (8,)','for s in (16,)').replace('for scale in (8,)','for scale in (16,)')
    if name=='common.py':s=s.replace('SCFGeometry(levels,tuple(image_size),','SCFGeometry(levels,tuple(image_size),schema="scf-wide-canvas-v2",')
    (out/name).write_text(s)
cfg=json.loads((OLD/'on/config/scf-h8-on.json').read_text())
cfg.update(name='scf-h16-on',model_id='centered-trunk-h16-h16-scf-splat',output=str(out/'results/scf-h16-on'),
    source=str(P/'code/stereo_oidn/scf_h16_model.py'),source_scale=16,return_scale=16,source_channels=80,return_channels=96,
    cut='native pool4 after enc_conv4_relu+pool -> center enc_conv5a/b_relu -> H16 gather -> native H8/H4/H2/H decoders',
    initialization='fresh-official-balanced-not-H8-checkpoint')
(out/'config/scf-h16-on.json').write_text(json.dumps(cfg,indent=2)+'\n')
for name in ('workflow.py','check_model.py','prepare.py'):
    s=derive((OLD/name).read_text())
    if name=='prepare.py':
        s=s.replace('scales=[8]','scales=[16]').replace('scales=(8,)','scales=(16,)').replace('g.levels[8]','g.levels[16]').replace("f'8_{k}.npy'","f'16_{k}.npy'").replace('scale=8','scale=16').replace('H8','H16')
    (P/name).write_text(s)
shutil.copy2(R/'tests/test_scf_h16_oidn.py',P/'test_model.py')
print(P)
