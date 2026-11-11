"""Mechanical isolation of the proven H4 data path and H8 DDP drivers."""
from pathlib import Path
import shutil,json
P=Path(__file__).resolve().parent
R=Path('/data2/syq/code/tauray-stereo-oidn-rig-replay-data/research/stereo_oidn')
H4=Path('/data2/syq/stereo-oidn-scf-h4-20261020')
H8=Path('/data3/syq/stereo-oidn-scf-h8-20261028')
assert (P/'audits/before').exists() and not (P/'code').exists()
shutil.copytree(H4/'code',P/'code',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
for name in ('__init__.py','oidn_weights.py','train.py','scf_h4_model.py','scf_h4_localskip_model.py'):
    shutil.copy2(R/'stereo_oidn'/name,P/'code/stereo_oidn'/name)
shutil.copy2(H4/'canvas.json',P/'canvas.json')
shutil.copy2(R/'tests/test_scf_h4_localskip.py',P/'test_model.py')
(P/'logs').mkdir(exist_ok=True)
for variant,cls in [('direct','H4LocalSkipDirectOIDN'),('residual','H4LocalSkipResidualOIDN')]:
    out=P/variant;name=f'scf-h4-local-{variant}-on'
    for d in ('config','audits','logs','tmp','cache'):(out/d).mkdir(parents=True,exist_ok=True)
    s=(H4/'on/common.py').read_text().replace('from stereo_oidn.scf_h4_model import H4ReturnStereoCenterFusionOIDN as StereoCenterFusionOIDN,MODEL_ID',
        f'from stereo_oidn.scf_h4_localskip_model import {cls} as StereoCenterFusionOIDN, {variant.upper()}_ID as MODEL_ID')
    s=s.replace('for s in (2,4)','for s in (4,)').replace('for scale in (2,4)','for scale in (4,)')
    (out/'common.py').write_text(s)
    for script in ('train.py','evaluate.py','check_data.py'):
        s=(H8/'on'/script).read_text().replace('scf-h8-on',name).replace('scf_h8_model','scf_h4_localskip_model')
        s=s.replace('for scale in (8,)','for scale in (4,)').replace('SCF-H8→H8',f'SCF-H4-LocalSkip-{variant.title()}')
        (out/script).write_text(s)
    shutil.copy2(H4/'on/geometry-index.json',out/'geometry-index.json')
    cfg=json.loads((H4/'on/config/scf-h4-on.json').read_text())
    cfg.update(name=name,model_id=f'centered-trunk-h4-h4-scf-local-{variant}-splat',output=str(out/'results'/name),
        source=str(P/'code/stereo_oidn/scf_h4_localskip_model.py'),native_h4_skip=True,
        local_fusion=dict(mode=variant,channels=[144,96,96],kernels=[3,3],hidden_activation='ReLU',output_activation=None,
            initialization='identity-center' if variant=='direct' else 'identity-first-zero-last'),
        initialization='fresh-official-balanced-not-H4-checkpoint')
    (out/'config'/f'{name}.json').write_text(json.dumps(cfg,indent=2)+'\n')
print('ISOLATED',P)
