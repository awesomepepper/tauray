"""Independent reuse-off copies of completed H8 and 2Slot experiments."""
from pathlib import Path
import shutil,json,ast
P=Path(__file__).resolve().parent
Q=Path('/data2/syq/stereo-oidn-scf-h4-localskip-off-20261030')
SOURCES={'h8':Path('/data3/syq/stereo-oidn-scf-h8-20261028'),'2slot':Path('/data3/syq/stereo-oidn-scf-2slot-20261027')}
def off(s):
    return s.replace('-on','-off').replace("'on'","'off'").replace('/on/','/off/').replace("/on'","/off'").replace("'on/","'off/").replace('| on |','| off |')
for d in ('logs','audits','tmp'):(P/d).mkdir(exist_ok=True)
for kind,src in SOURCES.items():
    out=P/kind;assert not out.exists();out.mkdir()
    for d in ('logs','audits','tmp','cache','config','geometry'):(out/d).mkdir()
    shutil.copytree(src/'code',out/'code',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    for f in ('canvas.json','test_model.py','check_model.py'):shutil.copy2(src/f,out/f)
    for f in ('common.py','train.py','evaluate.py','check_data.py'):
        s=off((src/'on'/f).read_text())
        if f=='common.py':s=s.replace("OUT.parent/'code'","OUT/'code'").replace("OUT.parent/'canvas.json'","OUT/'canvas.json'")
        if f=='evaluate.py':s=s.replace('/data2/syq/stereo-oidn-scf-20261008','/data2/syq/stereo-oidn-scf-off-20261012')
        ast.parse(s);(out/f).write_text(s)
    name=f'scf-{kind}-off';cfg=json.loads((src/'on/config'/f'scf-{kind}-on.json').read_text())
    cfg.update(name=name,reuse='off',output=str(out/'results'/name),source=str(out/'code/stereo_oidn'/f'scf_{kind}_model.py'))
    assert cfg['resume_training_checkpoint'] is None and cfg['epochs']==2000
    (out/'config'/f'{name}.json').write_text(json.dumps(cfg,indent=2)+'\n')
    if kind=='2slot':
        shutil.copy2(Q/'direct/geometry-index.json',out/'geometry-index.json')
        s=off((src/'verify_smoke.py').read_text()).replace("str(P/'off')","str(P)")
        (out/'verify_smoke.py').write_text(s)
    else:
        s=off((src/'prepare.py').read_text()).replace("out=P/'off'","out=P")
        (out/'prepare.py').write_text(s)
s=(Q/'workflow.py').read_text()
s=s.replace("SESSION='scf-h4-localskip-off-20261030'","SESSION='scf-missing-off-20261101'").replace("VARIANTS=('direct','residual')","VARIANTS=('h8','2slot')")
s=s.replace("f'scf-h4-local-{variant}-off'","f'scf-{variant}-off'")
start=s.index('def dependency(');end=s.index('def gpu_idle():',start)
s=s[:start]+'''def dependency(root=Path('/data2/syq/stereo-oidn-scf-h4-localskip-off-20261030')):
    if (root/'PAUSE_AFTER_EPOCH').exists():return False,'LocalSkip paused'
    if not (root/'status.json').exists() or read(root/'status.json').get('stage')!='complete':return False,'LocalSkip not complete'
    for v in ('direct','residual'):
        t=read(root/v/f'results/scf-h4-local-{v}-off/status.json');e=read(root/v/'results-summary.json')
        assert t['stage']=='complete' and t['epoch']==2000 and e['complete'] and e['epoch']==2000
        assert sha(t['checkpoint'])==t['checkpoint_sha256']==e['checkpoint']['sha256']
    return True,'Both LocalSkip off training and final tests verified'
'''+s[end:]
s=s.replace("r=read(f);assert r['official']['application']['matched_tensor_count']==32 and r['all_trainable']", "r=read(f);init=r['official'];official=init['official'] if variant=='2slot' else init\n        assert official['application']['matched_tensor_count']==32 and r['all_trainable']\n        if variant=='2slot':assert init['adaptation']['adapted_weight_tensors']==2")
s=s.replace("str(P/'code/stereo_oidn/scf_h4_localskip_model.py')","str(out/'code/stereo_oidn'/f'scf_{variant}_model.py')")
needle="    assert not (out/'results').exists()"
s=s.replace(needle,"    if variant=='2slot':\n        assert all(r['slot_stats']['feature_mean_abs_difference']>0 for r in s['ranks'])\n        subprocess.run([PY,str(out/'verify_smoke.py')],env=env(out),check=True)\n"+needle)
(P/'workflow.py').write_text(s)
s=(Q/'install_schedule.py').read_text().replace('scf-h4-localskip-off-20261030','scf-missing-off-20261101')
(P/'install_schedule.py').write_text(s)
(P/'audits/origins.json').write_text(json.dumps({k:str(v) for k,v in SOURCES.items()},indent=2)+'\n')
print('CREATED',P)
