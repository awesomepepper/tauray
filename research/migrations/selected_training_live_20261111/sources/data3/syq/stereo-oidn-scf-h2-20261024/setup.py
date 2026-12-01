"""Back up the dirty worktree, then mechanically derive isolated H2 experiments."""
from pathlib import Path
import hashlib,json,shutil,subprocess,sys,time
P=Path(__file__).resolve().parent
REPO=Path('/data2/syq/code/tauray-stereo-oidn-rig-replay-data')
OLD=Path('/data2/syq/stereo-oidn-scf-h4-20261020')
OFF=Path('/data2/syq/stereo-oidn-scf-h4-off-20261022')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,d):p.write_text(json.dumps(d,indent=2)+'\n')
if '--snapshot' in sys.argv:
    a=P/'audits/before';a.mkdir(parents=True,exist_ok=False)
    (a/'tracked.patch').write_bytes(subprocess.check_output(['git','-C',str(REPO),'diff','HEAD','--binary']))
    names=subprocess.check_output(['git','-C',str(REPO),'ls-files','--modified','--others','--exclude-standard','-z']).decode().split('\0')
    for n in set(names)-{''}:
        src=REPO/n
        if src.is_file():
            dest=a/'files'/n;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dest)
    write(a/'git.json',dict(head=subprocess.check_output(['git','-C',str(REPO),'rev-parse','HEAD'],text=True).strip(),
        status=subprocess.check_output(['git','-C',str(REPO),'status','--porcelain'],text=True),unix=time.time()))
    print('BACKUP',a);sys.exit()
assert (P/'audits/before').exists() and not (P/'code').exists()
shutil.copytree(OLD/'code',P/'code',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
shutil.copy2(REPO/'research/stereo_oidn/stereo_oidn/scf_h2_model.py',P/'code/stereo_oidn/scf_h2_model.py')
# Isolated registry/initialization contract only; no changes to older models.
q=P/'code/stereo_oidn/__init__.py';s=q.read_text()
s=s.replace('"centered-trunk-h4-h4-scf-splat")','"centered-trunk-h4-h4-scf-splat", "centered-trunk-h2-h2-scf-splat")')
s=s.replace('        "centered-trunk-h2-splat",','        "centered-trunk-h2-splat",\n        "centered-trunk-h2-h2-scf-splat",')
q.write_text(s)
q=P/'code/stereo_oidn/oidn_weights.py';s=q.read_text().replace('if model_id == "centered-trunk-h4-h4-scf-splat":',
    'if model_id == "centered-trunk-h2-h2-scf-splat":\n            target_class = "H2StereoCenterFusionOIDN"\n            state_key = "centered_trunk_h4_h2_scf"\n        elif model_id == "centered-trunk-h4-h4-scf-splat":')
q.write_text(s)
shutil.copy2(OLD/'canvas.json',P/'canvas.json')
parents={}
for mode,parent in [('on',OLD),('off',OFF)]:
    out=P/mode
    for d in ['config','audits','logs','tmp','cache']: (out/d).mkdir(parents=True,exist_ok=True)
    for name in ['common.py','train.py','evaluate.py','check_data.py']:
        src=parent/mode/name;parents[str(src)]=sha(src)
        s=src.read_text().replace(f'scf-h4-{mode}',f'scf-h2-{mode}')
        if name=='common.py':
            s=s.replace('scf_h4_model import H4ReturnStereoCenterFusionOIDN','scf_h2_model import H2StereoCenterFusionOIDN')
            s=s.replace('for s in (2,4)','for s in (2,)').replace('for scale in (2,4)','for scale in (2,)')
        if name=='train.py':s=s.replace("sys.modules['stereo_oidn.scf_h4_model']","sys.modules['stereo_oidn.scf_h2_model']")
        if name=='evaluate.py':s=s.replace('SCF-H4→H4','SCF-H2→H2')
        (out/name).write_text(s)
    for name in ['geometry-index.json']:shutil.copy2(parent/mode/name,out/name)
    cfg=json.loads((parent/mode/'config'/f'scf-h4-{mode}.json').read_text())
    cfg.update(name=f'scf-h2-{mode}',model_id='centered-trunk-h2-h2-scf-splat',
        output=str(out/'results'/f'scf-h2-{mode}'),source=str(P/'code/stereo_oidn/scf_h2_model.py'))
    write(out/'config'/f'scf-h2-{mode}.json',cfg)
write(P/'audits/setup.json',dict(parent_files=parents,model_source_sha256=sha(P/'code/stereo_oidn/scf_h2_model.py'),
    template=str(OLD),off_template=str(OFF),unix=time.time()))
print('ISOLATED_READY',P)
