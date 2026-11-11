"""Snapshot repository modifications; derive an isolated H->H reuse-on run."""
from pathlib import Path
import hashlib,json,shutil,subprocess,sys,time
P=Path(__file__).resolve().parent
R=Path('/ssd7/syq/stereo-oidn-migration/repo')
OLD=Path('/ssd7/syq/stereo-oidn-migration/repo/research/deployments/rtx4090/data3/syq/stereo-oidn-scf-h2-20261024')
def write(p,d):p.write_text(json.dumps(d,indent=2)+'\n')
if '--snapshot' in sys.argv:
    a=P/'audits/before';a.mkdir(parents=True,exist_ok=False)
    (a/'tracked.patch').write_bytes(subprocess.check_output(['git','-C',str(R),'diff','HEAD','--binary']))
    names=subprocess.check_output(['git','-C',str(R),'ls-files','--modified','--others','--exclude-standard','-z']).decode().split('\0')
    for n in set(names)-{''}:
        src=R/n
        if src.is_file():
            dest=a/'files'/n;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dest)
    write(a/'git.json',dict(head=subprocess.check_output(['git','-C',str(R),'rev-parse','HEAD'],text=True).strip(),status=subprocess.check_output(['git','-C',str(R),'status','--porcelain'],text=True),unix=time.time()))
    print('BACKUP',a);sys.exit()
assert (P/'audits/before').exists() and not (P/'code').exists()
shutil.copytree(OLD/'code',P/'code',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
for name in ('scf_h1_model.py','__init__.py','oidn_weights.py','train.py'):
    shutil.copy2(R/'research/stereo_oidn/stereo_oidn'/name,P/'code/stereo_oidn'/name)
# Frozen WideCanvas implementation is retained; extend its geometry API explicitly.
q=P/'code/stereo_oidn/scf_geometry.py';s=q.read_text()
s=s.replace('clip_to_canvas=True)', 'clip_to_canvas=True, scales=(2, 4))')
s=s.replace('clip_to_canvas=clip_to_canvas)', 'clip_to_canvas=clip_to_canvas, scales=scales)')
s=s.replace('for scale in (2, 4):','for scale in scales:')
q.write_text(s)
shutil.copy2(OLD/'canvas.json',P/'canvas.json')
out=P/'on'
for d in ('config','audits','logs','tmp','cache','geometry'): (out/d).mkdir(parents=True,exist_ok=True)
parents={}
for name in ('common.py','train.py','evaluate.py','check_data.py'):
    src=OLD/'on'/name;parents[str(src)]=hashlib.sha256(src.read_bytes()).hexdigest()
    s=src.read_text().replace('scf-h2-on','scf-h1-on').replace('scf_h2_model','scf_h1_model').replace('H2StereoCenterFusionOIDN','H1StereoCenterFusionOIDN').replace('SCF-H2→H2','SCF-H→H')
    s=s.replace('for s in (2,)','for s in (1,)').replace('for scale in (2,)','for scale in (1,)')
    if name=='common.py':s=s.replace("CACHE=Path('/ssd7/syq/stereo-oidn-migration/repo/research/deployments/rtx4090/data1/syq/stereo-oidn-scf-wide-20261018/on/geometry')","CACHE=OUT/'geometry'")
    (out/name).write_text(s)
cfg=json.loads((OLD/'on/config/scf-h2-on.json').read_text())
cfg.update(name='scf-h1-on',model_id='centered-trunk-h1-h1-scf-splat',output=str(out/'results/scf-h1-on'),source=str(P/'code/stereo_oidn/scf_h1_model.py'),compile=None,
    activation_checkpointing=True,source_scale=1,return_scale=1,source_channels=32,return_channels=64,
    cut='enc_conv1_relu -> center_pool1_and_trunk -> center_upsample_H -> gather -> native_dec_conv1a/b/0')
write(out/'config/scf-h1-on.json',cfg)
write(P/'audits/setup.json',dict(parent_files=parents,template=str(OLD),unix=time.time()))
print('READY',P)
