"""Non-destructive snapshots and frozen experiment setup."""
import os,json,shutil,subprocess,hashlib,time
from pathlib import Path
P=Path(__file__).resolve().parent
R=Path('/data2/syq/code/tauray-stereo-oidn-rig-replay-data')
for name in ('audits','code','config','tmp','cache','logs','jobs'):(P/name).mkdir(parents=True,exist_ok=True)
assert not (P/'audits/bootstrap.json').exists()
for name,args in [('git-status.txt',['status','--short']),('git-diff.patch',['diff','--binary']),('git-diff-cached.patch',['diff','--cached','--binary'])]:
    (P/'audits'/name).write_bytes(subprocess.check_output(['git','-C',str(R),*args]))
head=subprocess.check_output(['git','-C',str(R),'rev-parse','HEAD'],text=True).strip()
src=R/'research/stereo_oidn/stereo_oidn/warp_concat.py';dst=P/'code/warp_concat.py';shutil.copy2(src,dst)
assert src.read_bytes()==dst.read_bytes()
old=Path('/data2/syq/stereo-oidn-pa-ablation-20261007')
for mode in ('on','off'):
    cfg=json.loads((old/f'config/pa-vw-{mode}.json').read_text())
    for k in ('private_fallback','soft_splat','soft_relative_window','soft_depth_temperature','source_importance_bound','variant_source'):cfg.pop(k,None)
    cfg.update(name='wc-'+mode,model_id='warp-concat-oidn',kind='wc',output=str(P/'results'/('wc-'+mode)),
               execution='one GPU/model, two independent workers',source=str(dst),geometry_schema='direct-eye-gather-depth-taps-v1',
               depth_relative_tolerance=.02,depth_absolute_tolerance=.0001,warp_domain='official preprocessed PU+albedo+normal',
               input_channels=19,output_channels=3,initialization='official copy; new input connections zero')
    (P/f'config/wc-{mode}.json').write_text(json.dumps(cfg,indent=2)+'\n')
Path('/data1/syq/stereo-oidn-warp-concat-20261010/geometry').mkdir(parents=True,exist_ok=True)
(P/'audits/bootstrap.json').write_text(json.dumps(dict(git_head=head,dirty_worktree_preserved=True,unix=time.time(),
    model_source=str(src),model_sha256=hashlib.sha256(src.read_bytes()).hexdigest()),indent=2)+'\n')
print('BOOTSTRAP_OK',head)
