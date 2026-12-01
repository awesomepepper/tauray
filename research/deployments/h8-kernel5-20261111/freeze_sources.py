"""Record reviewed sources before verification/launch; never run during training."""
from pathlib import Path
import hashlib,json,subprocess,os,sys
root=Path('/ssd7/syq/stereo-oidn-migration');run=root/'outputs/h8-kernel5-on-20261111'
base=root/'repo/research/deployments/rtx4090/data2/syq/stereo-oidn-official-six-20260919'
parent=base.parent/'stereo-oidn-scf-h8-localskip-direct-20261101/on'
files=list((run/'code').rglob('*.py'))+list(run.glob('*.py'))+[run/'config.json',run/'env.sh',run/'launch.sh']
files += [base/'core.py']+list((base/'upstream/training').glob('*.py'))
files += [parent/'geometry-index.json',parent.parent/'canvas.json',base/'config/train-on.json',base/'config/test-on.json',base/'evaluation-train-spot-20260923/on/manifest.json',base/'three-layer-spot-20260923/manifests/newnoise-on.json',base/'three-layer-spot-20260923/manifests/newpose-on.json']
report={'git_base_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=root/'repo',text=True).strip(),'files':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}
(run/'audits/sources.json').write_text(json.dumps(report,indent=2)+'\n')
print('Recorded',len(report['files']),'source/config hashes')
