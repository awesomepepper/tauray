"""Freeze reviewed experiment sources; called only before verification."""
from pathlib import Path
import hashlib,json,subprocess
run=Path(__file__).resolve().parent
root=Path('/ssd7/syq/stereo-oidn-migration')
base=root/'repo/research/deployments/rtx4090/data2/syq/stereo-oidn-official-six-20260919'
cfg=json.loads((run/'config.json').read_text());reuse=cfg['reuse']
files=list((run/'code').rglob('*.py'))+list(run.glob('*.py'))
files += [run/'config.json',run/'env.sh',run/'geometry-index.json']
files += [base/'core.py']+list((base/'upstream/training').glob('*.py'))
files += [base/f'config/train-{reuse}.json',base/f'config/test-{reuse}.json',base/f'evaluation-train-spot-20260923/{reuse}/manifest.json',base/f'three-layer-spot-20260923/manifests/newnoise-{reuse}.json',base/f'three-layer-spot-20260923/manifests/newpose-{reuse}.json']
report={'git_base_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=root/'repo',text=True).strip(),
        'files':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}
(run/'audits/sources.json').write_text(json.dumps(report,indent=2)+'\n')
print('Recorded',len(report['files']),'source/config hashes',run.name)
