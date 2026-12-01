import json,subprocess,hashlib,tarfile,time
from pathlib import Path
P=Path(__file__).resolve().parent;R=Path('/data2/syq/code/tauray-stereo-oidn-rig-replay-data')
assert not (P/'before.json').exists()
files=subprocess.check_output(['git','ls-files','-m','-o','--exclude-standard'],cwd=R,text=True).splitlines()
with tarfile.open(P/'worktree-before.tar.gz','w:gz') as tar:
    for f in files:tar.add(R/f,arcname=f,recursive=False)
record=dict(head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),files={f:hashlib.sha256((R/f).read_bytes()).hexdigest() for f in files},unix=time.time())
(P/'before.json').write_text(json.dumps(record,indent=2)+'\n')
print('BACKUP',len(files))
