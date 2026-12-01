"""Preserve existing dirty repository before adding an independent model."""
from pathlib import Path
import subprocess, shutil, json, time
P=Path(__file__).resolve().parent
R=Path('/data2/syq/code/tauray-stereo-oidn-rig-replay-data')
a=P/'audits/before';a.mkdir(parents=True,exist_ok=False)
(a/'tracked.patch').write_bytes(subprocess.check_output(['git','-C',str(R),'diff','HEAD','--binary']))
names=subprocess.check_output(['git','-C',str(R),'ls-files','--modified','--others','--exclude-standard','-z']).decode().split('\0')
for name in set(names)-{''}:
    src=R/name
    if src.is_file():
        dst=a/'files'/name;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst)
(a/'git.json').write_text(json.dumps(dict(head=subprocess.check_output(['git','-C',str(R),'rev-parse','HEAD'],text=True).strip(),status=subprocess.check_output(['git','-C',str(R),'status','--porcelain'],text=True),unix=time.time()),indent=2)+'\n')
print(a)
