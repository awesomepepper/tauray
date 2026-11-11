from pathlib import Path
import subprocess,shutil,json,hashlib
P=Path(__file__).resolve().parent
R=Path('/data2/syq/code/tauray-stereo-oidn-rig-replay-data')
D=P/'audits/before'
assert not D.exists()
D.mkdir(parents=True)
def git(*a):return subprocess.check_output(['git','-C',str(R),*a])
(D/'tracked.patch').write_bytes(git('diff','HEAD','--binary'))
paths=set(git('diff','HEAD','--name-only','-z').decode().strip('\0').split('\0'))
paths.update(git('ls-files','--others','--exclude-standard','-z').decode().strip('\0').split('\0'))
for rel in sorted(paths):
    f=R/rel
    if rel and f.is_file():
        dest=D/'files'/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(f,dest)
(D/'git.json').write_text(json.dumps(dict(head=git('rev-parse','HEAD').decode().strip(),status=git('status','--porcelain').decode(),files=sorted(paths)),indent=2))
print('BACKED_UP',len(paths),D)
