import json,hashlib,shutil
from pathlib import Path
P=Path(__file__).resolve().parent;T=Path('/data2/syq/stereo-oidn-scf-h8-localskip-direct-20261101')
def read(p):return json.loads(p.read_text())
assert read(T/'status.json')['stage']=='paused'
s=read(T/'on/results/scf-h8-local-direct-on/status.json');ck=T/'on/results/scf-h8-local-direct-on/latest.training.pth'
shutil.copy2(ck,P/'paused.training.pth')
(P/'training-paused.json').write_text(json.dumps(dict(training=str(T),status=s,checkpoint=dict(path=str(ck),sha256=hashlib.sha256(ck.read_bytes()).hexdigest())),indent=2)+'\n')
print('PAUSED',s['epoch'],s['amp_skips'])
