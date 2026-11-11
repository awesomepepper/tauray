import hashlib,json,time
from pathlib import Path
P=Path(__file__).resolve().parent
PA=Path('/data2/syq/stereo-oidn-pa-ablation-20261007')
paused=json.loads((P/'paused.json').read_text());out={}
for name,j in paused.items():
    s=json.loads((PA/'results'/name/'status.json').read_text())
    assert s['epoch']>j['status']['epoch'] and s['pid']==j['status']['pid']
    assert Path(f"/proc/{s['pid']}/stat").read_text().split()[2]!='T'
    assert hashlib.sha256(Path(s['checkpoint']).read_bytes()).hexdigest()==s['checkpoint_sha256']
    out[name]=dict(paused_epoch=j['status']['epoch'],resumed_epoch=s['epoch'],pid=s['pid'],
        amp_skips=s['amp_skips'],checkpoint=s['checkpoint'],checkpoint_sha256=s['checkpoint_sha256'])
assert not Path('/data2/syq/stereo-oidn-continuation-20261021/PAUSED').exists()
(P/'resume-verified.json').write_text(json.dumps(dict(complete=True,jobs=out,unix=time.time()),indent=2)+'\n')
print(json.dumps(out,indent=2))
