"""Snapshot paused continuation chain and verify exact H1 resume state."""
from pathlib import Path
import json,shutil,hashlib,time
import torch
P=Path(__file__).resolve().parent
C=Path('/data2/syq/stereo-oidn-resume-chain-20261102')
H=Path('/data3/syq/stereo-oidn-scf-h1-20261027')
Q=Path('/data2/syq/stereo-oidn-missing-off-20261101')
read=lambda p:json.loads(p.read_text())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert (C/'PAUSE_AFTER_EPOCH').exists() and read(H/'status.json')['stage']=='paused'
dest=P/'audits/chain-before';dest.mkdir(exist_ok=False)
for f in C.iterdir():
    if f.is_file():shutil.copy2(f,dest/f.name)
cp=H/'on/results/scf-h1-on/latest.training.pth'
saved=torch.load(cp,map_location='cpu',weights_only=True)
assert saved['epoch']==1584 and not saved['smoke'] and len(saved['ranks'])==2
assert all(k in saved for k in ('optimizer','scheduler','scaler','model_state'))
assert all('cpu_rng' in r and 'cuda_rng' in r for r in saved['ranks'])
assert sha(saved['checkpoint']['path'])==saved['checkpoint']['sha256']
old=read(C/'plan.json');old.update(created_unix=time.time(),
    order=['h16-on train2000+test','h1-on resume1584 train+test','h8-off train+test','2slot-off train+test'],
    h1_resume_epoch=1584,h1_checkpoint=dict(path=str(cp),sha256=sha(cp),bytes=cp.stat().st_size),
    pause_hashes={str(r):sha(r/'PAUSE_AFTER_EPOCH') for r in (H,Q)},
    source=str(P),source_name='scf-h16-on',full_state_verified=True)
(P/'audits/handoff-plan.json').write_text(json.dumps(old,indent=2)+'\n')
(P/'audits/chain-pause-sha256.txt').write_text(sha(C/'PAUSE_AFTER_EPOCH')+'\n')
print('Verified H1 full-state resume at epoch',saved['epoch'])
