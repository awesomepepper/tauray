"""Validate full resume state and preserve existing crontab before adding gate."""
from pathlib import Path
import json,hashlib,subprocess,shutil,time,torch
P=Path(__file__).resolve().parent
H1=Path('/data3/syq/stereo-oidn-scf-h1-20261027')
QUEUE=Path('/data2/syq/stereo-oidn-missing-off-20261101')
PY='/data3/syq/mono-oidn-official-20260918/env/bin/python'
read=lambda p:json.loads(p.read_text())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert not (P/'plan.json').exists()
paused=read(H1/'on/results/scf-h1-on/paused.json');cp=Path(paused['checkpoint']['path'])
assert sha(cp)==paused['checkpoint']['sha256']
torch.set_num_threads(2);state=torch.load(cp,map_location='cpu',weights_only=True)
assert state['epoch']==1308 and not state['smoke']
assert all(k in state for k in ('model_state','optimizer','scheduler','scaler','ranks'))
assert len(state['ranks'])==2 and all('cpu_rng' in r and 'cuda_rng' in r for r in state['ranks'])
assert state['config']==read(H1/'on/config/scf-h1-on.json')
assert sha(Path(state['checkpoint']['path']))==state['checkpoint']['sha256']
assert read(H1/'status.json')['stage']=='paused'
assert read(QUEUE/'status.json')['stage']=='paused'
pauses={}
for root,label in ((H1,'h1'),(QUEUE,'missing-off')):
    marker=root/'PAUSE_AFTER_EPOCH';pauses[str(root)]=sha(marker);shutil.copy2(marker,P/f'{label}-pause.before.txt')
plan=dict(created_unix=time.time(),order=['h8-local-direct-on train+test','h1-on resume1308 train+test','h8-off train+test','2slot-off train+test'],
    h1_checkpoint=paused['checkpoint'],pause_hashes=pauses,full_state_verified=True,gpu_count=2)
(P/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
old=subprocess.check_output(['crontab','-l'],text=True);(P/'crontab.before.txt').write_text(old)
tag='# scf-resume-chain-20261102';assert tag not in old
line=f'*/2 * * * * PYTHONDONTWRITEBYTECODE=1 {PY} {P}/dispatch.py >> {P}/cron.log 2>&1 {tag}\n'
new=old.rstrip()+'\n'+line;(P/'crontab.installed.txt').write_text(new)
assert subprocess.check_output(['crontab','-l'],text=True)==old,'Crontab concurrently changed'
subprocess.run(['crontab','-'],input=new,text=True,check=True)
assert subprocess.check_output(['crontab','-l'],text=True)==new
print('Installed every-two-minute completion gate; preserved all existing entries and pause markers')
