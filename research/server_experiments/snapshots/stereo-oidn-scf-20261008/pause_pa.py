"""User-authorized pause of exactly the old PA queue, preserving full state."""
import os, signal, subprocess, json, time, fcntl, shutil, hashlib
from pathlib import Path
import torch
P=Path('/data2/syq/stereo-oidn-pa-ablation-20261007')
A=Path(__file__).resolve().parent/'audits'
def write(p,x):
    q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(x,indent=2)+'\n');q.replace(p)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert not (A/'pa-paused.json').exists(), 'already paused; inspect instead'
lock=(P/'controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
cron=subprocess.check_output(['crontab','-l'],text=True)
tag='# pa-ablation-20261007'
lines=cron.splitlines();selected=[l for l in lines if l.rstrip().endswith(tag) and not l.startswith('#')]
assert len(selected)==1
(A/'crontab-before-pause.txt').write_text(cron)
new='\n'.join('# PAUSED for SCF 20261008: '+l if l in selected else l for l in lines)+'\n'
subprocess.run(['crontab','-'],input=new,text=True,check=True)
records=[]
for name in ('pa-v-off','pa-v-on'):
    job=json.loads((P/'jobs'/f'train-{name}.json').read_text())
    status=json.loads((P/'results'/name/'status.json').read_text())
    pid=status['pid'];worker=job['pid']
    cmd=Path(f'/proc/{pid}/cmdline').read_bytes()
    assert str(P/'train_variant.py').encode() in cmd and name.encode() in cmd
    assert os.getpgid(pid)==worker==os.getpgid(worker)
    os.killpg(worker,signal.SIGSTOP)
    records.append((name,job,status,worker))
report=[]
for name,job,status,pgid in records:
    source=P/'results'/name/'latest.training.pth'
    state=torch.load(source,map_location='cpu',weights_only=True)
    assert all(k in state for k in ('optimizer','scheduler','scaler','cpu_rng','cuda_rng','epoch','model_state'))
    cp=Path(state['checkpoint']['path']);assert sha(cp)==state['checkpoint']['sha256']
    backup=A/f'paused-{name}-epoch{state["epoch"]}.training.pth'
    shutil.copy2(source,backup);assert sha(backup)==sha(source)
    report.append(dict(name=name,epoch=state['epoch'],full_state=str(source),backup=str(backup),sha256=sha(backup),pgid=pgid))
    os.killpg(pgid,signal.SIGTERM);os.killpg(pgid,signal.SIGCONT)
    status.update(stage='paused',paused_epoch=state['epoch'],pause_reason='user requested SCF reuse-on priority',paused_unix=time.time())
    write(P/'results'/name/'status.json',status)
    job.update(stage='paused',paused_unix=time.time());write(P/'jobs'/f'train-{name}.json',job)
write(A/'pa-paused.json',dict(paused=True,checkpoints=report,cron_before=str(A/'crontab-before-pause.txt'),unix=time.time()))
write(P/'queue-status.json',dict(stage='paused',reason='user requested SCF reuse-on priority; cron disabled',checkpoints=report,unix=time.time()))
print(json.dumps(report,indent=2))
