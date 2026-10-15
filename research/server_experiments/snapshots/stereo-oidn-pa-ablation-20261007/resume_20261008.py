"""Explicit user request: resume the original six-model ablation queue unchanged."""
import os,time,json,hashlib,fcntl,subprocess,shutil
from pathlib import Path
import torch
import controller as c
P=c.P
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    lock=(P/'controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
    dest=P/'audits/resume-20261008';assert not dest.exists(),'Inspect existing resume audit before repeating'
    plan=c.read(P/'plan.json');old=c.read(P/'queue-status.json');assert old['stage']=='paused'
    assert plan['jobs']==['pa-v-off','pa-v-on','pa-w-off','pa-w-on','pa-vw-off','pa-vw-on']
    approved=c.read(P/'audits/approved.json');assert approved['complete']
    assert all(sha(p)==h for p,h in approved['files'].items()),'frozen experiment source changed'
    assert shutil.disk_usage(P).free>45*1024**3
    scf=Path('/data2/syq/stereo-oidn-scf-20261008')
    assert c.read(scf/'queue-status.json')['stage']=='complete'
    final=c.read(scf/'evaluation/epoch-2000/results-summary.json');assert final['complete'] and final['epoch']==2000
    checked=[]
    for item in old['checkpoints']:
        assert sha(item['full_state'])==item['sha256']==sha(item['backup'])
        state=torch.load(item['full_state'],map_location='cpu',weights_only=True)
        cfg=c.read(P/'config'/f"{item['name']}.json")
        assert state['config']==cfg and state['epoch']==item['epoch']
        assert cfg['epochs']==2000 and cfg['global_pair_batch']==8 and cfg['gradient_accumulation']==8
        assert all(k in state for k in ('optimizer','scheduler','scaler','cpu_rng','cuda_rng'))
        assert sha(state['checkpoint']['path'])==state['checkpoint']['sha256']
        job=c.read(c.jobfile('train:'+item['name']));assert job['stage']=='paused' and not c.alive(job)
        checked.append(dict(name=item['name'],epoch=state['epoch'],checkpoint=state['checkpoint'],full_sha256=item['sha256']))
    for name in plan['jobs'][2:]:
        assert not (P/'results'/name/'latest.training.pth').exists(),('unexpected existing state',name)
        assert not c.jobfile('train:'+name).exists(),('unexpected prior job',name)
    raw=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True,timeout=20)
    devices={a[0].strip():(int(a[1]),int(a[2])) for a in (line.split(',') for line in raw.strip().splitlines())}
    assert all(g in devices and devices[g][0]<1000 and devices[g][1]<=5 for g in plan['gpu_uuids']),devices
    cron=subprocess.run(['crontab','-l'],capture_output=True,text=True,check=True).stdout
    marker='# PAUSED for SCF 20261008: '
    rows=cron.splitlines();hits=[i for i,l in enumerate(rows) if l.startswith(marker) and l.endswith('# '+c.TAG)]
    assert len(hits)==1 and not any(not l.lstrip().startswith('#') and l.endswith('# '+c.TAG) for l in rows)
    dest.mkdir()
    (dest/'crontab-before.txt').write_text(cron)
    shutil.copy2(P/'queue-status.json',dest/'queue-status-before.json')
    for name in plan['jobs'][:2]:shutil.copy2(c.jobfile('train:'+name),dest/c.jobfile('train:'+name).name)
    rows[hits[0]]=rows[hits[0]][len(marker):]
    expected=c.read(P/'audits/schedule.json')['line'];assert rows[hits[0]]==expected
    subprocess.run(['crontab','-'],input='\n'.join(rows)+'\n',text=True,check=True)
    after=subprocess.run(['crontab','-l'],capture_output=True,text=True,check=True).stdout
    assert after.splitlines()==rows
    (dest/'crontab-after.txt').write_text(after)
    c.write(dest/'verified.json',dict(complete=True,checkpoints=checked,gpus=plan['gpu_uuids'],
        jobs=plan['jobs'],training_parameters_unchanged=True,mode='one model per GPU, original accumulation8',
        after_all_training='four cohorts times reuse off/on; two-GPU task queue',unix=time.time()))
    fcntl.flock(lock,fcntl.LOCK_UN)
    c.tick()
    print(json.dumps(c.read(P/'queue-status.json'),indent=2),flush=True)
    for name in plan['jobs'][:2]:print(json.dumps(c.read(c.jobfile('train:'+name))),flush=True)
if __name__=='__main__':main()
