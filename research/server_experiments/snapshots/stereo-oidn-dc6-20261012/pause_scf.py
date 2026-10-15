"""Preserve the next complete SCF state, then release only its two GPUs."""
import os,time,json,signal,hashlib,shutil,subprocess
from pathlib import Path
import torch
OLD=Path('/data2/syq/stereo-oidn-scf-off-20261012')
OUT=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    assert (OLD/'PAUSED').exists()
    job=read(OLD/'jobs/train-2000.json');controller=job['pid']
    assert str(OLD/'controller.py').encode() in Path(f'/proc/{controller}/cmdline').read_bytes()
    status=OLD/'results/scf-off/status.json';initial=read(status)['epoch']
    deadline=time.time()+120
    while read(status)['epoch']<=initial:
        assert time.time()<deadline,'No next full epoch; inspect before stopping'
        time.sleep(.1)
    s=read(status);ranks=[r['pid'] for r in s['ranks']]
    parents=set()
    for pid in ranks:
        assert str(OLD/'train.py').encode() in Path(f'/proc/{pid}/cmdline').read_bytes()
        assert os.getpgid(pid)==pid
        stat=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split();parents.add(int(stat[1]))
    assert len(parents)==1
    torchrun=parents.pop();assert b'torch.distributed.run' in Path(f'/proc/{torchrun}/cmdline').read_bytes()
    for pid in ranks:os.killpg(pid,signal.SIGSTOP)
    try:
        full=OLD/'results/scf-off/latest.training.pth'
        state=torch.load(full,map_location='cpu',weights_only=True)
        assert state['epoch']==s['epoch'] and state['model_sha256']==s['model_sha256']
        assert digest(s['checkpoint'])==s['checkpoint_sha256']==state['checkpoint']['sha256']
        assert len(state['ranks'])==2 and all(k in state for k in ('optimizer','scheduler','scaler'))
        backup=OUT/'audits'/f'scf-paused-epoch-{s["epoch"]:04d}';backup.mkdir()
        for src,name in [(full,'resume.training.pth'),(Path(s['checkpoint']),'weights.pth'),(status,'status.json'),(OLD/'jobs/train-2000.json','job-before.json')]:shutil.copy2(src,backup/name)
        assert digest(backup/'resume.training.pth')==digest(full)
        proof=dict(complete=True,epoch=s['epoch'],rank_pids=ranks,torchrun_pid=torchrun,controller_pid=controller,
            state=str(full),backup=str(backup/'resume.training.pth'),sha256=digest(full),checkpoint_sha256=s['checkpoint_sha256'],
            optimizer_scheduler_scaler_and_two_rng=True,unix=time.time(),note='Preserved complete epoch; any partial next epoch discarded; source unchanged')
        (OUT/'audits/scf-pause.json').write_text(json.dumps(proof,indent=2)+'\n')
        os.kill(torchrun,signal.SIGTERM)
    finally:
        for pid in ranks:
            try:os.killpg(pid,signal.SIGCONT)
            except ProcessLookupError:pass
    print(json.dumps(proof),flush=True)
if __name__=='__main__':main()
