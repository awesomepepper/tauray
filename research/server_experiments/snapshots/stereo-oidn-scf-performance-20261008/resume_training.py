"""Explicit user-requested resume after the completed controlled benchmark."""
import sys,time,fcntl,hashlib
from pathlib import Path
SCF=Path('/data2/syq/stereo-oidn-scf-20261008')
PERF=Path(__file__).resolve().parent
sys.path.insert(0,str(SCF))
import controller as c
import torch
def main():
    lock=(SCF/'controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
    assert (SCF/'PAUSED').exists(),'Not paused; inspect rather than launch twice'
    assert c.read(PERF/'results.json')['complete'] and c.read(PERF/'profile.json')['complete']
    pause=c.read(PERF/'pause.json');full=SCF/'results/scf-on/latest.training.pth'
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    assert sha(full)==pause['full_sha256']==sha(pause['full_checkpoint'])
    state=torch.load(full,map_location='cpu',weights_only=True)
    assert state['epoch']==pause['epoch']==1616 and state['smoke'] is False
    assert state['config']==c.read(SCF/'config/scf-on.json') and state['config']['epochs']==2000
    assert all(k in state for k in ('optimizer','scheduler','scaler','ranks')) and len(state['ranks'])==2
    assert sha(state['checkpoint']['path'])==state['checkpoint']['sha256']
    approval=c.read(SCF/'audits/approved.json');assert approval['complete']
    assert all(sha(p)==h for p,h in approval['files'].items())
    assert c.complete('train-1500') and c.complete('evaluate-1500') and not c.complete('train-2000')
    for phase in ('train',*c.PHASES):
        f=SCF/'jobs'/f'{phase}.json'
        assert not (f.exists() and c.alive(c.read(f))),phase
    assert c.available(),'Both pinned GPUs must be available'
    archived=SCF/'audits'/f'PAUSED-resumed-{time.time_ns()}.txt'
    c.write(PERF/'resume-request.json',dict(epoch=1616,full_checkpoint=str(full),sha256=sha(full),
        phases_remaining=['train-2000','evaluate-2000'],gpus=c.GPUS,unix=time.time(),pause_archive=str(archived)))
    (SCF/'PAUSED').replace(archived)
    fcntl.flock(lock,fcntl.LOCK_UN)
    c.tick()
    print(c.read(SCF/'queue-status.json'),flush=True)
    print(c.read(SCF/'jobs/train-2000.json'),flush=True)
if __name__=='__main__':main()
