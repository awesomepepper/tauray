"""One-shot user-requested pause; leave PA and immutable training code intact."""
import os,sys,time,json,signal,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
PID=3889023
RESULT=ROOT/'formal/mono-ft-pt'
def read(p):return json.loads(Path(p).read_text())
def write(p,x):
    p=Path(p);q=p.with_suffix('.tmp');q.write_text(json.dumps(x,indent=2)+'\n');q.replace(p)
def identity(pid):
    p=Path('/proc')/str(pid)
    return (p/'stat').read_text().rsplit(')',1)[1].split()[19],(p/'cmdline').read_bytes()
def descendants(pid):
    result=[]
    for f in Path('/proc').glob('[0-9]*/stat'):
        try:
            fields=f.read_text().rsplit(')',1)[1].split()
            if int(fields[1])==pid:
                child=int(f.parent.name);result.append((child,identity(child)));result.extend(descendants(child))
        except (FileNotFoundError,ProcessLookupError):pass
    return result
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def send(pid,ident,sig):
    try:
        if identity(pid)==ident:os.kill(pid,sig)
    except (FileNotFoundError,ProcessLookupError):pass
def alive(pid,ident):
    try:
        return identity(pid)==ident and Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[0]!='Z'
    except FileNotFoundError:return False
def main():
    ident=identity(PID);assert b'train_pt.py\x00mono-ft' in ident[1] and b'--smoke' not in ident[1]
    assert not (RESULT/'pause.json').exists()
    write(ROOT/'control/pause-request.json',dict(target='mono-ft',gpu=1,pid=PID,after_epoch=30,requested_unix=time.time(),pa_continues=True))
    while True:
        assert identity(PID)==ident
        status=read(RESULT/'status.json')
        if status['epoch']>=30:break
        time.sleep(.25)
    send(PID,ident,signal.SIGSTOP);children=descendants(PID)
    try:
        os.environ['CUDA_VISIBLE_DEVICES']=''
        import torch
        status=read(RESULT/'status.json');epoch=status['epoch'];cp=RESULT/'checkpoints'/f'epoch-{epoch:04d}.training.pth'
        saved=torch.load(cp,map_location='cpu',weights_only=True)
        weights=torch.load(status['checkpoint']['path'],map_location='cpu',weights_only=True)
        assert saved['epoch']==epoch and saved['step']==epoch*120==status['step']
        assert sha(status['checkpoint']['path'])==status['checkpoint']['sha256']
        assert saved['source_snapshot_sha256']==sha(ROOT/'source-snapshot.json')
        assert saved['config']==read(ROOT/'config/mono-ft-pt.json')
        assert saved['scheduler']['last_epoch']==saved['step']//24
        assert saved['optimizer']['state'] and saved['scaler'] and saved['cpu_rng'].numel() and saved['cuda_rng'].numel()
        assert all(torch.equal(v,weights['model_state'][k]) for k,v in saved['model_state'].items())
        assert all(bool(torch.isfinite(v).all()) for s in saved['optimizer']['state'].values() for v in s.values() if isinstance(v,torch.Tensor))
        recovery=dict(path=str(cp),sha256=sha(cp),epoch=epoch,step=saved['step'],complete_state_verified=True)
        write(ROOT/'control/recovery-verified.json',recovery)
    except BaseException:
        send(PID,ident,signal.SIGCONT);raise
    send(PID,ident,signal.SIGTERM);send(PID,ident,signal.SIGCONT)
    for child,cident in children:send(child,cident,signal.SIGTERM)
    for _ in range(120):
        if not alive(PID,ident) and not any(alive(p,i) for p,i in children):break
        time.sleep(.5)
    assert not alive(PID,ident),'Trainer did not exit'
    assert not any(alive(p,i) for p,i in children),'Worker still alive; inspect before declaring GPU released'
    pause=dict(stage='paused',kind='mono-ft',gpu=1,pid=PID,epoch=epoch,recovery=recovery,unix=time.time(),
        reason='user requested release one GPU; PA continues',auto_resume=False,
        resume_command=f'{sys.executable} -u {ROOT}/train_pt.py mono-ft --resume {cp}',
        parent_pipeline_note='Original pipeline waits for PA; Mono termination is an intentional user pause, not a numerical failure.')
    write(RESULT/'pause.json',pause)
    write(RESULT/'status.before-pause.json',status);status.update(stage='paused',pause=pause);write(RESULT/'status.json',status)
    previous=read(ROOT/'status.json');write(ROOT/'control/pipeline-status.before-pause.json',previous)
    write(ROOT/'status.json',dict(stage='formal-training-partially-paused',running='pa',paused='mono-ft',pause=str(RESULT/'pause.json'),unix=time.time(),pid=previous['pid']))
    print(json.dumps(pause,indent=2),flush=True)
if __name__=='__main__':main()
