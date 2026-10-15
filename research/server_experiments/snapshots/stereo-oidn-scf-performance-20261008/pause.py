"""Pause only SCF training and its cron queue, preserving the last complete epoch."""
import os,json,time,signal,fcntl,shutil,hashlib
from pathlib import Path
import torch
P=Path('/data2/syq/stereo-oidn-scf-20261008')
OUT=Path(__file__).resolve().parent
def main():
    lock=(P/'controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
    assert not (OUT/'pause.json').exists()
    (P/'PAUSED').write_text('User requested controlled performance benchmarks; remain paused until explicitly resumed.\n')
    backup=OUT/'backup';backup.mkdir()
    job=json.loads((P/'jobs/train-2000.json').read_text());pid=job['pid']
    assert str(P/'controller.py').encode() in Path(f'/proc/{pid}/cmdline').read_bytes()
    processes={}
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():continue
        try:
            f=(proc/'stat').read_text().rsplit(')',1)[1].split();processes[int(proc.name)]=(int(f[1]),int(f[2]))
        except (OSError,ValueError):pass
    owned={pid}
    while True:
        more=owned|{p for p,(parent,_) in processes.items() if parent in owned}
        if more==owned:break
        owned=more
    groups=sorted({processes[p][1] for p in owned})
    for group in groups:assert {p for p,(_,g) in processes.items() if g==group}<=owned
    stopped=[]
    try:
        for group in groups:os.killpg(group,signal.SIGSTOP);stopped.append(group)
        time.sleep(1)
        src=P/'results/scf-on/latest.training.pth';state=torch.load(src,map_location='cpu',weights_only=True)
        assert not state['smoke'] and 1500<=state['epoch']<2000
        digest=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
        assert digest(state['checkpoint']['path'])==state['checkpoint']['sha256']
        target=backup/f"epoch-{state['epoch']:04d}.training.pth";shutil.copy2(src,target);assert digest(src)==digest(target)
        for rel in ('jobs/train-2000.json','queue-status.json','results/scf-on/status.json'):
            dst=backup/rel;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(P/rel,dst)
        for group in groups:os.killpg(group,signal.SIGTERM)
        for group in groups:os.killpg(group,signal.SIGCONT)
        stopped=[]
        record=dict(stage='paused',epoch=state['epoch'],checkpoint=state['checkpoint'],full_checkpoint=str(target),
                    full_sha256=digest(target),groups=groups,pids=sorted(owned),unix=time.time(),auto_resume=False)
        (OUT/'pause.json').write_text(json.dumps(record,indent=2)+'\n')
        job.update(stage='paused',paused_epoch=state['epoch'],finished=time.time())
        (P/'jobs/train-2000.json').write_text(json.dumps(job,indent=2)+'\n')
        (P/'queue-status.json').write_text(json.dumps(record,indent=2)+'\n')
        print(json.dumps(record))
    finally:
        for group in stopped:
            try:os.killpg(group,signal.SIGCONT)
            except ProcessLookupError:pass
if __name__=='__main__':main()
