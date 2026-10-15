"""One-time, explicit backup/pause for the user-requested epoch1500 evaluation."""
import os,sys,json,time,signal,fcntl,shutil,hashlib
from pathlib import Path
P=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    import torch
    backup=P/'audits/before-1500-schedule'
    assert not backup.exists(), 'one-time migration already ran'
    lock=(P/'controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
    (P/'PAUSED').write_text('User requested epoch1500 evaluation; migration in progress.\n')
    backup.mkdir()
    for name in ('controller.py','train.py','evaluate.py','check_controller.py','audits/approved.json','audits/schedule.json','jobs/train.json','queue-status.json'):
        src=P/name;dst=backup/name;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst)
    job=read(P/'jobs/train.json');pid=job['pid'];cmd=Path(f'/proc/{pid}/cmdline').read_bytes()
    assert str(P/'controller.py').encode() in cmd and b'worker\x00train\x00' in cmd
    # torchrun rank workers have their own sessions; identify all descendants explicitly.
    processes={}
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():continue
        try:
            info=(proc/'stat').read_text().rsplit(')',1)[1].split()
            processes[int(proc.name)]=(int(info[1]),int(info[2]))
        except (OSError,ValueError):pass
    owned={pid}
    while True:
        expanded=owned|{p for p,(parent,_) in processes.items() if parent in owned}
        if expanded==owned:break
        owned=expanded
    groups=sorted({processes[p][1] for p in owned})
    assert pid in groups and len(owned)>=4
    for group in groups:
        members={p for p,(_,g) in processes.items() if g==group}
        assert members<=owned,(group,members-owned)
    stopped=[]
    try:
        for group in groups:os.killpg(group,signal.SIGSTOP);stopped.append(group)
        time.sleep(1)
        src=P/'results/scf-on/latest.training.pth'
        saved=torch.load(src,map_location='cpu',weights_only=True)
        assert not saved['smoke'] and saved['epoch']<1500
        assert sha(Path(saved['checkpoint']['path']))==saved['checkpoint']['sha256']
        dst=backup/f"epoch-{saved['epoch']:04d}.training.pth";shutil.copy2(src,dst)
        assert sha(src)==sha(dst)
        for group in groups:os.killpg(group,signal.SIGTERM)
        for group in groups:os.killpg(group,signal.SIGCONT)
        stopped=[]
        record=dict(epoch=saved['epoch'],backup=str(dst),sha256=sha(dst),groups=groups,pids=sorted(owned),
                    checkpoint=saved['checkpoint'],unix=time.time(),reason='add epoch1500 boundary without changing total2000 scheduler')
        (backup/'pause.json').write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record))
    finally:
        for group in stopped:
            try:os.killpg(group,signal.SIGCONT)
            except ProcessLookupError:pass
if __name__=='__main__':main()
