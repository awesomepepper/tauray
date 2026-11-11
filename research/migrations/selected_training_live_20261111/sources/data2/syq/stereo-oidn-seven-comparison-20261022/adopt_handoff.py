import os,signal,json,time
from pathlib import Path
P=Path(__file__).resolve().parent
parent=129283
assert str(P/'runner.py').encode() in Path(f'/proc/{parent}/cmdline').read_bytes()
workers=[]
for shard,pid in enumerate((129284,129285)):
    cmd=Path(f'/proc/{pid}/cmdline').read_bytes()
    assert str(P/'quality_run.py').encode() in cmd and f'--shard\x00{shard}'.encode() in cmd
    assert os.getpgid(pid)==pid
    workers.append(dict(shard=shard,pid=pid,start_ticks=Path(f'/proc/{pid}/stat').read_text().split()[21]))
os.kill(parent,signal.SIGSTOP)
(P/'quality/adopt-workers.json').write_text(json.dumps(dict(parent=parent,workers=workers,unix=time.time()),indent=2)+'\n')
# Workers have their own sessions and continue; no training-resume finally runs.
os.kill(parent,signal.SIGTERM);os.kill(parent,signal.SIGCONT)
print(workers)
