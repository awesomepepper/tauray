"""User-authorized stop of the old serial test, preserving atomic completed results."""
import os,signal,json,time
from pathlib import Path
P=Path(__file__).resolve().parent
targets={122799:'runner.py',128104:'quality_run.py'}
for pid,name in targets.items():
    assert str(P/name).encode() in Path(f'/proc/{pid}/cmdline').read_bytes()
os.kill(122799,signal.SIGSTOP)
snapshot=dict(unix=time.time(),targets=targets,quality_completed=len(list(P.glob('quality/*/[0-9]*.json'))))
(P/'dual-handoff.json').write_text(json.dumps(snapshot,indent=2)+'\n')
os.kill(128104,signal.SIGTERM)
os.kill(122799,signal.SIGTERM);os.kill(122799,signal.SIGCONT)
deadline=time.monotonic()+10
while Path('/proc/128104/cmdline').exists() and time.monotonic()<deadline:
    if not Path('/proc/128104/cmdline').read_bytes():break
    time.sleep(.1)
if Path('/proc/128104/cmdline').exists() and Path('/proc/128104/cmdline').read_bytes():
    assert str(P/'quality_run.py').encode() in Path('/proc/128104/cmdline').read_bytes()
    os.kill(128104,signal.SIGKILL)
print(snapshot)
