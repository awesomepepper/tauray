"""Scoped handoff: preserve completed quality rows; no training resume during reorder."""
import os,signal,json,time
from pathlib import Path
P=Path(__file__).resolve().parent
targets={110981:'runner.py',113929:'quality_run.py'}
for pid,name in targets.items():
    assert str(P/name).encode() in Path(f'/proc/{pid}/cmdline').read_bytes()
# Stop the coordinator first so its old finally block cannot race the handoff.
os.kill(110981,signal.SIGSTOP)
snapshot=dict(unix=time.time(),targets=targets,quality_completed=len(list(P.glob('quality/*/[0-9]*.json'))))
(P/'priority-handoff.json').write_text(json.dumps(snapshot,indent=2)+'\n')
os.kill(113929,signal.SIGTERM)
# Default SIGTERM does not run Python finally; SIGCONT delivers it to stopped coordinator.
os.kill(110981,signal.SIGTERM);os.kill(110981,signal.SIGCONT)
print(snapshot)
