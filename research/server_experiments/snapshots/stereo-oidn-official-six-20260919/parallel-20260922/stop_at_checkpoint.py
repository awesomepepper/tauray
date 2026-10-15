"""Stop only the identified old torchrun after an atomic complete checkpoint."""
import json,time,os,signal
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
RUN=ROOT/'results/mono-ft-on'
PID=3582706
def alive():
    p=Path(f'/proc/{PID}/cmdline')
    return p.exists() and b'torch.distributed.run' in p.read_bytes() and b'mono-ft-on' in p.read_bytes()
assert alive(),'Old launcher PID no longer matches'
while True:
    assert alive(),'Old launcher stopped before checkpoint boundary'
    s=json.loads((RUN/'status.json').read_text())
    ready=[p for p in (RUN/'checkpoints').glob('epoch-*.training.pth') if 10<=int(p.name.split('.')[0].split('-')[1])<=s['epoch']]
    if ready:
        cp=max(ready,key=lambda p:int(p.name.split('.')[0].split('-')[1]));break
    time.sleep(1)
epoch=int(cp.name.split('.')[0].split('-')[1])
os.kill(PID,signal.SIGTERM)
for _ in range(90):
    if not alive():break
    time.sleep(1)
assert not alive(),'Old launcher did not stop'
record=dict(stage='stopped-for-single-gpu-switch',epoch=epoch,training_checkpoint=str(cp),old_status=s,unix=time.time())
p=ROOT/'parallel-20260922/stop-record.json'
p.write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(record),flush=True)
