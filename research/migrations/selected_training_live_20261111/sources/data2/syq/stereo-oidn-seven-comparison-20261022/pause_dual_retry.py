"""User-authorized pause at next completed epoch; isolated PA controller process groups only."""
import json,os,signal,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
PA=Path('/data2/syq/stereo-oidn-pa-ablation-20261007')
def read(p):return json.loads(p.read_text())
assert Path('/data2/syq/stereo-oidn-continuation-20261021/PAUSED').exists()
assert (ROOT/'before-dual-retry/paused.json').exists()
jobs={n:read(PA/'jobs'/f'train-{n}.json') for n in ('pa-vw-on','pa-vw-off')}
epochs={n:read(PA/'results'/n/'status.json')['epoch'] for n in jobs}
paused={};deadline=time.time()+900
while len(paused)<2:
    assert time.time()<deadline,'Pause boundary timeout'
    for n,j in jobs.items():
        if n in paused:continue
        s=read(PA/'results'/n/'status.json')
        if s['epoch']<=epochs[n]:continue
        pid=j['pid'];assert os.getpgid(pid)==pid
        assert b'controller.py' in Path(f'/proc/{pid}/cmdline').read_bytes()
        os.killpg(pid,signal.SIGSTOP)
        paused[n]=dict(job=j,status=s,pgid=pid,unix=time.time())
        (ROOT/'paused.json').write_text(json.dumps(paused,indent=2)+'\n')
        print('PAUSED',n,s['epoch'],pid,flush=True)
    time.sleep(.05)
