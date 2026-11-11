"""Resume only the recorded, user-approved paused PA process groups."""
import json,os,signal,time
from pathlib import Path
P=Path(__file__).resolve().parent
PA=Path('/data2/syq/stereo-oidn-pa-ablation-20261007')
MARK=Path('/data2/syq/stereo-oidn-continuation-20261021/PAUSED')
def read(p):return json.loads(p.read_text())
def resume():
    states=read(P/'paused.json');restored={}
    for name,j in states.items():
        pid=j['pgid'];assert os.getpgid(pid)==pid
        assert b'controller.py' in Path(f'/proc/{pid}/cmdline').read_bytes()
        child=j['status']['pid'];assert name.encode() in Path(f'/proc/{child}/cmdline').read_bytes()
        os.killpg(pid,signal.SIGCONT);restored[name]=dict(pid=child,pgid=pid,paused_epoch=j['status']['epoch'])
    assert MARK.read_text().startswith('Seven-method comparison 20261022;')
    MARK.unlink()
    (P/'resumed.json').write_text(json.dumps(dict(unix=time.time(),jobs=restored),indent=2)+'\n')
    return restored
if __name__=='__main__':print(resume())
