"""No GPUs or external writes: exercise queue guards and checkpoint binding."""
import tempfile,json,hashlib
from pathlib import Path
from unittest.mock import patch
import controller as c
ROOT=c.P
def main():
    checks=[]
    with tempfile.TemporaryDirectory(dir=ROOT/'tmp') as temp:
        c.P=Path(temp)
        for name in ('jobs','logs','audits'): (c.P/name).mkdir()
        (c.P/'PAUSED').touch()
        with patch.object(c.subprocess,'check_output',side_effect=AssertionError('must not query GPU while paused')):c.tick()
        checks.append('pause guard');(c.P/'PAUSED').unlink()
        c.tick();checks.append('approval required')
        cp=c.P/'checkpoint.pth';cp.write_bytes(b'test checkpoint');h=hashlib.sha256(cp.read_bytes()).hexdigest()
        for mode in ('on','off'):
            s=dict(stage='complete',epoch=2000,checkpoint=str(cp),checkpoint_sha256=h)
            c.write(c.P/'results'/('dc6-'+mode)/'status.json',s)
            assert c.complete('train:dc6-'+mode)
        checks.append('train requires final epoch and checkpoint hash')
        cp.write_bytes(b'corruption');assert not c.complete('train:dc6-on');cp.write_bytes(b'test checkpoint')
        checks.append('corrupt checkpoint rejected')
        for mode in ('on','off'):
            for layer in ('kitchen','oldnoise','newnoise','newpose'):
                c.write(c.P/'evaluation'/layer/mode/'summary.json',dict(complete=True,checkpoint=dict(sha256=h)))
                assert c.complete('eval:'+layer+':'+mode)
        checks.append('quality bound to final checkpoint')
        f=c.P/'evaluation/kitchen/on/summary.json';c.write(f,dict(complete=True,checkpoint=dict(sha256='wrong')))
        assert not c.complete('eval:kitchen:on');c.write(f,dict(complete=True,checkpoint=dict(sha256=h)))
        checks.append('wrong eval checkpoint rejected')
        c.write(c.P/'audits/approved.json',dict(complete=True,files={str(cp):h}))
        cp.write_bytes(b'corruption');c.tick();assert c.read(c.P/'queue-status.json')['reason']=='approved source changed';cp.write_bytes(b'test checkpoint')
        checks.append('frozen source guard')
        c.write(c.P/'results-summary.json',dict(complete=True))
        busy='\n'.join(g+', 1200, 99' for g in c.GPUS)
        with patch.object(c.subprocess,'check_output',return_value=busy):c.tick()
        assert c.read(c.P/'queue-status.json')['stage']=='waiting_idle_gpus_for_performance'
        checks.append('performance waits for both idle GPUs')
        live=dict(task='train:dc6-on',pid=999999,gpu=c.GPUS[0],attempt=1,stage='running')
        c.write(c.jf(live['task']),live)
        with patch.object(c,'alive',return_value=True),patch.object(c.subprocess,'check_output',side_effect=AssertionError('still active')):c.tick()
        checks.append('completed marker waits for worker exit');c.jf(live['task']).unlink()
        for mode in ('on','off'):c.write(c.P/'performance'/mode/'summary.json',dict(complete=True))
        c.tick();assert c.read(c.P/'finished.json')['complete'];checks.append('all phases finish')
    c.P=ROOT;c.write(ROOT/'audits/controller-check.json',dict(complete=True,checks=checks,count=len(checks)))
    print('CONTROLLER_CHECK_PASSED',len(checks))
if __name__=='__main__':main()
