from pathlib import Path
import tempfile,subprocess
from unittest.mock import patch
import workflow as w
P=Path(__file__).resolve().parent
with tempfile.TemporaryDirectory(dir=P/'tmp') as td:
    p=Path(td);h1=p/'h1';assert not w.dependency(p,h1)[0]
    w.write(p/'status.json',dict(stage='complete'));cp=p/'fake.pth';cp.write_bytes(b'test')
    for v in ('direct','residual'):
        w.write(p/v/f'results/scf-h4-local-{v}-off/status.json',dict(stage='complete',epoch=2000,checkpoint=str(cp),checkpoint_sha256=w.sha(cp)))
        w.write(p/v/'results-summary.json',dict(complete=True,epoch=2000,checkpoint=dict(sha256=w.sha(cp))))
    assert not w.dependency(p,h1)[0]
    w.write(h1/'status.json',dict(stage='complete'))
    w.write(h1/'on/results/scf-h1-on/status.json',dict(stage='complete',epoch=2000,checkpoint=str(cp),checkpoint_sha256=w.sha(cp)))
    w.write(h1/'on/results-summary.json',dict(complete=True,epoch=2000,checkpoint=dict(sha256=w.sha(cp))))
    assert w.dependency(p,h1)[0]
    cp.write_bytes(b'bad')
    try:w.dependency(p,h1)
    except AssertionError:pass
    else:raise AssertionError('corrupt dependency accepted')
    with patch.object(w,'P',p),patch.object(w,'dependency',return_value=(True,'ready')),patch.object(w,'verify'),patch.object(w,'experiment') as e:
        w.write(p/'status.json',dict(stage='ready'));w.worker();assert [c.args[0] for c in e.call_args_list]==['h8','2slot']
    with patch.object(w,'P',p),patch.object(w,'dependency',return_value=(True,'ready')),patch.object(w,'gpu_idle',return_value=(False,'busy')),patch.object(w.subprocess,'run') as s:
        w.write(p/'status.json',dict(stage='ready'));w.tick();assert not s.called and w.read(p/'status.json')['stage']=='waiting_gpu'
    with patch.object(w,'P',p),patch.object(w,'dependency',return_value=(True,'ready')),patch.object(w,'gpu_idle',return_value=(True,{})),patch.object(w.subprocess,'run') as s:
        s.return_value=subprocess.CompletedProcess([],1);w.tick();assert s.call_args.args[0][:2]==['tmux','new-session']
w.write(P/'audits/workflow-tests.json',dict(complete=True,tests=6,no_gpu_launched=True))
print('PASS queue checks')
