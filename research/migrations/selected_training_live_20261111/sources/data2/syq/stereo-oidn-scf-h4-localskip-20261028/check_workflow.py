"""CPU-only orchestration checks; never launch training or modify H8."""
from pathlib import Path
import tempfile,json,unittest,subprocess
from unittest.mock import patch
import workflow as w
P=Path(__file__).resolve().parent
(P/'tmp').mkdir(exist_ok=True)
passed=[]
with tempfile.TemporaryDirectory(prefix='queue-check-',dir=P/'tmp') as td:
    root=Path(td);h=root/'h8';h.mkdir()
    assert not w.dependency(h)[0];passed.append('missing_H8_outputs_wait')
    cp=h/'fake_checkpoint';cp.write_bytes(b'unit-test-only')
    t=dict(stage='complete',epoch=2000,checkpoint=str(cp),checkpoint_sha256=w.sha(cp))
    w.write(h/'on/results/scf-h8-on/status.json',t)
    w.write(h/'status.json',dict(stage='final-testing'))
    w.write(h/'on/results-summary.json',dict(complete=True,epoch=2000,checkpoint=dict(sha256=w.sha(cp))))
    assert not w.dependency(h)[0];passed.append('training_complete_but_H8_tests_running_wait')
    w.write(h/'status.json',dict(stage='complete'));assert w.dependency(h)[0];passed.append('H8_training_and_tests_checkpoint_verified')
    w.write(h/'on/results-summary.json',dict(complete=True,epoch=2000,checkpoint=dict(sha256='wrong')))
    try:w.dependency(h)
    except RuntimeError:passed.append('mismatched_H8_checkpoint_rejected')
    else:raise AssertionError('Mismatch accepted')
    queue=root/'queue';queue.mkdir()
    with patch.object(w,'P',queue),patch.object(w,'dependency',return_value=(False,'H8 running')),patch.object(w.subprocess,'run') as call:
        w.tick();assert not call.called and w.read(queue/'status.json')['stage']=='waiting_h8'
        passed.append('tick_never_launches_before_dependency')
    with patch.object(w,'P',queue),patch.object(w,'dependency',return_value=(True,'ready')),patch.object(w,'gpu_idle',return_value=(False,'busy')),patch.object(w.subprocess,'run') as call:
        w.tick();assert not call.called and w.read(queue/'status.json')['stage']=='waiting_gpu'
        passed.append('busy_GPU_not_interrupted')
    with patch.object(w,'P',queue),patch.object(w,'dependency',return_value=(True,'ready')),patch.object(w,'gpu_idle',return_value=(True,{})),patch.object(w.subprocess,'run') as call:
        call.return_value=subprocess.CompletedProcess([],1)
        w.tick();assert call.call_count==2 and call.call_args.args[0][:2]==['tmux','new-session']
        passed.append('ready_dispatches_persistent_tmux')
    w.write(queue/'status.json',dict(stage='blocked'))
    with patch.object(w,'P',queue),patch.object(w,'dependency') as dep:
        w.tick();assert not dep.called;passed.append('blocked_state_latched')
    # Dry-run ordering at the per-experiment boundary without any subprocess.
    w.write(queue/'status.json',dict(stage='waiting_gpu'))
    with patch.object(w,'P',queue),patch.object(w,'dependency',return_value=(True,'ready')),patch.object(w,'verify'),patch.object(w,'experiment') as exp:
        w.worker();assert [c.args[0] for c in exp.call_args_list]==['direct','residual']
        assert w.read(queue/'status.json')['stage']=='complete';passed.append('serial_direct_then_residual')
w.write(P/'audits/workflow-tests.json',dict(complete=True,tests=passed,no_GPU_or_external_process_launched=True))
print('PASS',len(passed),passed)
