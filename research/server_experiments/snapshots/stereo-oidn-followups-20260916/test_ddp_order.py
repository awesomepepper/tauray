"""No GPUs: test that BOTH DDP smokes gate sequential two-GPU formal models."""
import importlib.util
from pathlib import Path
from unittest.mock import patch

ROOT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('f',ROOT/'followups.py')
f=importlib.util.module_from_spec(spec);spec.loader.exec_module(f)
f.check_environment()
checks=[]
for fails in (False,True):
    fixture=ROOT/('ddp-order-failure-fixture' if fails else 'ddp-order-success-fixture')
    (fixture/'training').mkdir(parents=True)
    calls=[]
    def run(key,phase):
        calls.append((key,phase))
        if fails and (key,phase)==('c','smoke'):raise RuntimeError('mock failed second DDP smoke')
    with patch.object(f,'ROOT',fixture),patch.object(f,'check_environment'),patch.object(f,'preprocessing_ready',return_value=(True,{})),patch.object(f,'assemble_and_verify'),patch.object(f,'wait_for'),patch.object(f,'make_ddp_smoke_manifest'),patch.object(f,'run_ddp',side_effect=run),patch.object(f,'status'),patch.object(f,'read',return_value={'passed':True}),patch.object(f,'file_record',return_value={'fixture':True}):
        if fails:
            try:f.launch_training()
            except RuntimeError:pass
            else:raise AssertionError('Smoke failure did not stop launch')
            assert calls==[('pa','smoke'),('c','smoke')]
            assert not (fixture/'training/LAUNCHED.json').exists()
            checks.append('second_smoke_failure_prevents_all_formal_training')
        else:
            f.launch_training()
            assert calls==[('pa','smoke'),('c','smoke'),('pa','formal'),('c','formal')]
            assert (fixture/'training/LAUNCHED.json').is_file()
            checks.append('both_smokes_then_PA_then_C_sequence')
    for key in f.JOBS:
        argv=f.torchrun_command(key,'formal')
        assert argv.count('--nproc-per-node=2')==1 and '--max-restarts=0' in argv
        assert f.env(','.join(f.GPUS))['CUDA_VISIBLE_DEVICES']==','.join(f.GPUS)
checks.append('both_GPU_UUIDs_exposed_and_two_processes_no_restart')
f.save(ROOT/'ddp-order-selftest.json',dict(passed=True,utc=f.now(),checks=checks,gpu_used=False,driver_sha256=f.sha(ROOT/'followups.py'),test_sha256=f.sha(Path(__file__))))
print(f.read(ROOT/'ddp-order-selftest.json'))
