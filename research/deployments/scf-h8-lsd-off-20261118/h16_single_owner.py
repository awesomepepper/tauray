"""Keep existing H16 training on GPU0 while H8 can claim the other free GPU."""
import fcntl,importlib.util,os
from pathlib import Path

HERE=Path(__file__).resolve().parent
source=Path('/ssd7/syq/stereo-oidn-migration/repo/research/deployments/vr-quality-v2-20261116/guardian.py')
spec=importlib.util.spec_from_file_location('quality_guardian',source)
g=importlib.util.module_from_spec(spec);spec.loader.exec_module(g)
leases=Path('/ssd8/syq/gpu-training-leases');leases.mkdir(exist_ok=True)
lock=(leases/(g.GPU0+'.lock')).open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
# Only this controller process sees the extra GPU1 reservation. The running
# quality supervisor and the H8 scheduler retain their own original policies.
g.reserved=lambda:True
g.c.write(HERE/'h16-owner.json',dict(pid=os.getpid(),gpu_uuid=g.GPU0,mode='single_until_complete'))
g.wrap(g.GPU0)
