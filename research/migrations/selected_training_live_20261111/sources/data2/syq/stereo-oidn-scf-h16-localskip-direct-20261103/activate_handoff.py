"""Rearm the existing two-minute cron behind verified H16 LocalSkip completion."""
from pathlib import Path
import json,hashlib,fcntl,subprocess,shutil,time
P=Path(__file__).resolve().parent
C=Path('/data2/syq/stereo-oidn-resume-chain-20261102')
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
with (C/'dispatch.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    marker=C/'PAUSE_AFTER_EPOCH'
    assert sha(marker)==(P/'audits/chain-pause-sha256.txt').read_text().strip()
    plan=json.loads((P/'audits/handoff-plan.json').read_text())
    assert sha(plan['h1_checkpoint']['path'])==plan['h1_checkpoint']['sha256']
    assert "completed(SOURCE,'scf-h16-local-direct-on')" in (C/'dispatch.py').read_text()
    assert not (C/'queue-release.json').exists()
    old=C/'h1-launch.json';archive=C/'h1-launch.before-h16-local-20261103.json'
    assert old.exists() and not archive.exists();old.rename(archive)
    shutil.copy2(P/'audits/handoff-plan.json',C/'plan.json')
    # Preserve the previous blocked/paused status in chain-before; deliberately
    # reset its terminal latch for this newly authorized priority/order.
    tmp=C/'status.h16-local.tmp';tmp.write_text(json.dumps(dict(stage='waiting_h16_local_training_and_tests',unix=time.time()),indent=2)+'\n');tmp.replace(C/'status.json')
    dest=C/'PAUSE_AFTER_EPOCH.released-for-h16-local-wait-20261103'
    assert not dest.exists();marker.rename(dest)
subprocess.run(['/data3/syq/mono-oidn-official-20260918/env/bin/python',str(C/'dispatch.py')],check=True)
status=json.loads((C/'status.json').read_text());assert status['stage']=='waiting_h16_local_training_and_tests'
(P/'audits/handoff-enabled.json').write_text(json.dumps(dict(complete=True,cron_period_minutes=2,chain=str(C),order=plan['order'],status=status,unix=time.time()),indent=2)+'\n')
print(status)
