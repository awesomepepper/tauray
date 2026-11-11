"""Append only the new experiment's cron entry after immutable CPU approval."""
from pathlib import Path
import hashlib,json,subprocess,time
P=Path(__file__).resolve().parent
TAG='scf-h2-after-pa-vw-20261024'
assert json.loads((P/'audits/frozen.json').read_text())['complete']
assert json.loads((P/'status.json').read_text())['stage']=='waiting_for_pa_vw_train_and_tests'
old=subprocess.check_output(['crontab','-l'],text=True)
assert TAG not in old and not (P/'audits/crontab-before.txt').exists()
line=f'*/2 * * * * NUMPY_MADVISE_HUGEPAGE=0 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 /data3/syq/mono-oidn-official-20260918/env/bin/python {P}/workflow.py tick >> {P}/logs/cron.log 2>&1 # {TAG}'
(P/'audits/crontab-before.txt').write_text(old)
assert subprocess.check_output(['crontab','-l'],text=True)==old
new=old.rstrip()+'\n'+line+'\n'
subprocess.run(['crontab','-'],input=new,text=True,check=True)
assert subprocess.check_output(['crontab','-l'],text=True)==new
(P/'audits/crontab-after.txt').write_text(new)
(P/'audits/schedule.json').write_text(json.dumps(dict(installed=time.time(),interval_minutes=2,line=line,
    predecessor='PA-VW on/off training plus original four-cohort evaluations complete',
    sequence='fullframe DDP smoke/resume/eval, fresh on2000/test, fresh off2000/test',
    workflow_sha256=hashlib.sha256((P/'workflow.py').read_bytes()).hexdigest()),indent=2)+'\n')
print(line)
