from pathlib import Path
import subprocess,json,time
P=Path(__file__).resolve().parent
TAG='scf-h4-localskip-after-h8-20261028'
PY='/data3/syq/mono-oidn-official-20260918/env/bin/python'
assert json.loads((P/'audits/frozen.json').read_text())['complete']
res=subprocess.run(['crontab','-l'],capture_output=True,text=True)
assert res.returncode in (0,1)
old=res.stdout if res.returncode==0 else ''
line=f'*/2 * * * * PYTHONDONTWRITEBYTECODE=1 NUMPY_MADVISE_HUGEPAGE=0 {PY} {P}/workflow.py tick >> {P}/logs/cron.log 2>&1 # {TAG}'
existing=[s for s in old.splitlines() if s.endswith('# '+TAG)]
assert not existing or existing==[line],existing
backup=P/'audits/crontab-before.txt'
if not backup.exists():backup.write_text(old)
if not existing:
    subprocess.run(['crontab','-'],input=old.rstrip()+'\n'+line+'\n',text=True,check=True)
after=subprocess.check_output(['crontab','-l'],text=True)
assert line in after.splitlines()
assert [s for s in after.splitlines() if not s.endswith('# '+TAG)]==old.rstrip().splitlines()
(P/'audits/schedule.json').write_text(json.dumps(dict(installed=True,line=line,unix=time.time(),backup=str(backup)),indent=2)+'\n')
print(line)
