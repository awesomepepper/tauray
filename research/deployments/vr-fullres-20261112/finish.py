import json,time,subprocess,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[3];RAW=ROOT/'outputs/vr-fullres-20261112'
while True:
 p=RAW/'status.json'
 if p.exists():
  s=json.loads(p.read_text())
  if s['phase']=='failed':raise RuntimeError(s)
  if s['phase']=='complete':break
 time.sleep(10)
subprocess.run([sys.executable,str(HERE/'process.py')],check=True)
