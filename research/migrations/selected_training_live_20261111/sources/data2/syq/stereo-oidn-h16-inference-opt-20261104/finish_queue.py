"""Sequential baseline after the main queue; never starts a second GPU0 job."""
import subprocess,time,json,sys
from pathlib import Path
P=Path(__file__).resolve().parent
def main():
 while True:
  s=json.loads((P/'main-status.json').read_text())
  if s.get('finished'):break
  time.sleep(15)
 if not s.get('complete'):
  # One separately retained retry per failed case after reviewed harness fixes.
  groups={}
  for scene,model,mode in s['failures']:groups.setdefault((scene,mode),[]).append(model)
  for (scene,mode),models in groups.items():
   args=[sys.executable,str(P/'run.py'),'--group','main-retry-'+scene,'--models',*models,'--modes',mode,'--scenes',scene]
   with (P/f'retry-{scene}.log').open('w') as f:subprocess.run(args,stdout=f,stderr=subprocess.STDOUT,check=True)
   retry=json.loads((P/f'main-retry-{scene}-status.json').read_text())
   if not retry.get('complete'):
    print('Retry still failed; inspect before continuing.',flush=True);return
 args=[sys.executable,str(P/'run.py'),'--group','baseline','--models','h16','h16-local','--modes','original','--scenes','kitchen','bathroom','living-room-2','modern-hall','staircase','bathroom2','living-room']
 with (P/'baseline.log').open('w') as f:subprocess.run(args,stdout=f,stderr=subprocess.STDOUT,check=True)
 subprocess.run([sys.executable,str(P/'report.py')],check=True)
 subprocess.run([sys.executable,str(P/'finalize.py')],check=True)
 print('Reports refreshed; inspect complete flag and all quality gates.',flush=True)
if __name__=='__main__':main()
