import os,sys,json,subprocess,time
from pathlib import Path
P=Path(__file__).resolve().parent
cases=[('gather',False),('gather-fusion',False),('channels-last',False),('baseline',True),('compiled',False),('compiled',True)]
for name,graph in cases:
    label=name+('-graph' if graph else '')
    (P/'status.json').write_text(json.dumps(dict(stage='candidate',current=label,unix=time.time()))+'\n')
    command=[sys.executable,str(P/'probe.py'),'--variant',name]+(['--graph'] if graph else [])
    with (P/(label+'.log')).open('w') as log:
        r=subprocess.run(command,env=os.environ,stdout=log,stderr=subprocess.STDOUT,timeout=1200)
    print(label,r.returncode,flush=True)
(P/'status.json').write_text(json.dumps(dict(stage='candidates_complete',unix=time.time()))+'\n')
