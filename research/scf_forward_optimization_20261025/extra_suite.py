import os,sys,json,subprocess,time
from pathlib import Path
P=Path(__file__).resolve().parent
for name,graph in [('baseline',True),('fused',False),('fused-compiled',False),('fused-compiled',True),('compiled',True)]:
    label='extra-'+name+('-graph' if graph else '')
    (P/'status.json').write_text(json.dumps(dict(stage='extra_candidate',current=label,unix=time.time()))+'\n')
    command=[sys.executable,str(P/'validate_bench.py'),'--variant',name,'--tag','extra']+(['--graph'] if graph else [])
    with (P/(label+'.log')).open('w') as log:
        r=subprocess.run(command,env=os.environ,stdout=log,stderr=subprocess.STDOUT,timeout=1200)
    print(label,r.returncode,flush=True)
(P/'status.json').write_text(json.dumps(dict(stage='extra_complete',unix=time.time()))+'\n')
