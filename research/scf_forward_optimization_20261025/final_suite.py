import os,sys,json,subprocess,time
from pathlib import Path
P=Path(__file__).resolve().parent
cases=[(s,p) for s in ('kitchen','bathroom','living-room') for p in ('p00','p08')]
for i,(scene,pose) in enumerate(cases):
    variants=['baseline','compiled'] if i%2==0 else ['compiled','baseline']
    for variant in variants:
        label=f'final-{scene}-{pose}-{variant}'
        existing=P/'validation'/(label+'.json')
        if existing.exists() and json.loads(existing.read_text()).get('complete'):
            print(label,'already complete, preserved',flush=True)
            continue
        (P/'status.json').write_text(json.dumps(dict(stage='final_validation',current=label,unix=time.time()))+'\n')
        command=[sys.executable,str(P/'validate_bench.py'),'--variant',variant,'--scene',scene,'--pose',pose,'--tag','final']
        with (P/(label+'.log')).open('w') as log:
            r=subprocess.run(command,env=os.environ,stdout=log,stderr=subprocess.STDOUT,timeout=1200)
        print(label,r.returncode,flush=True)
        if r.returncode:
            (P/'status.json').write_text(json.dumps(dict(stage='blocked',failed=label,reason='See individual log; GPU availability must be checked before retry',unix=time.time()))+'\n')
            raise RuntimeError(label)
(P/'status.json').write_text(json.dumps(dict(stage='final_complete',unix=time.time()))+'\n')
