import os,sys,json,subprocess,time,argparse
from pathlib import Path
P=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--tag',default='screen');p.add_argument('--variants',default='compiled,fused,fused-pad,split,split-pad');p.add_argument('--multi',action='store_true');p.add_argument('--scene',default='kitchen');p.add_argument('--pose',default='p00');a=p.parse_args()
cases=[(s,p) for s in ('kitchen','bathroom','living-room') for p in ('p00','p08')] if a.multi else [(a.scene,a.pose)]
for i,(scene,pose) in enumerate(cases):
    variants=a.variants.split(',');variants=variants if i%2==0 else variants[::-1]
    for variant in variants:
        label=f'{a.tag}-{scene}-{pose}-{variant}'
        output=P/'results'/(label+'.json')
        if output.exists() and json.loads(output.read_text()).get('complete'):
            print('PRESERVED',label,flush=True);continue
        (P/'status.json').write_text(json.dumps(dict(stage='running',current=label,unix=time.time()))+'\n')
        command=[sys.executable,str(P/'experiment.py'),'--variant',variant,'--scene',scene,'--pose',pose,'--tag',a.tag]
        with (P/(label+'.log')).open('w') as log:
            r=subprocess.run(command,env=os.environ,stdout=log,stderr=subprocess.STDOUT,timeout=1200)
        print(label,r.returncode,flush=True)
        if r.returncode:raise RuntimeError(label)
(P/'status.json').write_text(json.dumps(dict(stage='suite_complete',tag=a.tag,unix=time.time()))+'\n')
