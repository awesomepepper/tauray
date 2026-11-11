import os,sys,subprocess,json
from pathlib import Path
P=Path(__file__).resolve().parent
for scene in ('kitchen','bathroom','living-room'):
    for pose in ('p00','p08'):
        d=json.loads((P/'results'/f'final-{scene}-{pose}-aligned+encode.json').read_text())
        assert d['complete'] and d['quality_pass'],(scene,pose)
for label,cmd in [
    ('graph-baseline',[str(P/'graph_bench.py'),'--blocks','baseline']),
    ('graph-aligned-encode',[str(P/'graph_bench.py'),'--blocks','aligned-encode']),
    ('profile-selected',[str(P/'profile_selected.py'),'--variant','aligned+encode']),
]:
    with (P/(label+'.log')).open('w') as f:
        p=subprocess.run([sys.executable,*cmd],stdout=f,stderr=subprocess.STDOUT,env=os.environ,timeout=1200)
    print(label,p.returncode,flush=True)
    if p.returncode:raise RuntimeError(label)
subprocess.run([sys.executable,str(P/'summarize.py'),'--candidate','aligned+encode'],check=True)
