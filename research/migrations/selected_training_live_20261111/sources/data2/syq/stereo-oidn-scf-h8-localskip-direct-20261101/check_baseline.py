from pathlib import Path
import sys,runpy,json,time
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P/'code'))
m=runpy.run_path(str(P/'test_baseline.py'));passed=[]
for name,f in m.items():
    if name.startswith('test_'):
        f();passed.append(name);print('PASS',name,flush=True)
(P/'audits/baseline-tests.json').write_text(json.dumps(dict(complete=True,tests=passed,skipped=0,unix=time.time()),indent=2)+'\n')
