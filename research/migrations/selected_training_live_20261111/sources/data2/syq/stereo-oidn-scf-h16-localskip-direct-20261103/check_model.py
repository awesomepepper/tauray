from pathlib import Path
import sys,runpy,json,time
P=Path(__file__).resolve().parent
R=Path('/data2/syq/code/tauray-stereo-oidn-rig-replay-data/research/stereo_oidn')
repo='--repo' in sys.argv;sys.path.insert(0,str(R if repo else P/'code'))
m=runpy.run_path(str(P/'test_model.py'));tests=[]
for name,f in m.items():
    if name.startswith('test_'):f();tests.append(name);print('PASS',name,flush=True)
(P/'audits'/('repo-model-tests.json' if repo else 'model-tests.json')).write_text(json.dumps(dict(complete=True,skipped=0,
    tests=tests,python=sys.executable,unix=time.time(),imported=sys.modules['stereo_oidn.scf_h16_localskip_model'].__file__),indent=2)+'\n')
