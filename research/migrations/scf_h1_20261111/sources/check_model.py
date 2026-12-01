"""Run every H->H test without optional pytest or skipped initialization."""
from pathlib import Path
import sys,importlib.util,json,time
P=Path(__file__).resolve().parent
repo='--repo' in sys.argv
R=Path('/data2/syq/code/tauray-stereo-oidn-rig-replay-data/research/stereo_oidn')
sys.path.insert(0,str(R if repo else P/'code'))
spec=importlib.util.spec_from_file_location('checks',R/'tests/test_scf_h1_oidn.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
tests=[]
for name in sorted(n for n in vars(m) if n.startswith('test_')):
    getattr(m,name)();tests.append(name);print('PASS',name,flush=True)
if not repo:
    import torch
    x,g=m.example(wide=True);net=m.H1StereoCenterFusionOIDN()
    y,d=net(x,g,return_debug=True)
    assert d['center_feature'].shape[-2:]==(64,80) and y.shape==x[:,:,:3].shape
    y.square().mean().backward();assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
    tests.append('widecanvas_forward_backward')
result=dict(complete=True,skipped=0,tests=tests,python=sys.executable,unix=time.time(),imported=sys.modules['stereo_oidn.scf_h1_model'].__file__)
(P/'audits'/('repo-model-tests.json' if repo else 'model-tests.json')).write_text(json.dumps(result,indent=2)+'\n')
