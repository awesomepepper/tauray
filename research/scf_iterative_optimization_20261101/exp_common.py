import os,sys,json,importlib.util
from pathlib import Path
P=Path(__file__).resolve().parent
R=Path('/data2/syq/code/tauray-stereo-oidn-rig-replay-data')
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
prior=module('routing_screen','/data2/syq/stereo-oidn-routing-opt-20261101/screen.py')
r=prior.r;t=r.torch;e=r.e;old=r.old;np=e.np
prep=r.prior.seven_prep
route=prior.route_module
def write(path,data):Path(path).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
def adapter(net,native):
    a=prior.adapter(net,native,None,'base')
    return route.H4RoutingForward(a,route.Routing(library='/data2/syq/stereo-oidn-routing-opt-20261101/librepo-routing.so'))
def assert_paused():
    pause=json.loads((P/'training-paused.json').read_text())
    assert Path(pause['training'],'PAUSE_AFTER_EPOCH').exists()
def setup():assert_paused();old.setup()
