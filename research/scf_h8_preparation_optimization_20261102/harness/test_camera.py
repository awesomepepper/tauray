import os,sys,json,copy,time,types,importlib
from pathlib import Path
import numpy as np
import torch as t
P=Path(__file__).resolve().parent;R=Path('/data2/syq/code/tauray-stereo-oidn-rig-replay-data/research/stereo_oidn/stereo_oidn')
pkg=types.ModuleType('opt');pkg.__path__=[str(R)];sys.modules['opt']=pkg
new=importlib.import_module('opt.inference_schedule');old=importlib.import_module('opt.inference_geometry')
@t.inference_mode()
def main():
 t.backends.cuda.matmul.allow_tf32=False;t.backends.cudnn.allow_tf32=False
 c=json.loads(Path('/data2/syq/stereo-oidn-h8-optimized-fullframe-20261102/live/staircase-p00-scf-h8-wide/quality-cameras.json').read_text())
 from types import SimpleNamespace
 def state():return SimpleNamespace(h=1760,w=1680,padding=512,raw_xy=t.empty(0,device='cuda'),camera_updates=0)
 p=state();q=state();results={}
 rng=np.random.default_rng(712)
 cams=[]
 for i in range(64):
  z=copy.deepcopy(c)
  for e in ('left','right'):
   a=rng.normal(0,.1);b=rng.normal(0,.1);rx=np.array([[1,0,0],[0,np.cos(a),-np.sin(a)],[0,np.sin(a),np.cos(a)]]);ry=np.array([[np.cos(b),0,np.sin(b)],[0,1,0],[-np.sin(b),0,np.cos(b)]])
   iv=np.asarray(z[e]['inverse_view']).reshape(4,4).T.copy();iv[:3,:3]=rx@ry@iv[:3,:3];iv[:3,3]+=rng.normal(0,.03,3)
   z[e]['inverse_view']=iv.T.reshape(-1).tolist();z[e]['view']=np.linalg.inv(iv).T.reshape(-1).tolist()
  cams.append(z)
 for compiled,fast in ((False,False),(True,False),(True,True)):
  fn=new.CameraUpdater(t.device('cuda',0),compiled=compiled,fast_pack=fast);diff=[];same=True
  for z in cams:
   old.update_camera(p,z);info=fn(q,z)
   for field in ('ip','iv','cp','cv','ip64','iv64','pv64'):
    same &= t.equal(getattr(p,field),getattr(q,field));diff.append(float((getattr(p,field)-getattr(q,field)).abs().max()))
   assert info.item()==0
  t.cuda.synchronize();start=time.perf_counter()
  for z in cams:fn(q,z)
  t.cuda.synchronize()
  key=f'compiled={compiled},fast_pack={fast}'
  results[key]=dict(equal=same,max_difference=max(diff),wall_ms=(time.perf_counter()-start)*1000/len(cams))
  print(key,results[key],flush=True)
 t.cuda.synchronize();start=time.perf_counter()
 for z in cams:old.update_camera(p,z)
 t.cuda.synchronize();results['baseline']=dict(wall_ms=(time.perf_counter()-start)*1000/len(cams))
 (P/'camera-dynamic-tests.json').write_text(json.dumps(results,indent=2)+'\n');print(results['baseline'])
if __name__=='__main__':main()
