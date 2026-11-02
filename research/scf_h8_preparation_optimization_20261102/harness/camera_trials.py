import os,sys,time,json,importlib.util
from pathlib import Path
import torch as t
P=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('baseline',P/'camera_baseline.py');old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
def midpoint(iv):
 r=iv[...,:3,:3].float();u,s,vh=t.linalg.svd(r.mean(1))
 correction=t.eye(3,device=u.device).expand(len(u),-1,-1).clone();correction[:,-1,-1]=t.linalg.det(u@vh)
 pose=t.eye(4,device=u.device).expand(len(u),-1,-1).clone();pose[:,:3,:3]=u@correction@vh;pose[:,:3,3]=iv[:,:,:3,3].float().mean(1)
 return t.linalg.inv_ex(pose,check_errors=False)
@t.inference_mode()
def main():
 t.backends.cuda.matmul.allow_tf32=False;t.backends.cudnn.allow_tf32=False
 d=Path('/data2/syq/stereo-oidn-h8-optimized-fullframe-20261102/live/staircase-p00-scf-h8-wide');c=json.loads((d/'quality-cameras.json').read_text())
 from types import SimpleNamespace
 p=SimpleNamespace(h=1760,w=1680,padding=512,raw_xy=t.empty(0,device='cuda'),camera_updates=0)
 old.update_camera(p,c);ref=p.cv.clone()
 compiled=t.compile(midpoint,fullgraph=True,options={'triton.cudagraphs':False,'max_autotune':False})
 results={}
 for name,fn in [('inv_ex_eager',midpoint),('compiled',compiled)]:
  try:
   for i in range(4):cv,info=fn(p.iv)
   t.cuda.synchronize();start=time.perf_counter()
   for i in range(100):cv,info=fn(p.iv)
   t.cuda.synchronize()
   results[name]=dict(equal=t.equal(ref,cv),max_difference=float((ref-cv).abs().max()),info=info.tolist(),wall_ms=(time.perf_counter()-start)*10)
  except Exception as e:results[name]=dict(error=str(e))
  print(name,results[name],flush=True)
 (P/'camera-trials.json').write_text(json.dumps(results,indent=2)+'\n')
if __name__=='__main__':main()
