import sys,os,importlib.util,struct,time
from pathlib import Path
import numpy as np
import torch as t
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from run import ROOT,REPO,HERE,OUT,SCENES,read,write
model=sys.argv[1]
os.environ['SCF_BENCH_MODEL']='scf-'+model.lower()+'-on' if model!='RT Balanced' else 'scf-h16-on'
os.environ['SCF_H16_OPT']='1'
sys.path.insert(0,str(REPO/'tools'))
def module(path):
 spec=importlib.util.spec_from_file_location('preview_experiment',path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
paths={'H1':'scf-h1-native-opt-20261111','H4':'scf-h4-layout-opt-20261111','H8':'scf-common-opt-20261111','H16':'scf-h16-nsight-20261111','H2':'rtx4090-benchmark','RT Balanced':'rtx4090-benchmark'}
e=module(REPO/'research/deployments'/paths[model]/'experiment.py')
def exr(path,n):
 import OpenEXR,Imath
 f=OpenEXR.InputFile(str(path));h=f.header();win=h['dataWindow'];w=win.max.x-win.min.x+1;he=win.max.y-win.min.y+1
 names=[k for k in ['R','G','B','A','Y'] if k in h['channels']][:n]
 assert len(names)==n
 out=np.stack([np.frombuffer(raw,dtype='<f4').reshape(he,w) for raw in f.channels(names,Imath.PixelType(Imath.PixelType.FLOAT))]);f.close();return out

GPU_INPUTS={}
def to_device(arrays):
 for k,v in arrays.items():
  cpu=t.from_numpy(np.ascontiguousarray(v))
  if k not in GPU_INPUTS:GPU_INPUTS[k]=t.empty_like(cpu,device='cuda')
  GPU_INPUTS[k].copy_(cpu)
 return GPU_INPUTS
def load(folder,row):
 cachefile=folder.parent/f"frame-{row['frame']:03d}/inputs.npz"
 if cachefile.exists():
  with np.load(cachefile) as cached:return to_device({k:cached[k] for k in cached.files})
 mapping={'color':('beauty',3),'albedo':('albedo',3),'normal':('shading_normal',3),'flat_normal':('flat_normal',3),'depth':('depth',1),'material':('material',4)}
 arrays={k:np.stack([exr(folder/row['files'][eye][src],ch) for eye in ['left','right']]) for k,(src,ch) in mapping.items()}
 keys=[]
 for eye in ['left','right']:
  raw=(folder/row['files'][eye]['surface_key']).read_bytes();offset=struct.unpack_from('<I',raw,12)[0]
  keys.append(np.frombuffer(raw,dtype='<i4',offset=offset).reshape(1760,1680,2).transpose(2,0,1).copy())
 arrays['key']=np.stack(keys)
 with cachefile.with_suffix('.npz.tmp').open('wb') as f:np.savez(f,**arrays)
 cachefile.with_suffix('.npz.tmp').replace(cachefile)
 return to_device(arrays)
def save_png(value,path,exposure):
 x=np.maximum(value.transpose(1,2,0),0)*exposure;x=x/(1+x);x=np.where(x<=.0031308,x*12.92,1.055*x**(1/2.4)-.055)
 Image.fromarray(np.uint8(np.clip(x*255+.5,0,255))).save(path,compress_level=1)
def export(result,noisy,dst,tag,done,exposure,metadata):
 np.save(dst/f'{tag}.npy',result)
 for i,eye in enumerate(['left','right']):
  save_png(result[i],dst/f'{tag}-{eye}.png',exposure)
  if noisy is not None and not (dst/f'Noisy-{eye}.png').exists():save_png(noisy[i],dst/f'Noisy-{eye}.png',exposure)
 write(done,metadata)
@t.inference_mode()
def main():
 pool=ThreadPoolExecutor(max_workers=2);pending=deque()
 (e.base.rt if model=='H1' else e.rt).setup()
 pipe=e.rt.Native('rt-balanced',1760,1680) if model=='RT Balanced' else e.Pipeline(1760,1680) if model=='H1' else e.Pipeline(1760,1680,'optimized')
 for scene in SCENES:
  folder=OUT/scene/'capture';manifest=read(OUT/scene/'preview-manifest.json')
  for row in manifest['frames']:
   dst=OUT/scene/f"frame-{row['frame']:03d}";dst.mkdir(exist_ok=True)
   tag=model.replace(' ','-');done=dst/f'{tag}.json'
   if done.exists():continue
   started=time.monotonic();a=load(folder,row);loaded=time.monotonic()
   expfile=OUT/scene/'display.json'
   if not expfile.exists():
    rgb=a['color'].cpu().numpy();lum=(rgb*np.array([.2126,.7152,.0722])[None,:,None,None]).sum(1)
    exposure=.8/max(float(np.quantile(lum,.95)),1e-5)
    write(expfile,dict(exposure=exposure,transform='fixed per-scene exposure; Reinhard then sRGB',based_on_frame=row['frame']))
   exposure=read(expfile)['exposure']
   if model=='RT Balanced':pipe.prepare(a);y=pipe.forward()
   else:
    p=pipe.prepare(a,row['cameras'],e.Meter());z=pipe.run(p,e.Meter());native=pipe.native if model=='H1' else pipe.ad.native;y=native.inverse(z[0],p[1])
   assert t.isfinite(y).all(),(scene,model,row['frame'])
   result=y.float().cpu().numpy();inferred=time.monotonic()
   noisy=a['color'].cpu().numpy() if not (dst/'Noisy-left.png').exists() else None
   pending.append(pool.submit(export,result,noisy,dst,tag,done,exposure,dict(model=model,frame=row['frame'],finite=True,source=pipe.metadata,geometry='recomputed from current captured AOV and cameras',reference_quality_gate=False,scope='visual preview only')))
   if len(pending)>=3:pending.popleft().result()
   print(scene,row['frame'],dict(load_s=round(loaded-started,2),infer_s=round(inferred-loaded,2),export='queued'),flush=True)
 while pending:pending.popleft().result()
 pool.shutdown()
 if model=='RT Balanced':pipe.close()
if __name__=='__main__':main()
