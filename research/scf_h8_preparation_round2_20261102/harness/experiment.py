import os,sys,importlib.util,json,time,gc,socket,array,contextlib
from pathlib import Path
P=Path(__file__).resolve().parent;PREV=Path('/data2/syq/stereo-oidn-h8-prep-opt-20261102')
spec=importlib.util.spec_from_file_location('round1',PREV/'experiment.py');prior=importlib.util.module_from_spec(spec);spec.loader.exec_module(prior)
base=prior.base;t=base.t;np=base.np;bridge=base.bridge;read=base.read;write=base.write;Meter=base.Meter;schedule=prior.schedule
import importlib
cache=importlib.import_module('scf_optimized.inference_camera_cache');front=importlib.import_module('scf_optimized.inference_frontend')
for key,sub in [('TORCHINDUCTOR_CACHE_DIR','cache'),('TMPDIR','tmp'),('TRITON_CACHE_DIR','triton')]:
 (P/sub).mkdir(exist_ok=True);os.environ[key]=str(P/sub)
MODES=('baseline','camera','raw','both','fresh','cpu','cpufresh','fixedfresh','ordered','fastfresh','rt')
class Pipeline(prior.Pipeline):
 def __init__(self,h,w,mode):
  super().__init__(h,w,'telemetry');self.variant=mode
  self.old_camera=self.camera;self.cached_camera=cache.ExactCameraCache(t.device('cuda',0),cpu=mode in ('cpu','cpufresh','fixedfresh','ordered','fastfresh'),fixed_views=mode in ('fixedfresh','ordered','fastfresh'),fast_pack=mode=='fastfresh')
  self.old_vis=self.vis;self.fixed_vis=base.geo.Visibility(P/'build/libvisibility_h8.so',scale=8)
  self.raw_front=front.RawFront(self.ad.front.scale,True,P/'build/libfrontend.so')
 def prepare(self,a,cameras,m,original=False):
  p=self.p;v=self.variant
  camera=self.old_camera if v in ('baseline','raw') else self.cached_camera
  if v in ('fresh','cpufresh','fixedfresh','ordered','fastfresh'):camera.signature=None
  if v=='ordered':
   # Input transforms do not depend on camera metadata. Queue them first so
   # GPU work can overlap CPU validation/SVD, on the SAME stream and frame.
   exp=m.run('prepare.exposure',self.raw_front.exposure,a['color'])
   x=m.run('prepare.pu_pack',self.raw_front.pack,a['color'],a['albedo'],a['normal'],exp)
  m.run('prepare.camera',camera,p,cameras)
  visibility=m.run('prepare.visibility',self.old_vis if v=='baseline' else self.fixed_vis,a['depth'],a['flat_normal'],a['material'],a['key'],p.ip64,p.iv64,p.pv64,p.xx,p.yy)
  grid,valid,z=m.run('prepare.geometry',self.geom,a['depth'][None,:,:,4::8,4::8],p.ip,p.iv,p.cp,p.cv,p.raw_xy,p.feature_clip)
  g=base.c.SCFGeometry({8:base.c.SCFLevel(grid,valid,z,visibility)},(p.h,p.w),center_size=(p.h,p.w+1024))
  if v=='ordered':return x,exp,g
  if v in ('raw','both','fresh','cpu','cpufresh','fixedfresh','fastfresh'):
   color=a['color'];f=self.raw_front
  else:color=m.run('prepare.clean',p.clean,a['color']);f=self.ad.front
  exp=m.run('prepare.exposure',f.exposure,color);x=m.run('prepare.pu_pack',f.pack,color,a['albedo'],a['normal'],exp)
  return x,exp,g
 def parity(self,a,cameras,scene,pose):
  variant=self.variant;self.variant='baseline';b=self.prepare(a,cameras,Meter());cv=self.p.cv.clone();cp=self.p.cp.clone()
  self.variant=variant;o=self.prepare(a,cameras,Meter())
  equal=dict(input=t.equal(b[0],o[0]),exposure=t.equal(b[1],o[1]),cv=t.equal(cv,self.p.cv),cp=t.equal(cp,self.p.cp))
  for k in ('grid','valid','center_depth','visibility'):equal[k]=t.equal(getattr(b[2].levels[8],k),getattr(o[2].levels[8],k))
  geometry_max={k:float((getattr(b[2].levels[8],k)-getattr(o[2].levels[8],k)).abs().max()) for k in ('grid','valid','center_depth','visibility')}
  if variant in ('cpu','cpufresh','fixedfresh','ordered','fastfresh'):
   assert all(equal[k] for k in ('input','exposure','cp','valid','visibility')) and geometry_max['grid']<1e-4,dict(equal=equal,max=geometry_max)
  else:assert all(equal.values()),equal
  mf,_=base.c.cohort('kitchen' if scene=='kitchen' else 'oldnoise');sample=next(v for v in read(mf)['samples'] if v['scene']==scene and v['pose_id']==pose)
  rec=sample['static_archive'];assert base.sha(rec['path'])==rec['sha256']
  ready=read(base.c.OUT/'geometry-index.json')['samples'][sample['id']]['ready'];assert base.sha(ready['path'])==ready['sha256']
  identity=read(ready['path'])['identity']['cameras'];assert all(cameras[e][k]==identity[e][k] for e in ('left','right') for k in ('projection','inverse_projection','view','inverse_view'))
  with np.load(rec['path']) as z:target=t.from_numpy(z['target'].copy()).cuda().float().clamp_min(0)
  vals={'before':[],'after':[]}
  for i in range(8):
   yb=self.run(b,Meter());yo=self.run(o,Meter());hb=self.ad.native.inverse(yb[0],b[1]);ho=self.ad.native.inverse(yo[0],o[1])
   assert t.isfinite(hb).all() and t.isfinite(ho).all()
   for label,hdr in [('before',hb),('after',ho)]:vals[label].append([float((hdr[e].double()-target[e].double()).square().mean().sqrt()) for e in range(2)])
  bm=base.metrics(hb,target);om=base.metrics(ho,target)
  for e in range(2):bm[e]['hdr_rmse']=float(np.mean(np.asarray(vals['before'])[:,e]));om[e]['hdr_rmse']=float(np.mean(np.asarray(vals['after'])[:,e]))
  delta=[dict(hdr_relative=y['hdr_rmse']/x['hdr_rmse']-1,psnr_delta=y['psnr']-x['psnr'],ssim_delta=y['ssim']-x['ssim']) for x,y in zip(bm,om)]
  guard=all(d['hdr_relative']<.005 and d['psnr_delta']>-.01 and d['ssim_delta']>-.0001 for d in delta)
  return dict(passed=True,exact=equal,geometry_max=geometry_max,before=bm,after=om,delta=delta,repeats=vals,target=rec,camera_identity_checked=True,strict_hdr_warning=any(abs(d['hdr_relative'])>.001 for d in delta),quality_guard_passed=guard)
