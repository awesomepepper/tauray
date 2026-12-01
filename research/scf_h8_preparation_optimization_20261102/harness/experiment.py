import os,sys,importlib.util,json,time,gc,socket,array,contextlib
from pathlib import Path
P=Path(__file__).resolve().parent;OLD=Path('/data2/syq/stereo-oidn-h8-optimized-fullframe-20261102')
spec=importlib.util.spec_from_file_location('h8_base',OLD/'bench_common.py');base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
t=base.t;np=base.np;bridge=base.bridge;read=base.read;write=base.write;Meter=base.Meter
schedule=__import__('scf_optimized.inference_schedule',fromlist=['CameraUpdater'])
spec=importlib.util.spec_from_file_location('routing_before',P/'routing_baseline.py');routing_before=importlib.util.module_from_spec(spec);spec.loader.exec_module(routing_before)
for key,sub in [('TORCHINDUCTOR_CACHE_DIR','cache'),('TMPDIR','tmp'),('TRITON_CACHE_DIR','triton')]:
 (P/sub).mkdir(exist_ok=True);os.environ[key]=str(P/sub)
MODES=('baseline','camera','writeback','combined','scheduled','ratio','all','deferred','affinity','threads1','telemetry')
class Pipeline(base.Pipeline):
 def __init__(self,h,w,mode):
  super().__init__(h,w);self.mode=mode
  if mode not in ('ratio','all','deferred','affinity','threads1','telemetry'):self.ad.dispatch=routing_before.H8RoutingForward(self.ad,self.ad.routing)
  self.camera=schedule.CameraUpdater(t.device('cuda',0),compiled=True,fast_pack=True)
 def prepare(self,a,cameras,m,original=False):
  if self.mode not in ('camera','combined','scheduled','all','deferred','affinity','threads1','telemetry'):return super().prepare(a,cameras,m,original)
  p=self.p;m.run('prepare.camera',self.camera,p,cameras)
  v=m.run('prepare.visibility',self.vis,a['depth'],a['flat_normal'],a['material'],a['key'],p.ip64,p.iv64,p.pv64,p.xx,p.yy)
  grid,valid,z=m.run('prepare.geometry',self.geom,a['depth'][None,:,:,4::8,4::8],p.ip,p.iv,p.cp,p.cv,p.raw_xy,p.feature_clip)
  g=base.c.SCFGeometry({8:base.c.SCFLevel(grid,valid,z,v)},(p.h,p.w),center_size=(p.h,p.w+1024))
  color=m.run('prepare.clean',p.clean,a['color']);exp=m.run('prepare.exposure',self.ad.front.exposure,color)
  x=m.run('prepare.pu_pack',self.ad.front.pack,color,a['albedo'],a['normal'],exp)
  return x,exp,g
 def parity(self,a,cameras,scene=None,pose=None):
  # Compare this round against the previous optimized pipeline, not a new
  # architecture/weight/precision. Check exact network inputs and all geometry.
  mode=self.mode;self.mode='baseline';b=self.prepare(a,cameras,Meter());cv=self.p.cv.clone();cp=self.p.cp.clone()
  self.mode=mode;o=self.prepare(a,cameras,Meter())
  equal=dict(input=t.equal(b[0],o[0]),exposure=t.equal(b[1],o[1]),cv=t.equal(cv,self.p.cv),cp=t.equal(cp,self.p.cp))
  for k in ('grid','valid','center_depth','visibility'):equal[k]=t.equal(getattr(b[2].levels[8],k),getattr(o[2].levels[8],k))
  assert all(equal.values()),equal
  result=dict(passed=True,exact=equal,scope='Exact previous-optimized network inputs/geometry; network weights and code unchanged. Previous H8-vs-eager HDR warning remains.')
  if scene is not None:
   mf,_=base.c.cohort('kitchen' if scene=='kitchen' else 'oldnoise')
   sample=next(v for v in read(mf)['samples'] if v['scene']==scene and v['pose_id']==pose)
   rec=sample['static_archive'];assert base.sha(rec['path'])==rec['sha256']
   ready=read(base.c.OUT/'geometry-index.json')['samples'][sample['id']]['ready'];assert base.sha(ready['path'])==ready['sha256']
   identity=read(ready['path'])['identity']['cameras']
   assert all(cameras[e][k]==identity[e][k] for e in ('left','right') for k in ('projection','inverse_projection','view','inverse_view'))
   with np.load(rec['path']) as z:target=t.from_numpy(z['target'].copy()).cuda().float().clamp_min(0)
   ref_fn=routing_before.H8RoutingForward(self.ad,self.ad.routing);vals={'before':[],'after':[]}
   for i in range(8):
    with t.autocast('cuda',dtype=t.float16):yb=ref_fn(b[0],b[2]);yo=self.run(o,Meter())
    hb=self.ad.native.inverse(yb[0],b[1]);ho=self.ad.native.inverse(yo[0],o[1])
    assert t.isfinite(hb).all() and t.isfinite(ho).all()
    for label,hdr in [('before',hb),('after',ho)]:vals[label].append([float((hdr[e].double()-target[e].double()).square().mean().sqrt()) for e in range(2)])
   bm=base.metrics(hb,target);om=base.metrics(ho,target)
   for e in range(2):bm[e]['hdr_rmse']=float(np.mean(np.asarray(vals['before'])[:,e]));om[e]['hdr_rmse']=float(np.mean(np.asarray(vals['after'])[:,e]))
   delta=[dict(hdr_relative=y['hdr_rmse']/x['hdr_rmse']-1,psnr_delta=y['psnr']-x['psnr'],ssim_delta=y['ssim']-x['ssim']) for x,y in zip(bm,om)]
   guard=all(d['hdr_relative']<.005 and d['psnr_delta']>-.01 and d['ssim_delta']>-.0001 for d in delta)
   result.update(before=bm,after=om,delta=delta,repeats=vals,target=rec,camera_identity_checked=True,strict_hdr_warning=any(abs(d['hdr_relative'])>.001 for d in delta),quality_guard_passed=guard)
  return result
