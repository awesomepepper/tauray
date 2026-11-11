import os, sys, json, hashlib, importlib, importlib.util, types, time
from pathlib import Path
P=Path('/ssd7/syq/stereo-oidn-migration')
R=Path('/ssd7/syq/stereo-oidn-migration/repo')
REGISTRY={'high-ft-on': ('/ssd7/syq/stereo-oidn-migration/repo/research/deployments/rtx4090/data2/syq/stereo-oidn-scf-h4-20261020/on', 'high-ft-on', 0), 'scf-h8-off': ('/ssd7/syq/stereo-oidn-migration/repo/research/deployments/rtx4090/data2/syq/stereo-oidn-missing-off-20261101/h8', 'scf-h8-off', 8), 'mono-ft-off': ('/ssd7/syq/stereo-oidn-migration/repo/research/deployments/rtx4090/data2/syq/stereo-oidn-scf-h4-off-20261022/off', 'mono-ft-off', 0), 'mono-ft-on': ('/ssd7/syq/stereo-oidn-migration/repo/research/deployments/rtx4090/data2/syq/stereo-oidn-scf-h4-20261020/on', 'mono-ft-on', 0), 'scf-h16-on': ('/ssd7/syq/stereo-oidn-migration/repo/research/deployments/rtx4090/data2/syq/stereo-oidn-scf-h16-20261102/on', 'scf-h16-on', 16), 'scf-h16-local-direct-on': ('/ssd7/syq/stereo-oidn-migration/repo/research/deployments/rtx4090/data2/syq/stereo-oidn-scf-h16-localskip-direct-20261103/on', 'scf-h16-local-direct-on', 16), 'scf-h4-on': ('/ssd7/syq/stereo-oidn-migration/repo/research/deployments/rtx4090/data2/syq/stereo-oidn-scf-h4-20261020/on', 'scf-h4-on', 4), 'scf-h4-local-direct-on': ('/ssd7/syq/stereo-oidn-migration/repo/research/deployments/rtx4090/data2/syq/stereo-oidn-scf-h4-localskip-20261028/direct', 'scf-h4-local-direct-on', 4), 'scf-h4-local-residual-on': ('/ssd7/syq/stereo-oidn-migration/repo/research/deployments/rtx4090/data2/syq/stereo-oidn-scf-h4-localskip-20261028/residual', 'scf-h4-local-residual-on', 4), 'scf-h4-local-direct-off': ('/ssd7/syq/stereo-oidn-migration/repo/research/deployments/rtx4090/data2/syq/stereo-oidn-scf-h4-localskip-off-20261030/direct', 'scf-h4-local-direct-off', 4), 'scf-h4-local-residual-off': ('/ssd7/syq/stereo-oidn-migration/repo/research/deployments/rtx4090/data2/syq/stereo-oidn-scf-h4-localskip-off-20261030/residual', 'scf-h4-local-residual-off', 4), 'scf-h4-off': ('/ssd7/syq/stereo-oidn-migration/repo/research/deployments/rtx4090/data2/syq/stereo-oidn-scf-h4-off-20261022/off', 'scf-h4-off', 4), 'scf-h8-local-direct-on': ('/ssd7/syq/stereo-oidn-migration/repo/research/deployments/rtx4090/data2/syq/stereo-oidn-scf-h8-localskip-direct-20261101/on', 'scf-h8-local-direct-on', 8), 'high-ft-off': ('/ssd7/syq/stereo-oidn-migration/repo/research/deployments/rtx4090/data2/syq/stereo-oidn-scf-h4-off-20261022/off', 'high-ft-off', 0), 'scf-h2-off': ('/ssd7/syq/stereo-oidn-migration/repo/research/deployments/rtx4090/data3/syq/stereo-oidn-scf-h2-20261024/off', 'scf-h2-off', 2), 'scf-h2-on': ('/ssd7/syq/stereo-oidn-migration/repo/research/deployments/rtx4090/data3/syq/stereo-oidn-scf-h2-20261024/on', 'scf-h2-on', 2), 'scf-h8-on': ('/ssd7/syq/stereo-oidn-migration/repo/research/deployments/rtx4090/data3/syq/stereo-oidn-scf-h8-20261028/on', 'scf-h8-on', 8), 'official-weights': ('/ssd7/syq/stereo-oidn-migration/repo/research/deployments/rtx4090/data2/syq/stereo-oidn-scf-h4-20261020/on', 'official-weights', 0)}
MODEL=os.environ['SCF_BENCH_MODEL']; MODEL_HOME,NAME,SCALE=REGISTRY[MODEL]
for key,sub in [('TMPDIR','tmp'),('XDG_CACHE_HOME','cache'),('TORCHINDUCTOR_CACHE_DIR','cache/inductor'),('TRITON_CACHE_DIR','cache/triton'),('CUDA_CACHE_PATH','cache/cuda')]:
 (P/sub).mkdir(parents=True,exist_ok=True);os.environ[key]=str(P/sub)
os.environ['TORCHINDUCTOR_COMPILE_THREADS']='1'
sys.path.insert(0,MODEL_HOME)
import common as c
import torch as t
import numpy as np
sys.path.insert(0,'/ssd7/syq/stereo-oidn-migration/repo/research/deployments/rtx4090/data2/syq/stereo-oidn-rt-comparison-20261021')
import suite_common as rt
sys.path.insert(0,'/ssd7/syq/stereo-oidn-migration/repo/research/deployments/rtx4090/data2/syq/stereo-oidn-seven-comparison-20261022')
import seven_prep as prep
bridge=rt.bridge
opt=types.ModuleType('scf_optimized');opt.__path__=[str(R/'research/stereo_oidn/stereo_oidn')];sys.modules['scf_optimized']=opt
adapter=importlib.import_module('scf_optimized.inference_h16')
h2adapter=importlib.import_module('scf_optimized.inference_h2')
other=importlib.import_module('scf_optimized.inference_same_scale')
geo=importlib.import_module('scf_optimized.inference_geometry')
cache=importlib.import_module('scf_optimized.inference_camera_cache')
front=importlib.import_module('scf_optimized.inference_frontend')
schedule=importlib.import_module('scf_optimized.inference_schedule')
def module(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
ev=module('matched_metrics',c.BASE/'evaluation-20260923/evaluate.py')
def read(p):return json.loads(Path(p).read_text())
def write(p,d):Path(p).write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def sha(p):return c.sha(p)
def setup():rt.setup()
LIBS={'native_library': '/ssd7/syq/stereo-oidn-migration/build/sm89/native.so', 'frontend_library': '/ssd7/syq/stereo-oidn-migration/build/sm89/libfrontend.so', 'routing_library': '/ssd7/syq/stereo-oidn-migration/build/sm89/librouting.so'}
def metrics(hdr,target):
 with t.autocast('cuda',enabled=False):
  a=ev.transform_feature(hdr.float(),'hdr','srgb',1.);b=ev.transform_feature(target.float(),'hdr','srgb',1.)
  return [dict(hdr_rmse=float((hdr[i].double()-target[i].double()).square().mean().sqrt()),psnr=float(ev.compare_images(a[i:i+1],b[i:i+1],'psnr')),ssim=float(ev.compare_images(a[i:i+1],b[i:i+1],'ssim'))) for i in range(2)]
class Meter:
 def __init__(self,enabled=False,profile=False):self.enabled=enabled;self.profile=profile;self.events=[]
 def run(self,name,fn,*args):
  if not self.enabled:return fn(*args)
  a=t.cuda.Event(enable_timing=True);b=t.cuda.Event(enable_timing=True);a.record();v=fn(*args);b.record();self.events.append((name,a,b));return v
 def values(self):return {k:a.elapsed_time(b) for k,a,b in self.events}
class Pipeline:
 def __init__(self,h,w,mode):
  self.mode=mode;self.pu=c.base.PUTransferFunction()
  source_audit=audit_training_sources()
  if MODEL=='official-weights':
   pair=c.base.PairNetwork('mono-ft');s=dict(kind='official weights',checkpoint=str(c.WEIGHT),checkpoint_sha256=sha(c.WEIGHT))
  else:
   row=MODEL_ROWS[MODEL];s=read(DEPLOY/row['status_path'].lstrip('/'))
   checkpoint=DEPLOY/row['checkpoint'].lstrip('/')
   expected=next(r['sha256'] for r in INVENTORY['files'] if r['original']==row['checkpoint'])
   assert sha(checkpoint)==expected
   if MODEL.startswith('mono-ft'):pair=c.base.PairNetwork('mono-ft')
   elif MODEL.startswith('high-ft'):
    home=(DEPLOY/row['status_path'].lstrip('/')).parents[2]
    pair=module('migration_high_common',home/'high_common.py').Pair()
   else:pair=c.Pair()
   pair.load_state_dict(t.load(checkpoint,map_location='cpu',weights_only=True)['model_state'],strict=True)
   assert c.state_hash(pair)==s['model_sha256']
  self.metadata=dict(s,model=MODEL,source_audit=source_audit,libraries={k:dict(path=v,sha256=sha(v)) for k,v in LIBS.items()})
  self.net=pair.network.cuda().half().eval()
  cls=LargeInference if MODEL.startswith('high-ft') else h2adapter.H2Inference if SCALE==2 else other.MonoInference if not SCALE else adapter.H16Inference if SCALE==16 else other.H8LocalInference if SCALE==8 else other.H4Inference
  self.ad=cls(self.net,self.pu,**LIBS)
  self.names=self.ad.names if MODEL.startswith('high-ft') else h2adapter.NAMES if SCALE==2 else adapter.NAMES
  self.raw_front=front.RawFront(self.ad.front.scale,True,LIBS['frontend_library'])
  self.p=prep.OptimizedPrep(h,w,bool(SCALE),512,4,True)
  self.camera=cache.ExactCameraCache(t.device('cuda',0),cpu=True,fixed_views=False,fast_pack=False)
  if SCALE:
   p=self.p;s=SCALE
   yy,xx=t.meshgrid(t.arange(h//s,device='cuda'),t.arange(w//s,device='cuda'),indexing='ij')
   p.xx=xx*s+s//2;p.yy=yy*s+s//2
   p.raw_xy=t.stack(((p.xx.float()+.5)*2/w-1,1-(p.yy.float()+.5)*2/h)).expand(1,2,-1,-1,-1)
   p.feature_clip=t.stack(((xx.float()+.5)*2/(w//s)-1,1-(yy.float()+.5)*2/(h//s),t.full_like(xx,.5,dtype=t.float32),t.ones_like(xx,dtype=t.float32)))
   self.vis=geo.Visibility(Path('/ssd7/syq/stereo-oidn-migration/build/sm89')/('libvisibility.so' if s==4 else f'libvisibility_h{s}.so'),scale=s);self.geom=geo.Geometry(Path('/ssd7/syq/stereo-oidn-migration/build/sm89/libgeometry.so'))
 def prepare(self,a,cameras,m,original=False):
  g=None;p=self.p;s=SCALE
  if s:
   if original:
    p.camera_key=None;m.run('prepare.camera',p.cameras,cameras);vf=p.conf;gf=p.geom
   else:
    self.camera.signature=None;m.run('prepare.camera',self.camera,p,cameras);vf=self.vis;gf=self.geom
   v=m.run('prepare.visibility',vf,a['depth'],a['flat_normal'],a['material'],a['key'],p.ip64,p.iv64,p.pv64,p.xx,p.yy)
   grid,valid,z=m.run('prepare.geometry',gf,a['depth'][None,:,:,s//2::s,s//2::s],p.ip,p.iv,p.cp,p.cv,p.raw_xy,p.feature_clip)
   g=c.SCFGeometry({s:c.SCFLevel(grid,valid,z,v)},(p.h,p.w),schema='scf-wide-canvas-v2',center_size=(p.h,p.w+1024))
  if original:x,exp=m.run('prepare.reference_input',rt.prepare,a)
  else:
   exp=m.run('prepare.exposure',self.raw_front.exposure,a['color'])
   x=m.run('prepare.pu_pack',self.raw_front.pack,a['color'],a['albedo'],a['normal'],exp)
  return x,exp,g
 def run(self,p,m,original=False):
  x,exp,g=p
  with t.autocast('cuda',dtype=t.float16):
   if original:return self.net(x,g) if SCALE else self.net(x[0])[None]
   events=[t.cuda.Event(enable_timing=True) for _ in range(len(self.names)+1)] if m.enabled else None
   y=self.ad(x,g,events,profile=m.profile)
  if events:m.events.extend(('network.'+k,events[i],events[i+1]) for i,k in enumerate(self.names))
  return y
 def parity(self,a,cameras,scene,pose):
  mf,_=c.cohort('kitchen' if scene=='kitchen' else 'oldnoise')
  sample=next(v for v in read(mf)['samples'] if v['scene']==scene and v['pose_id']==pose)
  rec=sample['static_archive'];assert sha(rec['path'])==rec['sha256']
  # All SCF variants use the same verified camera/depth archive.
  idx=read(c.OUT/'geometry-index.json')['samples'][sample['id']]
  ready=idx['ready'];assert sha(ready['path'])==ready['sha256']
  identity=read(ready['path'])['identity']['cameras']
  assert all(cameras[e][k]==identity[e][k] for e in ('left','right') for k in ('projection','inverse_projection','view','inverse_view'))
  with np.load(rec['path']) as z:target=t.from_numpy(z['target'].copy()).cuda().float().clamp_min(0)
  b=self.prepare(a,cameras,Meter(),True);o=self.prepare(a,cameras,Meter())
  gd={} if not SCALE else {k:float((getattr(b[2].levels[SCALE],k)-getattr(o[2].levels[SCALE],k)).abs().max()) for k in ('grid','valid','center_depth','visibility')}
  if SCALE:assert gd['grid']<1e-4 and gd['valid']==0 and gd['visibility']<2e-5,gd
  input_delta=b[0].float()-o[0][:,:,:9].float()
  diff=dict(input=float(input_delta.abs().max()),input_rmse=float(input_delta.square().mean().sqrt()),exposure=float((b[1]-o[1]).abs()),exposure_relative=float(((b[1]-o[1])/b[1]).abs()),exposure_ulps=int((b[1].view(t.int32).long()-o[1].view(t.int32).long()).abs()))
  # The previously accepted native exposure reduction uses a different sum
  # tree than the original avg_pool/sum implementation. Preserve that strict
  # failure explicitly; do not claim FP32 bitwise equality to original PyTorch.
  # First prove RawFront is exactly the previously accepted clean+Front path.
  clean=t.nan_to_num(a['color'],nan=0.,posinf=0.,neginf=0.).clamp_min(0)
  old_exp=self.ad.front.exposure(clean)
  old_x=self.ad.front.pack(clean,a['albedo'],a['normal'],old_exp)
  assert t.equal(old_exp,o[1]) and t.equal(old_x,o[0]),'changed accepted frontend semantics'
  assert diff['exposure_relative']<1e-6 and diff['input']<=.001 and diff['input_rmse']<1e-5,diff
  vals={'original':[],'optimized':[]}
  for _ in range(6):
   yb=self.run(b,Meter(),True);yo=self.run(o,Meter())
   hb=self.pu.inverse(yb[0].float().clamp_min(0))/b[1];ho=self.ad.native.inverse(yo[0],o[1])
   assert t.isfinite(hb).all() and t.isfinite(ho).all()
   for label,hdr in [('original',hb),('optimized',ho)]:vals[label].append([float((hdr[e].double()-target[e].double()).square().mean().sqrt()) for e in range(2)])
  bm=metrics(hb,target);om=metrics(ho,target)
  for e in range(2):
   bm[e]['hdr_rmse']=float(np.mean(np.asarray(vals['original'])[:,e]));om[e]['hdr_rmse']=float(np.mean(np.asarray(vals['optimized'])[:,e]))
  delta=[dict(hdr_relative=y['hdr_rmse']/x['hdr_rmse']-1,psnr_delta=y['psnr']-x['psnr'],ssim_delta=y['ssim']-x['ssim']) for x,y in zip(bm,om)]
  guard=all(d['hdr_relative']<.005 and d['psnr_delta']>-.01 and d['ssim_delta']>-.0001 for d in delta)
  return dict(quality_guard_passed=guard,before=bm,after=om,delta=delta,repeats=vals,geometry_max=gd,input_max=diff,accepted_frontend_bitwise_equal=True,original_frontend_bitwise_equal=diff['input']==0 and diff['exposure']==0,target=rec,camera_identity_checked=True,strict_hdr_warning=any(abs(d['hdr_relative'])>.001 for d in delta))

DEPLOY=Path('/ssd7/syq/stereo-oidn-migration/repo/research/deployments/rtx4090')
INVENTORY=read(Path('/ssd7/syq/stereo-oidn-migration/repo/research/migrations/selected_training_live_20261111/inventory.json'))
MODEL_ROWS={m['name']:m for m in INVENTORY['models']}
sys.path.insert(0,'/ssd7/syq/stereo-oidn-migration/repo/tools')
from audit_rtx4090_sources import audit

def audit_training_sources():
 home=(DEPLOY/MODEL_ROWS[MODEL]['status_path'].lstrip('/')).parents[2] if MODEL in MODEL_ROWS else c.OUT
 candidates=[home/'audits/approved.json',home/'approved.json']
 approval=next((p for p in candidates if p.is_file()),None)
 return audit(DEPLOY,approval)

class LargeInference:
 names=('encode','center_trunk','native_h8','native_h4','decode_h2','decode_h1')
 def __init__(self,net,pu,**libs):
  self.net=net
  self.native=adapter.Native(pu,libs['native_library'])
  self.front=front.Front(self.native.g['PU_NORM_SCALE'],True,libs['frontend_library'])
 def __call__(self,x,geometry=None,events=None,*,profile=False):
  import torch.nn.functional as F
  import contextlib
  def mark(i):
   if events:events[i].record()
  def stage(name):return t.profiler.record_function('high::'+name) if profile else contextlib.nullcontext()
  n=self.net
  with stage('input_layout'):raw=x[0,:,:9].contiguous()
  mark(0)
  with stage('encode'):
   z=F.relu(n.enc_conv1a(raw),inplace=True);z=F.relu(n.enc_conv1b(z),inplace=True);p1=F.max_pool2d(z,2,2)
   z=F.relu(n.enc_conv2a(p1),inplace=True);z=F.relu(n.enc_conv2b(z),inplace=True);p2=F.max_pool2d(z,2,2)
   z=F.relu(n.enc_conv3a(p2),inplace=True);z=F.relu(n.enc_conv3b(z),inplace=True);p3=F.max_pool2d(z,2,2)
   z=F.relu(n.enc_conv4a(p3),inplace=True);z=F.relu(n.enc_conv4b(z),inplace=True);z=F.max_pool2d(z,2,2)
  mark(1)
  with stage('center_trunk'):z=F.relu(n.enc_conv5a(z),inplace=True);z=F.relu(n.enc_conv5b(z),inplace=True)
  mark(2)
  for i,(level,skip) in enumerate(((4,p3),(3,p2),(2,p1),(1,raw))):
   with stage(self.names[i+2]):
    z=F.interpolate(z,scale_factor=2,mode='nearest');z=t.cat((z,skip),1)
    z=F.relu(getattr(n,f'dec_conv{level}a')(z),inplace=True);z=F.relu(getattr(n,f'dec_conv{level}b')(z),inplace=True)
    if level==1:z=F.relu(n.dec_conv1c(z),inplace=True)
   mark(i+3)
  return z[None]
