"""Frozen-checkpoint stereo test evaluation; never mutates training or datasets."""
import os, sys, json, time, math, hashlib, shutil, ctypes as C, threading, subprocess
from pathlib import Path
from collections import defaultdict
import numpy as np
ROOT=Path(__file__).resolve().parent
CODE=Path('/data3/syq/stereo-oidn-prepare-gpu1-20260916/code')
sys.path.insert(0,str(CODE))
TRAIN=Path('/data2/syq/stereo-oidn-quest3-d1-training-mask-fixed-20260916')
DATA=TRAIN/'dataset/dataset_manifest.json'
WEIGHT=Path('/data2/syq/weights/oidn-2.5.1/rt_hdr_calb_cnrm.tza')
LIB=Path('/data2/syq/residual-experts-oidn-test-20260915-jh0kuvyb/deps/oidn-2.5.1.x86_64.linux/lib/libOpenImageDenoise.so.2.5.1')
GPU=['GPU-e2d175d1-1274-a896-ab0d-9d3323a1ade6','GPU-17b043b5-1d91-1224-f151-ae4faeffe4fc']
MODELS={'PA':'centered-trunk-h4-h2-pa-splat','C':'centered-trunk-h4-h2-compact-splat','Official-Weights':'mono'}
METHODS=['Noisy','Official-RT','Official-Weights','PA','C']
H,W=1760,1680

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(2**20),b''):h.update(b)
 return h.hexdigest()
def record(p):return {'path':str(p),'sha256':sha(p),'bytes':Path(p).stat().st_size}
def write(p,v):
 p=Path(p);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n');tmp.replace(p)
def initialize():
 assert not (ROOT/'plan.json').exists()
 plan={'dataset':record(DATA),'weight':record(WEIGHT),'library':record(LIB),'code':{str(p.relative_to(CODE)):sha(p) for p in (CODE/'stereo_oidn').rglob('*.py')},'script':record(__file__),'methods':METHODS,'checkpoints':{},'quality_split':'test','resolution_per_eye':[W,H],'performance_gpu':GPU[1],'quality_gpu':GPU[0],'warmup':5,'repeats':20,'performance_sample_rule':'3 test scenes x p00/p08 x reuse off/on x seed330001 =12 pairs','precision':'project eager FP32, TF32/AMP disabled; native RT internal optimized precision','official_rt':{'version':'2.5.1','quality':'High','hdr':True,'cleanAux':True,'srgb':False,'weights':'built-in','inputScale':'default auto'},'official_weights':'untrained project Mono + authenticated balanced rt_hdr_calb_cnrm.tza; project PU2 input/linear HDR decode','timing_scope':'one stereo pair; synchronous wall clock; resident raw GPU inputs -> normalization + full forward including geometry pyramid + HDR decode; host additionally includes layout, upload and download; no disk IO, startup or CPU NPZ geometry creation','metric_scope':'linear HDR RMSE/PSNR peak=max(1,max(abs(target))); PU2 local 7x7 five-scale MS-SSIM, residual binocular L1 on safe valid correspondences; sample mean then equal scene mean'}
 for name in ['PA','C']:
  src=TRAIN/'formal'/MODELS[name]/'last.safetensors';dst=ROOT/(name+'.safetensors');shutil.copy2(src,dst);plan['checkpoints'][name]=record(dst)
 plan['checkpoint_selection']='user-requested last, epoch 39 zero-based / epoch 40 human-readable; no checkpoint selection using test results'
 write(ROOT/'plan.json',plan)
def check():
 plan=json.loads((ROOT/'plan.json').read_text())
 assert sha(DATA)==plan['dataset']['sha256']
 assert sha(WEIGHT)==plan['weight']['sha256']
 assert sha(LIB)==plan['library']['sha256']
 for rel,digest in plan['code'].items():assert sha(CODE/rel)==digest,rel
 for rec in plan['checkpoints'].values():assert sha(rec['path'])==rec['sha256']
 return plan
def setup_torch():
 import torch
 torch.set_num_threads(4);torch.set_num_interop_threads(1)
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
 return torch
def dataset():
 from stereo_oidn.dataset import StereoDataset,DatasetFields
 from stereo_oidn.evaluate import MODEL_GEOMETRY_FIELDS
 geo=set(MODEL_GEOMETRY_FIELDS[MODELS['PA']])|{'target_to_source_grid','target_to_source_mask'}
 return StereoDataset(DATA,split='test',verify_hashes=True,geometry_cache_size=1,fields=DatasetFields(static=frozenset({'target'}),sample=frozenset({'color','albedo','normal'}),geometry=frozenset(geo)))

class TorchBackend:
 def __init__(self,name):
  import torch
  from stereo_oidn.train import build_model,DEFAULT_INPUT_CONTRACT,validate_checkpoint_model_config
  from stereo_oidn.io import load_checkpoint
  from stereo_oidn.oidn_weights import apply_official_mono_weights
  from stereo_oidn.evaluate import MODEL_GEOMETRY_FIELDS
  self.torch=torch;self.mid=MODELS[name];self.model,cfg=build_model(self.mid)
  if name=='Official-Weights':meta={'initialization':apply_official_mono_weights(self.model,WEIGHT)}
  else:
   state,meta=load_checkpoint(ROOT/(name+'.safetensors'));assert meta['epoch']==39;validate_checkpoint_model_config(self.mid,meta,cfg,operation='evaluation');self.model.load_state_dict(state,strict=True)
  self.contract=meta.get('input_contract',DEFAULT_INPUT_CONTRACT);self.fields=MODEL_GEOMETRY_FIELDS[self.mid]
  self.model.to('cuda:0').eval()
  self.info={'model_id':self.mid,'epoch_zero_based':meta.get('epoch'),'parameters':sum(p.numel() for p in self.model.parameters()),'input_contract':self.contract,'initialization':meta.get('initialization'),'torch':torch.__version__,'device':torch.cuda.get_device_name(0)}
 def upload(self,data):
  self.raw={k:self.torch.as_tensor(data[k]).unsqueeze(0).to('cuda:0') for k in set(self.fields)|{'color','albedo','normal'}}
 def resident(self):
  from stereo_oidn.train import normalize_model_features,forward_model
  from stereo_oidn.geometry import GeometryBundle
  geometry=GeometryBundle(**{k:self.raw[k] for k in self.fields}) if self.fields else None
  value=normalize_model_features(*(self.raw[k] for k in ['color','albedo','normal']),self.contract)
  return forward_model(self.model,self.mid,value,geometry,return_debug=False,input_contract=self.contract)
 def sync(self):self.torch.cuda.synchronize()
 def host(self,data):self.upload(data);return self.resident()[0].cpu().numpy().copy()

class RTBackend:
 def __init__(self,physical):
  self.lib=C.CDLL(str(LIB));p=C.c_void_p;s=C.c_size_t;i=C.c_int;b=C.c_char_p
  sig={'oidnNewDeviceByPCIAddress':(p,[i,i,i,i]),'oidnCommitDevice':(None,[p]),'oidnGetDeviceError':(i,[p,C.POINTER(b)]),'oidnGetDeviceInt':(i,[p,b]),'oidnNewBufferWithStorage':(p,[p,s,i]),'oidnNewFilter':(p,[p,b]),'oidnSetFilterImage':(None,[p,b,p,i,s,s,s,s,s]),'oidnSetFilterBool':(None,[p,b,C.c_bool]),'oidnSetFilterInt':(None,[p,b,i]),'oidnCommitFilter':(None,[p]),'oidnExecuteFilter':(None,[p]),'oidnSyncDevice':(None,[p]),'oidnWriteBuffer':(None,[p,s,s,p]),'oidnReadBuffer':(None,[p,s,s,p]),'oidnReleaseFilter':(None,[p]),'oidnReleaseBuffer':(None,[p]),'oidnReleaseDevice':(None,[p])}
  for name,(ret,args) in sig.items():f=getattr(self.lib,name);f.restype=ret;f.argtypes=args
  self.dev=self.lib.oidnNewDeviceByPCIAddress(0,0xd5+physical,0,0);assert self.dev
  self.lib.oidnCommitDevice(self.dev);self.check()
  assert self.lib.oidnGetDeviceInt(self.dev,b'version')==20501
  assert self.lib.oidnGetDeviceInt(self.dev,b'type')==3
  self.nbytes=W*H*3*4;self.buffers=[];self.filters=[]
  for eye in range(2):
   buffers={k:self.lib.oidnNewBufferWithStorage(self.dev,self.nbytes,2) for k in ['color','albedo','normal','output']};f=self.lib.oidnNewFilter(self.dev,b'RT')
   for k,buf in buffers.items():self.lib.oidnSetFilterImage(f,k.encode(),buf,3,W,H,0,0,0)
   for k,v in [('hdr',True),('cleanAux',True),('srgb',False)]:self.lib.oidnSetFilterBool(f,k.encode(),v)
   self.lib.oidnSetFilterInt(f,b'quality',6);self.lib.oidnCommitFilter(f);self.check()
   self.buffers.append(buffers);self.filters.append(f)
  self.info={'version':'2.5.1','device':'CUDA','physical_gpu':physical,'quality':'High','hdr':True,'cleanAux':True,'srgb':False,'inputScale':'auto/default','builtin_weights':True,'eyes':'two independent RT filters, sequential execution'}
 def check(self):
  msg=C.c_char_p();code=self.lib.oidnGetDeviceError(self.dev,C.byref(msg))
  if code:raise RuntimeError(f'OIDN {code}: {msg.value!r}')
 def upload(self,data):
  for eye in range(2):
   for k in ['color','albedo','normal']:
    x=np.ascontiguousarray(np.asarray(data[k])[eye].transpose(1,2,0),dtype=np.float32)
    self.lib.oidnWriteBuffer(self.buffers[eye][k],0,self.nbytes,x.ctypes.data_as(C.c_void_p))
  self.check()
 def resident(self):
  for f in self.filters:self.lib.oidnExecuteFilter(f)
  self.check()
 def sync(self):self.lib.oidnSyncDevice(self.dev);self.check()
 def download(self):
  images=[]
  for b in self.buffers:
   a=np.empty((H,W,3),dtype=np.float32);self.lib.oidnReadBuffer(b['output'],0,self.nbytes,a.ctypes.data_as(C.c_void_p));images.append(a.transpose(2,0,1))
  self.check();return np.ascontiguousarray(np.stack(images))
 def host(self,data):self.upload(data);self.resident();return self.download()

class Memory:
 class Info(C.Structure):_fields_=[('total',C.c_ulonglong),('free',C.c_ulonglong),('used',C.c_ulonglong)]
 def __init__(self,uuid):
  self.lib=C.CDLL('libnvidia-ml.so.1');assert self.lib.nvmlInit_v2()==0;self.handle=C.c_void_p();assert self.lib.nvmlDeviceGetHandleByUUID(uuid.encode(),C.byref(self.handle))==0
  self.peak=0;self.baseline=self.read();self.stop=threading.Event();self.thread=threading.Thread(target=self.loop,daemon=True);self.thread.start()
 def read(self):
  x=self.Info();assert self.lib.nvmlDeviceGetMemoryInfo(self.handle,C.byref(x))==0;self.peak=max(self.peak,x.used);return x.used
 def loop(self):
  while not self.stop.wait(.005):self.read()
 def close(self):
  self.stop.set();self.thread.join();self.read();self.lib.nvmlShutdown();return {'baseline_mib':self.baseline/2**20,'sampled_peak_mib':self.peak/2**20,'scope':'whole GPU NVML every 5ms, isolated method process, not exact allocator peak'}

def metrics(pred,target,geometry):
 import torch
 from stereo_oidn.losses import pu_encode,ms_ssim,residual_binocular_consistency_loss
 assert pred.shape==target.shape and bool(torch.isfinite(pred).all())
 err=pred.double()-target.double();mse=float(err.square().mean());peak=max(1.,float(target.abs().max()))
 out={'mse':mse,'rmse':math.sqrt(mse),'mae':float(err.abs().mean()),'psnr':10*math.log10(peak*peak/mse)}
 pp=pu_encode(pred).clamp(0,1);tt=pu_encode(target).clamp(0,1)
 out['pu_ms_ssim']=float(ms_ssim(pp.flatten(0,1),tt.flatten(0,1)))
 out['pu_l1']=float((pp-tt).abs().mean())
 out['residual_bce_safe']=float(residual_binocular_consistency_loss(pred,target,geometry,geometry.stereo_safe_mask))
 return out

def quality(probe=False):
 check();torch=setup_torch()
 from stereo_oidn.geometry import GeometryBundle
 from torch.utils.data import DataLoader
 ds=dataset();assert len(ds)==192
 backends={n:TorchBackend(n) for n in MODELS};backends['Official-RT']=RTBackend(0)
 write(ROOT/('probe-backends.json' if probe else 'quality-backends.json'),{n:b.info for n,b in backends.items()})
 rows=[];loader=DataLoader(ds,batch_size=None,num_workers=2,prefetch_factor=1)
 with torch.inference_mode():
  for index,data in enumerate(loader):
   target=data['target'].unsqueeze(0).to('cuda:0');g=GeometryBundle(**{k:data[k].unsqueeze(0).to('cuda:0') for k in ['target_to_source_grid','target_to_source_mask','stereo_safe_mask']})
   for name in METHODS:
    if name=='Noisy':pred=data['color'].unsqueeze(0).to('cuda:0')
    elif name=='Official-RT':pred=torch.from_numpy(backends[name].host(data)).unsqueeze(0).to('cuda:0')
    else:backends[name].upload(data);pred=backends[name].resident()
    vals=metrics(pred,target,g)
    row={'method':name,'id':data['sample_id'],'scene':data['scene'],'reuse':data['reuse'],'seed':int(data['seed']),**vals};rows.append(row)
    if probe and name=='Noisy':
     from stereo_oidn.losses import pu_encode,ms_ssim
     cpu=float(ms_ssim(pu_encode(pred.cpu()).clamp(0,1).flatten(0,1),pu_encode(target.cpu()).clamp(0,1).flatten(0,1)))
     assert abs(cpu-vals['pu_ms_ssim'])<1e-5
     write(ROOT/'cpu-gpu-metric-parity.json',{'cpu':cpu,'gpu':vals['pu_ms_ssim'],'absolute_difference':abs(cpu-vals['pu_ms_ssim'])})
    print(json.dumps(row),flush=True);del pred
   write(ROOT/('probe-quality.json' if probe else 'quality.json'),rows)
   write(ROOT/'quality-status.json',{'completed_pairs':index+1,'total_pairs':len(ds),'probe':probe,'time':time.time()})
   del target,g
   if probe:break
 write(ROOT/('probe-complete.json' if probe else 'quality-complete.json'),{'rows':len(rows),'time':time.time()})

def bench(fn,sync):
 for _ in range(5):out=fn();sync();del out
 result=[]
 for _ in range(20):
  sync();t=time.perf_counter_ns();out=fn();sync();result.append((time.perf_counter_ns()-t)/1e6);del out
 return result
def performance(name):
 check();assert os.environ['CUDA_VISIBLE_DEVICES']==GPU[1]
 torch=setup_torch();mem=Memory(GPU[1]);backend=RTBackend(1) if name=='Official-RT' else TorchBackend(name)
 ds=dataset();selected=[i for i,s in enumerate(ds.samples) if s['pose_id'] in ['p00','p08'] and s['seed']==330001];assert len(selected)==12
 rows=[]
 with torch.inference_mode():
  for i in selected:
   data=ds[i];backend.upload(data);backend.sync();resident=bench(backend.resident,backend.sync);host=bench(lambda:backend.host(data),backend.sync)
   out=backend.host(data);assert out.shape==(2,3,H,W) and np.isfinite(out).all()
   row={k:ds.samples[i][k] for k in ['id','scene','pose_id','reuse','seed']};row.update(resident_ms=resident,host_ms=host);rows.append(row)
   write(ROOT/('performance-'+name+'.json'),{'method':name,'backend':backend.info,'samples':rows,'complete':False})
   print(name,row['id'],'resident',np.median(resident),'host',np.median(host),flush=True)
 write(ROOT/('performance-'+name+'.json'),{'method':name,'backend':backend.info,'samples':rows,'memory':mem.close(),'complete':True})
def performance_queue():
 check()
 for name in ['Official-RT','Official-Weights','PA','C']:
  done=ROOT/('performance-'+name+'.json')
  if done.exists() and json.loads(done.read_text()).get('complete'):continue
  env=dict(os.environ,CUDA_VISIBLE_DEVICES=GPU[1],PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4')
  idle=0
  for _ in range(30):
   status=subprocess.check_output(['nvidia-smi','-i',GPU[1],'--query-gpu=utilization.gpu,memory.used','--format=csv,noheader,nounits'],text=True);util,used=map(int,status.strip().split(','))
   idle=idle+1 if util==0 and used<100 else 0
   if idle>=3:break
   time.sleep(1)
  assert idle>=3,status
  with (ROOT/('performance-'+name+'.log')).open('x') as f:subprocess.run([sys.executable,'-B',__file__,'performance',name],env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
 write(ROOT/'performance-complete.json',{'time':time.time()})

if __name__=='__main__':
 cmd=sys.argv[1]
 if cmd=='init':initialize()
 elif cmd=='probe':quality(True)
 elif cmd=='quality':quality()
 elif cmd=='performance':performance(sys.argv[2])
 elif cmd=='performance-queue':performance_queue()
