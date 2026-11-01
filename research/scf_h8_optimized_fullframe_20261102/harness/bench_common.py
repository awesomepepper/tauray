import os,sys,json,time,hashlib,importlib.util
from pathlib import Path
P=Path(__file__).resolve().parent;R=Path('/data2/syq/code/tauray-stereo-oidn-rig-replay-data')
TRAIN=Path('/data2/syq/stereo-oidn-scf-h8-localskip-direct-20261101')
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def write(p,d):Path(p).write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
sys.path.insert(0,'/data3/syq/stereo-oidn-scf-h8-20261028/on')
import common as c
import torch as t
import numpy as np
sys.path.insert(0,'/data2/syq/stereo-oidn-rt-comparison-20261021')
import suite_common as rt
sys.path.insert(0,'/data2/syq/stereo-oidn-seven-comparison-20261022')
import seven_prep as prep
bridge=rt.bridge
import types,importlib
# Isolate inference helpers from the audited, frozen training model package.
opt=types.ModuleType('scf_optimized');opt.__path__=[str(R/'research/stereo_oidn/stereo_oidn')];sys.modules['scf_optimized']=opt
adapter=importlib.import_module('scf_optimized.inference_h8')
geo=module('new_geometry',R/'research/stereo_oidn/stereo_oidn/inference_geometry.py')
route=module('new_routing',R/'research/stereo_oidn/stereo_oidn/inference_routing.py')
ev=module('matched_evaluation',c.BASE/'evaluation-20260923/evaluate.py')
for k,sub in [('TMPDIR','tmp'),('XDG_CACHE_HOME','cache'),('TORCHINDUCTOR_CACHE_DIR','cache/inductor'),('TRITON_CACHE_DIR','cache/triton')]:
    (P/sub).mkdir(parents=True,exist_ok=True);os.environ[k]=str(P/sub)
os.environ['TORCHINDUCTOR_COMPILE_THREADS']='1'
def setup():
    assert (TRAIN/'PAUSE_AFTER_EPOCH').exists() and (P/'training-paused.json').exists()
    rt.setup()
def load_model():
    c.source_audit();s=read(c.OUT/'results/scf-h8-on/status.json')
    assert s['stage']=='complete' and s['epoch']==2000 and sha(s['checkpoint'])==s['checkpoint_sha256']
    pair=c.Pair();pair.load_state_dict(t.load(s['checkpoint'],map_location='cpu',weights_only=True)['model_state'],strict=True)
    assert c.state_hash(pair)==s['model_sha256']
    return pair.network.cuda().half().eval(),s
def metrics(hdr,target):
    with t.autocast('cuda',enabled=False):
        a=ev.transform_feature(hdr.float(),'hdr','srgb',1.);b=ev.transform_feature(target.float(),'hdr','srgb',1.)
        return [dict(hdr_rmse=float((hdr[i].double()-target[i].double()).square().mean().sqrt()),psnr=float(ev.compare_images(a[i:i+1],b[i:i+1],'psnr')),ssim=float(ev.compare_images(a[i:i+1],b[i:i+1],'ssim'))) for i in range(2)]
class Meter:
    def __init__(self,enabled=False,profile=False):self.enabled=enabled;self.profile=profile;self.events=[]
    def run(self,name,fn,*args):
        if not self.enabled:return fn(*args)
        a=t.cuda.Event(enable_timing=True);b=t.cuda.Event(enable_timing=True);a.record()
        if self.profile:
            with t.profiler.record_function('stage::'+name):v=fn(*args)
        else:v=fn(*args)
        b.record();self.events.append((name,a,b));return v
    def values(self):return {k:a.elapsed_time(b) for k,a,b in self.events}
class Pipeline:
    def __init__(self,h,w):
        self.net,self.metadata=load_model()
        self.ad=adapter.H8Inference(self.net,c.base.PUTransferFunction(),native_library='/data2/syq/stereo-oidn-scf-native-equivalence-20261028/native-v2.so',frontend_library='/data2/syq/stereo-oidn-front-opt-20261029/libfront.so',routing_library='/data2/syq/stereo-oidn-routing-opt-20261101/librepo-routing.so')
        self.forward=self.ad
        p=self.p=prep.OptimizedPrep(h,w,True,512,4,True)
        yy,xx=t.meshgrid(t.arange(h//8,device='cuda'),t.arange(w//8,device='cuda'),indexing='ij')
        p.xx=xx*8+4;p.yy=yy*8+4
        p.raw_xy=t.stack(((p.xx.float()+.5)*2/w-1,1-(p.yy.float()+.5)*2/h)).expand(1,2,-1,-1,-1)
        p.feature_clip=t.stack(((xx.float()+.5)*2/(w//8)-1,1-(yy.float()+.5)*2/(h//8),t.full_like(xx,.5,dtype=t.float32),t.ones_like(xx,dtype=t.float32)))
        self.vis=geo.Visibility(P/'build/libvisibility_h8.so',scale=8);self.geom=geo.Geometry(P/'build/libgeometry.so')
    def prepare(self,a,cameras,m,original=False):
        p=self.p
        if original:p.camera_key=None;m.run('prepare.camera',p.cameras,cameras);vf=p.conf;gf=p.geom
        else:m.run('prepare.camera',geo.update_camera,p,cameras);vf=self.vis;gf=self.geom
        v=m.run('prepare.visibility',vf,a['depth'],a['flat_normal'],a['material'],a['key'],p.ip64,p.iv64,p.pv64,p.xx,p.yy)
        grid,valid,z=m.run('prepare.geometry',gf,a['depth'][None,:,:,4::8,4::8],p.ip,p.iv,p.cp,p.cv,p.raw_xy,p.feature_clip)
        g=c.SCFGeometry({8:c.SCFLevel(grid,valid,z,v)},(p.h,p.w),center_size=(p.h,p.w+1024))
        if original:x,exp=rt.prepare(a)
        else:
            color=m.run('prepare.clean',p.clean,a['color']);exp=m.run('prepare.exposure',self.ad.front.exposure,color)
            x=m.run('prepare.pu_pack',self.ad.front.pack,color,a['albedo'],a['normal'],exp)
        return x,exp,g
    def run(self,prepared,m):
        x,exp,g=prepared;events=[t.cuda.Event(enable_timing=True) for _ in range(11)] if m.enabled else None
        with t.autocast('cuda',dtype=t.float16):y=self.forward(x,g,events,profile=m.profile)
        if events:m.events.extend(('network.'+k,events[i],events[i+1]) for i,k in enumerate(adapter.NAMES))
        return y
    def quality(self,a,cameras,scene,pose):
        mf,_=c.cohort('kitchen' if scene=='kitchen' else 'oldnoise')
        sample=next(v for v in read(mf)['samples'] if v['scene']==scene and v['pose_id']==pose)
        rec=sample['static_archive'];assert sha(rec['path'])==rec['sha256']
        idx=read(c.OUT/'geometry-index.json')['samples'][sample['id']]
        ready=idx['ready'];assert sha(ready['path'])==ready['sha256']
        identity=read(ready['path'])['identity']['cameras']
        assert all(cameras[e][k]==identity[e][k] for e in ('left','right') for k in ('projection','inverse_projection','view','inverse_view'))
        with np.load(rec['path']) as z:target=t.from_numpy(z['target'].copy()).cuda().float().clamp_min(0)
        b=self.prepare(a,cameras,Meter(),True);o=self.prepare(a,cameras,Meter())
        bg=b[2].levels[8];og=o[2].levels[8]
        gd={k:float((getattr(bg,k)-getattr(og,k)).abs().max()) for k in ('grid','valid','center_depth','visibility')}
        assert gd['grid']<1e-4 and t.equal(bg.valid,og.valid) and t.equal(bg.visibility>0,og.visibility>0)
        vals={'original':[],'optimized':[]}
        # Original scatter has accumulation variability. Retain every repeat.
        for i in range(12):
            with t.autocast('cuda',dtype=t.float16):yb=self.net(b[0],b[2]);yo=self.run(o,Meter())
            hb=c.base.PUTransferFunction().inverse(yb[0].float().clamp_min(0))/b[1]
            ho=self.ad.native.inverse(yo[0],o[1]);assert t.isfinite(hb).all() and t.isfinite(ho).all()
            if i==0:bm=metrics(hb,target);om=metrics(ho,target)
            for label,hdr in [('original',hb),('optimized',ho)]:vals[label].append([float((hdr[e].double()-target[e].double()).square().mean().sqrt()) for e in range(2)])
        for eye in range(2):
            bm[eye]['hdr_rmse']=float(np.mean([v[eye] for v in vals['original']]))
            om[eye]['hdr_rmse']=float(np.mean([v[eye] for v in vals['optimized']]))
        gates=[dict(hdr=abs(y['hdr_rmse']-x['hdr_rmse'])<max(1e-5,x['hdr_rmse']*.001),psnr=abs(y['psnr']-x['psnr'])<.01,ssim=abs(y['ssim']-x['ssim'])<.0001) for x,y in zip(bm,om)]
        strict=all(all(v.values()) for v in gates)
        # Reviewed staircase exception: do not relax the degradation tolerance.
        # Retain the absolute-parity failure and every repeat in the result.
        improvement_exception=(scene,pose)==('staircase','p00') and not strict and all(
            v['psnr'] and v['ssim'] and (v['hdr'] or y['hdr_rmse']<x['hdr_rmse'])
            for v,x,y in zip(gates,bm,om))
        return dict(passed=strict or improvement_exception,strict_parity_passed=strict,
            reviewed_hdr_improvement_exception=improvement_exception,gates=gates,original=bm,optimized=om,geometry_max=gd,valid_mismatch=int((bg.valid!=og.valid).sum()),support_mismatch=int(((bg.visibility>0)!=(og.visibility>0)).sum()),repeats=vals,target=rec,camera_identity_checked=True)
