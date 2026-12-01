"""H1 live pipeline; real full-resolution AOV geometry, no archived-depth replay."""
import collections
import importlib
import sys
import types
from pathlib import Path
import torch as t
import numpy as np
from migrate_rtx4090_h1 import ROOT, REPO, DEP, MAIN, SOURCE, CP, CP_SHA, read, write, sha, audit_deployment
from accept_rtx4090_h1 import load_context, module

c=load_context()
sys.path.insert(0,str(MAIN/'data2/syq/stereo-oidn-rt-comparison-20261021'))
import suite_common as rt
sys.path.insert(0,str(MAIN/'data2/syq/stereo-oidn-seven-comparison-20261022'))
import seven_prep as prep
bridge=rt.bridge
opt=types.ModuleType('h1_optimized');opt.__path__=[str(REPO/'research/stereo_oidn/stereo_oidn')];sys.modules['h1_optimized']=opt
geo=importlib.import_module('h1_optimized.inference_geometry')
front=importlib.import_module('h1_optimized.inference_frontend')
native=importlib.import_module('h1_optimized.inference_native_cuda')
schedule=importlib.import_module('h1_optimized.inference_schedule')
h1=importlib.import_module('h1_optimized.inference_h1')
ev=module('h1_live_metrics',c.BASE/'evaluation-20260923/evaluate.py')


class Meter:
    def __init__(self,enabled=False,profile=False):
        self.enabled=enabled;self.profile=profile;self.events=[]

    def run(self,name,fn,*args):
        import contextlib
        with t.profiler.record_function('stage::'+name) if self.profile else contextlib.nullcontext():
            if not self.enabled:return fn(*args)
            a=t.cuda.Event(enable_timing=True);b=t.cuda.Event(enable_timing=True)
            a.record();result=fn(*args);b.record();self.events.append((name,a,b))
            return result

    def values(self):
        # Gather/tail run once per eye; add both, never overwrite the first eye.
        result=collections.defaultdict(float)
        for key,a,b in self.events:result[key]+=a.elapsed_time(b)
        return dict(result)


def metrics(hdr,target):
    a=ev.transform_feature(hdr.float(),'hdr','srgb',1.);b=ev.transform_feature(target.float(),'hdr','srgb',1.)
    return [dict(hdr_rmse=float((hdr[e].double()-target[e].double()).square().mean().sqrt()),
        psnr=float(ev.compare_images(a[e:e+1],b[e:e+1],'psnr')),
        ssim=float(ev.compare_images(a[e:e+1],b[e:e+1],'ssim'))) for e in range(2)]


class Pipeline:
    def __init__(self,h,w,*,channels_last=False):
        self.pu=c.base.PUTransferFunction()
        assert sha(SOURCE/CP)==CP_SHA
        pair=c.Pair();pair.load_state_dict(t.load(SOURCE/CP,map_location='cpu',weights_only=True)['model_state'],strict=True)
        assert c.state_hash(pair)==read(SOURCE/'on/results/scf-h1-on/status.json')['model_sha256']
        self.net=pair.network.cuda().half().eval()
        self.ad=h1.H1Inference(self.net,channels_last=channels_last)
        self.native=native.Native(self.pu,str(ROOT/'build/sm89/native.so'))
        self.raw_front=front.RawFront(self.native.g['PU_NORM_SCALE'],True,str(ROOT/'build/sm89/libfrontend.so'))
        # Use original sparse geometry as the independent reference, evaluated
        # at every H1 pixel. Never enlarge any H2/H4 map.
        self.p=prep.OptimizedPrep(h,w,False,512,1,True)
        yy,xx=t.meshgrid(t.arange(h,device='cuda'),t.arange(w,device='cuda'),indexing='ij')
        p=self.p;p.xx=xx;p.yy=yy
        p.raw_xy=t.stack(((xx.float()+.5)*2/w-1,1-(yy.float()+.5)*2/h)).expand(1,2,-1,-1,-1)
        p.feature_clip=t.stack(((xx.float()+.5)*2/w-1,1-(yy.float()+.5)*2/h,t.full_like(xx,.5,dtype=t.float32),t.ones_like(xx,dtype=t.float32)))
        self.visibility=geo.Visibility(ROOT/'build/sm89-h1/libvisibility_h1.so',scale=1)
        self.geometry=geo.Geometry(ROOT/'build/sm89-h1/libgeometry.so')
        self.metadata=dict(model='scf-h1-on',checkpoint_sha256=CP_SHA,scale=1,geometry='full-resolution live AOVs, recomputed every frame',
             network='frozen H1 operations; FP32 routing',channels_last=channels_last,
             libraries={str(p):sha(p) for p in [ROOT/'build/sm89-h1/libvisibility_h1.so',ROOT/'build/sm89-h1/libgeometry.so',ROOT/'build/sm89/native.so',ROOT/'build/sm89/libfrontend.so']})

    def prepare(self,a,cameras,m,original=False):
        p=self.p;p.camera_key=None
        m.run('prepare.camera',p.cameras,cameras)
        vis=m.run('prepare.visibility',prep.sparse_confidence if original else self.visibility,
            a['depth'],a['flat_normal'],a['material'],a['key'],p.ip64,p.iv64,p.pv64,p.xx,p.yy)
        grid,valid,z=m.run('prepare.geometry',prep.sparse_geometry if original else self.geometry,
            a['depth'][None],p.ip,p.iv,p.cp,p.cv,p.raw_xy,p.feature_clip)
        geometry=c.SCFGeometry({1:c.SCFLevel(grid,valid,z,vis)},(p.h,p.w),schema='scf-wide-canvas-v2',center_size=(p.h,p.w+1024))
        if original:x,exp=m.run('prepare.reference_input',rt.prepare,a)
        else:
            exp=m.run('prepare.exposure',self.raw_front.exposure,a['color'])
            x=m.run('prepare.pu_pack',lambda:self.raw_front.pack(a['color'],a['albedo'],a['normal'],exp)[:,:,:9].contiguous())
        return x,exp,geometry

    def run(self,prepared,m,original=False):
        x,_,geometry=prepared
        with t.autocast('cuda',dtype=t.float16):
            return self.net(x,geometry) if original else self.ad(x,geometry,m)

    def parity(self,a,cameras):
        sample=next(s for s in read(c.cohort('kitchen')[0])['samples'] if s['pose_id']=='p00')
        entry=read(c.OUT/'geometry-index.json')['samples'][sample['id']]
        # ready.json is immutable and still contains old provenance paths.
        ready=SOURCE/'on/geometry'/entry['key']/'ready.json'
        assert sha(ready)==entry['ready']['sha256']
        identity=read(ready)['identity']['cameras']
        assert all(cameras[e][k]==identity[e][k] for e in ('left','right') for k in ('projection','inverse_projection','view','inverse_view'))
        record=sample['static_archive'];assert sha(record['path'])==record['sha256']
        with np.load(record['path']) as z:target=t.from_numpy(z['target'].copy()).cuda().float().clamp_min(0)
        ref=self.prepare(a,cameras,Meter(),True);opt=self.prepare(a,cameras,Meter())
        fields=('grid','valid','center_depth','visibility')
        gd={k:float((getattr(ref[2].levels[1],k)-getattr(opt[2].levels[1],k)).abs().max()) for k in fields}
        assert gd['grid']<1e-4 and gd['valid']==0 and gd['visibility']<2e-5,gd
        # Also compare current full-resolution geometry against independently
        # generated historical H1 arrays. The cache is an oracle, not live input.
        cached=c.load_geometry(sample,read(c.OUT/'geometry-index.json')['samples'])
        cache_delta={k:float((getattr(ref[2].levels[1],k)-cached['1_'+k][None].cuda()).abs().max()) for k in fields}
        assert cache_delta['grid']<1e-4 and cache_delta['valid']==0 and cache_delta['visibility']<2e-5,cache_delta
        dx=ref[0].float()-opt[0].float()
        frontend=dict(max=float(dx.abs().max()),rmse=float(dx.square().mean().sqrt()),exposure_relative=float(((ref[1]-opt[1])/ref[1]).abs()))
        assert frontend['max']<=.001 and frontend['rmse']<1e-5 and frontend['exposure_relative']<1e-6,frontend
        vals={'original':[],'optimized':[]}
        for _ in range(6):
            yr=self.run(ref,Meter(),True);yo=self.run(opt,Meter())
            hr=self.pu.inverse(yr[0].float().clamp_min(0))/ref[1];ho=self.native.inverse(yo[0],opt[1])
            assert t.isfinite(hr).all() and t.isfinite(ho).all()
            for label,value in [('original',hr),('optimized',ho)]:
                vals[label].append([float((value[e].double()-target[e].double()).square().mean().sqrt()) for e in range(2)])
        before=metrics(hr,target);after=metrics(ho,target)
        for e in range(2):
            before[e]['hdr_rmse']=float(np.mean(np.asarray(vals['original'])[:,e]))
            after[e]['hdr_rmse']=float(np.mean(np.asarray(vals['optimized'])[:,e]))
        delta=[dict(hdr_relative=y['hdr_rmse']/x['hdr_rmse']-1,psnr_delta=y['psnr']-x['psnr'],ssim_delta=y['ssim']-x['ssim']) for x,y in zip(before,after)]
        passed=all(d['hdr_relative']<.005 and d['psnr_delta']>-.01 and d['ssim_delta']>-.0001 for d in delta)
        return dict(quality_guard_passed=passed,before=before,after=after,delta=delta,repeats=vals,
             geometry_max=gd,cache_geometry_max=cache_delta,input_max=frontend,target=record,
             camera_identity_checked=True,scale=1,cache_used_only_as_oracle=True)
