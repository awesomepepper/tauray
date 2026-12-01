"""Small kernel/stride/boundary tests, with timed full-sized H4 candidates."""
import fcntl,json,statistics
from pathlib import Path
import torch as t
import triton
from stereo_oidn.inference_h4_layout_opt import gather_nhwc,central_join
from stereo_oidn.inference_routing import Routing
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[4]
OUT=ROOT/'outputs/scf-h4-layout-opt-20261111'

def equal(a,b):return bool(t.equal(a.contiguous().view(t.int16),b.contiguous().view(t.int16)))
def bench(fn):
    values=[]
    for i in range(28):
        a=t.cuda.Event(enable_timing=True);b=t.cuda.Event(enable_timing=True)
        a.record();out=fn();b.record();b.synchronize()
        if i>=8:values.append(a.elapsed_time(b))
    return dict(mean_ms=statistics.mean(values),median_ms=statistics.median(values),samples_ms=values)

@t.inference_mode()
def main():
    OUT.mkdir(exist_ok=True);lock=(ROOT/'outputs/gpu-benchmark.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    t.set_num_threads(4);t.manual_seed(20261111)
    route=Routing(ROOT/'build/sm89/librouting.so')
    checks=[];timings=[]
    for b,c,h,w,oh,ow in [(2,7,13,17,15,21),(1,96,440,420,440,676)]:
        center=t.randn(b,c,oh,ow,device='cuda',dtype=t.float16).contiguous(memory_format=t.channels_last)
        storage=t.rand(b,1,oh,ow*2,device='cuda',dtype=t.float16);cov=storage[:,:,:,::2]
        yy,xx=t.meshgrid(t.arange(h,device='cuda'),t.arange(w,device='cuda'),indexing='ij')
        for pattern in ('coherent','random_boundary'):
            grid=t.stack(((xx.float()+(ow-w)/2+.5)*2/ow-1,(yy.float()+.5)*2/oh-1),-1)[None,None].expand(b,2,h,w,2).contiguous()
            valid=t.rand(b,2,1,h,w,device='cuda',dtype=t.float32)
            if pattern=='random_boundary':
                grid.uniform_(-1.2,1.2)
                grid.reshape(-1,2)[:8]=t.tensor([[-1,-1],[1,1],[2,2],[0,0],[-1,1],[1,-1],[0,2],[2,0]],device='cuda')
                valid[:,:,:,:h//3]=0;cov[:,:,:oh//4]=0
            ref=route.gather(center,cov,grid,valid,t.float16)
            candidates=[(p,k,warp) for p in (16,32,64) for k in (16,32,64) for warp in (4,8)] if c==96 and pattern=='coherent' else [(16,64,8)]
            for p,k,warp in candidates:
                fn=lambda:gather_nhwc(center,cov,grid,valid,t.float16,pixels=p,channels=k,warps=warp)
                got=fn();ok=equal(got,ref)
                assert ok,(b,c,h,w,pattern,p,k,warp,float((got.float()-ref.float()).abs().max()))
                checks.append(dict(shape=list(ref.shape),pattern=pattern,pixels=p,channels=k,warps=warp,exact=ok))
                if c==96 and pattern=='coherent':timings.append(dict(pixels=p,channels=k,warps=warp,**bench(fn)))
            if c==96 and pattern=='coherent':baseline=bench(lambda:route.gather(center,cov,grid,valid,t.float16))
        del center,cov,storage,grid,valid,ref,got;t.cuda.empty_cache()
    joins=[]
    for ca,cb,h,w in [(96,64,220,338),(112,48,440,676)]:
        a=t.randn(1,ca,h//2,w//2,device='cuda',dtype=t.float16).contiguous(memory_format=t.channels_last)
        b=t.randn(1,cb,h,w,device='cuda',dtype=t.float16).contiguous(memory_format=t.channels_last)
        expected=t.cat((F.interpolate(a,scale_factor=2,mode='nearest'),b),1).contiguous(memory_format=t.channels_last)
        rows=[]
        for block in (256,512,1024,2048):
            for warps in (4,8):
                fn=lambda:central_join(a,b,block=block,warps=warps)
                assert equal(fn(),expected)
                rows.append(dict(block=block,warps=warps,exact=True,**bench(fn)))
        joins.append(dict(shape=list(expected.shape),candidates=sorted(rows,key=lambda r:r['median_ms'])))
    result=dict(gather_checks=checks,gather_baseline=baseline,gather_candidates=sorted(timings,key=lambda r:r['median_ms']),joins=joins)
    (OUT/'kernel-probe.json').write_text(json.dumps(result,indent=2)+'\n')
    print('gather baseline',baseline['median_ms'],'best',result['gather_candidates'][:2],flush=True)
    for r in joins:print('join',r['shape'],'best',r['candidates'][0],flush=True)

if __name__=='__main__':main()
