"""Bounded H1 fused-central-upsample/gather and same-scale tail-pack checks."""
import fcntl,json
from pathlib import Path
import torch as t
import torch.nn.functional as F
from stereo_oidn.inference_h1_native import gather_upsampled,concat_same_scale
ROOT=Path(__file__).resolve().parents[4]

@t.inference_mode()
def main():
    lock=(ROOT/'outputs/gpu-benchmark.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    t.manual_seed(20261111);t.set_num_threads(4);rows=[]
    for b,c,h,w,oh,ow in [(2,7,15,19,18,24),(1,64,1760,1680,1760,2704)]:
        center=t.randn(b,c,oh//2,ow//2,device='cuda',dtype=t.float16).contiguous(memory_format=t.channels_last)
        coverage=t.rand(b,1,oh,ow,device='cuda',dtype=t.float16);coverage[:,:,:oh//4]=0
        valid=t.rand(b,2,1,h,w,device='cuda');valid[:,:,:,:h//5]=0
        grid=t.rand(b,2,h,w,2,device='cuda')*2.4-1.2
        grid.reshape(-1,2)[:4]=t.tensor([[-1,-1],[1,1],[2,2],[0,0]],device='cuda')
        full=F.interpolate(center.float(),scale_factor=2,mode='nearest')
        ref=[]
        for eye in range(2):
            s=F.grid_sample(coverage.float(),grid[:,eye],align_corners=False)*valid[:,eye]
            ref.append((F.grid_sample(full,grid[:,eye],align_corners=False)*valid[:,eye]*(s>0)).half())
        reference=t.stack(ref,1);got=gather_upsampled(center,coverage,grid,valid)
        delta=got.float()-reference.float();rmse=float(delta.square().mean().sqrt());maximum=float(delta.abs().max())
        assert t.isfinite(got).all() and rmse<1e-4 and maximum<=.002,(rmse,maximum)
        rows.append(dict(shape=list(got.shape),rmse=rmse,max_abs=maximum,exact=bool(t.equal(got,reference))))
        raw=t.randn(b*2,9,h,w,device='cuda',dtype=t.float16)
        joined=concat_same_scale(got.flatten(0,1),raw)
        expected=F.pad(t.cat((got.flatten(0,1),raw),1),(0,0,0,0,0,7))
        assert t.equal(joined.contiguous().view(t.int16),expected.contiguous().view(t.int16))
        del center,coverage,valid,grid,full,ref,reference,got,delta,raw,joined,expected;t.cuda.empty_cache()
    out=ROOT/'outputs/scf-h1-native-opt-20261111';out.mkdir(exist_ok=True)
    (out/'kernel-checks.json').write_text(json.dumps(rows,indent=2)+'\n');print(json.dumps(rows,indent=2))

if __name__=='__main__':main()
