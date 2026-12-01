"""Check channel padding, view strides, batch boundaries and FP16 bit patterns."""
import fcntl
import json
from pathlib import Path
import torch as t
import torch.nn.functional as F
from stereo_oidn.inference_join_opt import join_hwc
from stereo_oidn.inference_io_decoder import join_hwc as original

@t.inference_mode()
def main():
    root=Path(__file__).resolve().parents[4]
    lock=(root/'outputs/gpu-benchmark.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    t.manual_seed(20261111)
    rows=[]
    for n,ca,cb,h,w,pad in [(2,64,9,18,22,7),(3,7,5,14,10,3),(1,96,32,4,2,0),(2,112,48,22,18,0),
                          (2,64,9,1760,1680,7),(2,96,32,880,840,0),(2,112,48,440,420,0),(2,96,64,220,210,0)]:
        for layout in ('nchw','nhwc','sliced'):
            a=t.randn(n,ca,h//2,w//2,device='cuda',dtype=t.float16)
            b=t.randn(n,cb,h,w,device='cuda',dtype=t.float16)
            a.flatten()[:6]=t.tensor([0.,-0.,1.,-1.,65504.,-65504.],device='cuda',dtype=t.float16)
            if layout=='nhwc':
                a=a.contiguous(memory_format=t.channels_last)
                storage=t.zeros(n,cb+7,h,w,device='cuda',dtype=t.float16).contiguous(memory_format=t.channels_last)
                storage[:,:cb].copy_(b);b=storage[:,:cb]
            elif layout=='sliced':
                aa=t.zeros(n,ca+2,h//2,w+2,device='cuda',dtype=t.float16)
                bb=t.zeros(n,cb+2,h,w*2+2,device='cuda',dtype=t.float16)
                aa[:,1:ca+1,:,1:w+1:2].copy_(a);bb[:,1:cb+1,:,1:w*2+1:2].copy_(b)
                a=aa[:,1:ca+1,:,1:w+1:2];b=bb[:,1:cb+1,:,1:w*2+1:2]
            expected=t.cat([F.interpolate(a,scale_factor=2,mode='nearest'),b,t.zeros(n,pad,h,w,device='cuda',dtype=t.float16)],1)
            before=original(a,b,pad);after=join_hwc(a,b,pad)
            assert t.equal(after.contiguous().view(t.int16),expected.contiguous().view(t.int16))
            assert t.equal(after.contiguous().view(t.int16),before.contiguous().view(t.int16))
            assert after.is_contiguous(memory_format=t.channels_last)
            rows.append(dict(shape=list(after.shape),layout=layout,pad=pad,bitwise_equal=True))
    (root/'outputs/scf-common-opt-20261111/join-validation.json').write_text(json.dumps(rows,indent=2)+'\n')
    print('PASS',len(rows),'stride/padding/bit-pattern cases')

if __name__=='__main__':main()
