from staged import *
from fast_gather import fused_gather
@torch.inference_mode()
def main():
    setup();torch.manual_seed(1925);records=[]
    for layout in ('nchw','channels_last'):
        for h,w,hc,wc in ((16,24,16,40),(440,420,440,676)):
            center=torch.randn((1,96,hc,wc),device='cuda',dtype=torch.float16)
            if layout=='channels_last':center=center.contiguous(memory_format=torch.channels_last)
            cov=torch.rand((1,1,hc,wc),device='cuda',dtype=torch.float16);cov[:,:,:8,:8]=0
            grid=torch.rand((1,2,h,w,2),device='cuda')*2.4-1.2
            grid[:,:,0,:8]=grid.new_tensor([-1.,1.]);grid[:,:,1,:8]=2.
            valid=(torch.rand((1,2,1,h,w),device='cuda')>.1).float()
            out=fused_gather(center,cov,grid,valid,torch.float16)
            expected=[]
            for e in range(2):
                support=F.grid_sample(cov.float(),grid[:,e],align_corners=False)*valid[:,e]
                v=F.grid_sample(center.float(),grid[:,e],align_corners=False)*valid[:,e]*(support>0)
                expected.append(v)
            expected=torch.stack(expected,1).half();d=out.float()-expected.float()
            r=dict(layout=layout,shape=[h,w,hc,wc],max_abs=float(d.abs().max()),rmse=float(d.square().mean().sqrt()),finite=bool(torch.isfinite(out).all()))
            assert r['finite'] and r['max_abs']<=.004 and r['rmse']<.0001,r
            records.append(r)
    write(P/'gather-unit-tests.json',dict(complete=True,records=records,source=sha(P/'fast_gather.py')));print(records)
if __name__=='__main__':main()
