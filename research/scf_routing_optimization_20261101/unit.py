import sys,json
from pathlib import Path
P=Path(__file__).resolve().parent
sys.path.insert(0,'/data2/syq/code/tauray-stereo-oidn-rig-replay-data/research/stereo_oidn')
import torch
import torch.nn.functional as F
from stereo_oidn.scf_model import importance_splat
from stereo_oidn.inference_routing import Routing
@torch.inference_mode()
def main():
    assert (P/'training-paused.json').exists(),'GPU tests require verified authorized pause'
    torch.cuda.set_device(0);torch.manual_seed(312);r=Routing(library=P/'librepo-routing.so');records=[]
    for case in ('identity','random','collision','invalid','zero','extreme'):
        n,c,h,w=2,48,32,48;oh,ow=32,64
        f=torch.randn(n,c,h,w,device='cuda').half();g=torch.rand(n,h,w,2,device='cuda')*3-1.5
        v=torch.rand(n,1,h,w,device='cuda');l=(torch.randn_like(v)*5).half()
        if case=='identity':
            yy,xx=torch.meshgrid(torch.arange(h,device='cuda'),torch.arange(w,device='cuda'),indexing='ij')
            g=torch.stack(((xx+.5)/ow*2-1,(yy+.5)/oh*2-1),-1)[None].repeat(n,1,1,1)
        elif case=='collision':g.zero_()
        elif case=='zero':v.zero_()
        elif case=='extreme':l[:,:,::2]=12;l[:,:,1::2]=-12
        elif case=='invalid':
            f[0,0,0,0]=float('nan');f[1,2,1,1]=float('inf');g[0,3,3,0]=float('nan');g[1,4,4,1]=float('inf');v[0,0,5,5]=float('nan');l[1,0,6,6]=float('nan')
        a,s=importance_splat(f,g,v,l,(oh,ow));b,t=r.splat(f,g,v,l,(oh,ow));a=a.half();s=s.half()
        err=float((a.float()-b.float()).abs().max());rmse=float((a.float()-b.float()).square().mean().sqrt())
        assert torch.isfinite(b).all() and torch.isfinite(t).all()
        assert rmse<.0005 and err<.01,(case,err,rmse)
        assert float((s-t).abs().max())<.002
        records.append(dict(stage='splat',case=case,max=err,rmse=rmse))
    for layout in ('nchw','nhwc'):
        center=torch.randn(1,96,32,64,device='cuda').half();cov=torch.rand(1,1,32,64,device='cuda').half()
        if layout=='nhwc':center=center.contiguous(memory_format=torch.channels_last)
        grid=torch.rand(1,2,32,48,2,device='cuda')*3-1.5;valid=torch.rand(1,2,1,32,48,device='cuda')
        valid[:,:,:,::2]=0;cov[:,:,:,20:30]=0
        expected=[]
        for eye in range(2):
            m=valid[:,eye];support=F.grid_sample(cov.float(),grid[:,eye],align_corners=False)*m
            expected.append(F.grid_sample(center.float(),grid[:,eye],align_corners=False)*m*(support>0))
        expected=torch.stack(expected,1).half()
        for mode in (0,1):
            r.gather_mode=mode;actual=r.gather(center,cov,grid,valid,torch.float16)
            err=float((actual-expected).abs().max());rmse=float((actual.float()-expected.float()).square().mean().sqrt())
            assert err<.002 and rmse<.0001,(layout,mode,err,rmse)
            records.append(dict(stage='gather',layout=layout,mode=mode,max=err,rmse=rmse))
    (P/'unit.json').write_text(json.dumps(dict(passed=True,records=records),indent=2));print('PASS',len(records))
if __name__=='__main__':main()
