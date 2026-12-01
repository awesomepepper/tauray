from common import *
from stereo_oidn.kernel5 import reference,apply_kernel5,OFFSETS
from stereo_oidn.scf_kernel_head import KernelHead5
from stereo_oidn.scf_geometry import SCFGeometry,SCFLevel
import torch.nn.functional as F

def main():
    torch.set_num_threads(4);seed_all(20261111)
    rows=[]
    for shape in [(1,1,1),(2,2,3),(4,7,11),(2,16,19)]:
        b,h,w=shape
        l=torch.randn(b,25,h,w,device='cuda',requires_grad=True)
        c=torch.rand(b,3,h,w,device='cuda',requires_grad=True)
        a,weights=reference(l,c,True);z=apply_kernel5(l,c)
        torch.testing.assert_close(z,a,atol=3e-7,rtol=2e-6)
        assert (weights>=0).all();torch.testing.assert_close(weights.sum(1),torch.ones_like(weights[:,0]),atol=2e-7,rtol=2e-6)
        g=torch.randn_like(a)
        ra=torch.autograd.grad(a,(l,c),g);rz=torch.autograd.grad(z,(l,c),g)
        for x,y in zip(ra,rz):torch.testing.assert_close(x,y,atol=3e-6,rtol=2e-5)
        constant=torch.arange(1,b+1,device='cuda')[:,None,None,None].float().expand(b,3,h,w).contiguous()
        torch.testing.assert_close(apply_kernel5(l,constant),constant,atol=2e-6,rtol=2e-6)
        onehot=torch.full_like(l,-torch.inf);onehot[:,12]=0
        torch.testing.assert_close(apply_kernel5(onehot,c),c,atol=0,rtol=0)
        # Four distinct batch/eye lanes must remain independent.
        independent=torch.cat([apply_kernel5(l[i:i+1],c[i:i+1]) for i in range(b)])
        torch.testing.assert_close(z,independent,atol=0,rtol=0)
        # Explicit offset convention, including edge halo and orientation.
        for k,(dy,dx) in enumerate(OFFSETS):
            only=torch.full_like(l,-torch.inf);only[:,12]=0
            ys=slice(max(0,-dy),min(h,h-dy));xs=slice(max(0,-dx),min(w,w-dx))
            only[:,12,ys,xs]=-torch.inf;only[:,k,ys,xs]=0
            filtered=apply_kernel5(only,c)
            torch.testing.assert_close(filtered[:,:,ys,xs],c[:,:,max(0,dy):min(h,h+dy),max(0,dx):min(w,w+dx)],atol=0,rtol=0)
        rows.append(dict(shape=shape,forward_max_abs=float((a-z).abs().max()),logits_grad_max_abs=float((ra[0]-rz[0]).abs().max()),input_grad_max_abs=float((ra[1]-rz[1]).abs().max())))
    # Production AMP storage types still use FP32 softmax/accumulation.
    for dtype in (torch.float16,torch.bfloat16):
        l=torch.randn(2,25,13,17,device='cuda',dtype=dtype,requires_grad=True)
        c=torch.rand(2,3,13,17,device='cuda',dtype=dtype,requires_grad=True)
        a=reference(l,c);z=apply_kernel5(l,c);g=torch.randn_like(a)
        torch.testing.assert_close(z,a,atol=4e-7,rtol=2e-6)
        ga=torch.autograd.grad(a,(l,c),g);gz=torch.autograd.grad(z,(l,c),g)
        for u,v in zip(ga,gz):torch.testing.assert_close(u,v,atol=2e-3,rtol=1e-2)
    l=torch.zeros(1,25,8,9,device='cuda');c=torch.rand(1,3,8,9,device='cuda')
    _,weights=reference(l,c,True)
    torch.testing.assert_close(weights[0,12,0,0],torch.tensor(1/9,device='cuda'))
    torch.testing.assert_close(weights[0,12,0,4],torch.tensor(1/15,device='cuda'))
    torch.testing.assert_close(weights[0,12,4,4],torch.tensor(1/25,device='cuda'))
    valid=F.unfold(torch.ones(1,1,8,9,device='cuda'),5,padding=2).view(1,25,8,9).bool()
    assert (weights[~valid]==0).all()
    poison=l.masked_fill(~valid,10000.)
    torch.testing.assert_close(apply_kernel5(poison,c),apply_kernel5(l,c),atol=0,rtol=0)
    dl=torch.randn(1,25,2,3,dtype=torch.double,requires_grad=True)
    dc=torch.rand(1,3,2,3,dtype=torch.double,requires_grad=True)
    assert torch.autograd.gradcheck(reference,(dl,dc))
    fl=(torch.randn(1,25,2,3,device='cuda')*.2).requires_grad_();fc=torch.rand(1,3,2,3,device='cuda',requires_grad=True)
    assert torch.autograd.gradcheck(apply_kernel5,(fl,fc),eps=2e-3,atol=2e-4,rtol=1e-2)
    head=KernelHead5().cuda();h2=torch.rand(2,64,8,10,device='cuda');raw=torch.rand(2,9,16,20,device='cuda')
    project=head.project.weight.view(16,4,32,1,1)
    assert all(torch.equal(project[:,0],project[:,i]) for i in range(4))
    initial,weights=reference(head.predict_logits(h2,raw),raw[:,:3],True)
    center=weights[:,12,2:-2,2:-2]
    assert (center-.5).abs().max()<.01
    before={k:v.detach().clone() for k,v in head.named_parameters()}
    opt=torch.optim.Adam(head.parameters(),lr=2e-6)
    out=head(h2,raw);out.square().mean().backward()
    grads={k:float(p.grad.float().norm()) for k,p in head.named_parameters()}
    assert all(math.isfinite(v) and v>0 for v in grads.values())
    opt.step();changed={k:bool((v!=before[k]).any()) for k,v in head.named_parameters()};assert all(changed.values())
    pair=Pair().cuda().eval();net=pair.network
    b,h,w=2,32,48
    yy,xx=torch.meshgrid(torch.arange(h//8,device='cuda'),torch.arange(w//8,device='cuda'),indexing='ij')
    grid=torch.stack(((xx+.5)*2/(w//8)-1,(yy+.5)*2/(h//8)-1),-1)[None,None].expand(b,2,-1,-1,-1).contiguous()
    valid=torch.ones(b,2,1,h//8,w//8,device='cuda');depth=torch.rand_like(valid)+1
    geo=SCFGeometry({8:SCFLevel(grid,valid,depth,valid)},(h,w),schema='scf-wide-canvas-v2',center_size=(h,w))
    swapped=SCFGeometry({8:SCFLevel(grid.flip(1),valid.flip(1),depth.flip(1),valid.flip(1))},(h,w),schema='scf-wide-canvas-v2',center_size=(h,w))
    x=torch.rand(b,2,9,h,w,device='cuda')
    with torch.no_grad():
        a=net(x,geo);z=net(x.flip(1),swapped).flip(1)
    torch.testing.assert_close(a,z,atol=2e-6,rtol=2e-5)
    write(RUN/'audits/kernel-tests.json',dict(complete=True,numeric=rows,reference_double_gradcheck=True,optimized_fp32_gradcheck=dict(eps=.002,atol=.0002,rtol=.01),offset_order=OFFSETS,center_initial_range=[float(center.min()),float(center.max())],head_gradient_norms=grads,head_parameters_updated=changed,eye_exchange_max_abs=float((a-z).abs().max()),inheritance=pair.initialization,amp_storage_tested=['float16','bfloat16'],invalid_logits_ignored=True,fast_math=False))
    print('ALL KERNEL TESTS PASSED',flush=True)
if __name__=='__main__':main()
