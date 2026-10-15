from adapter import *
import time

def main():
    torch.set_num_threads(4);check_source(True);start=time.time();checks=[]
    # Algebraic parity of a split convolution needs full FP32, not TF32 kernels.
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    v=torch.tensor([[[[1.,3.,99.]]]],device='cuda',requires_grad=True)
    grid=torch.tensor([[[[-2/3,0],[-2/3,0],[-2/3,0]]]],device='cuda')
    z=torch.tensor([[[[1.,1.01,2.]]]],device='cuda');m=torch.ones_like(z)
    logits=torch.zeros_like(z,requires_grad=True)
    out,support=soft_depth_splat(v,grid,z,m,logits)
    expected=(1+3*math.exp(-1))/(1+math.exp(-1))
    assert abs(float(out[0,0,0,0].detach())-expected)<1e-5
    out.sum().backward();assert logits.grad[0,0,0,1].abs()>0 and v.grad[0,0,0,2]==0
    assert torch.isfinite(logits.grad).all();checks.append(dict(soft_collision=True,far_surface_rejected=True,importance_gradient=True))
    masked,_=soft_depth_splat(v.detach(),grid,z,torch.zeros_like(m),logits.detach());assert masked.count_nonzero()==0
    mono,_=build_model('mono-ft');mono=mono.cuda().eval()
    baseline,_=build_model('pa');baseline_state={k:v.clone() for k,v in baseline.state_dict().items()}
    h=w=256;y,x=torch.meshgrid(torch.arange(h,device='cuda'),torch.arange(w,device='cuda'),indexing='ij')
    grid=torch.stack(((x+.5)*2/w-1,(y+.5)*2/h-1),-1).float()[None,None].repeat(1,2,1,1,1)
    g={k:torch.ones(1,2,1,h,w,device='cuda') for k in GEO_FIELDS if k not in ('eye_to_center_splat','center_to_eye_grid')}
    g.update(eye_to_center_splat=grid,center_to_eye_grid=grid.clone());g['risk_mask'].zero_()
    torch.manual_seed(7);x=torch.rand(1,2,9,h,w,device='cuda');target=torch.rand(2,3,h,w,device='cuda')
    for kind in ('pa-v','pa-w','pa-vw'):
        net=VariantPair(kind).cuda().eval()
        assert all(torch.equal(v,mono.state_dict()[k]) for k,v in net.network.mono.state_dict().items())
        assert all(torch.equal(net.network.state_dict()[k].cpu(),v) for k,v in baseline_state.items())
        assert all(p.requires_grad for p in net.parameters())
        with torch.no_grad():
            a=net(x,g);b=net(x.flip(1),{k:v.flip(1) for k,v in g.items()}).flip(1)
            assert torch.allclose(a,b,atol=2e-5,rtol=2e-5)
            if kind in ('pa-v','pa-vw'):
                closed={k:v.clone() for k,v in g.items()};closed['stereo_safe_mask'].zero_()
                got=net(x,closed);want=mono(x.flatten(0,1)).reshape_as(got)
                error=float((got-want).abs().max());assert torch.allclose(got,want,atol=2e-5,rtol=2e-5),error
                changed=x.clone();changed[:,1]=torch.rand_like(changed[:,1])
                assert torch.equal(net(changed,closed)[:,0],got[:,0])
                checks.append(dict(kind=kind,closed_route_mono_max_abs=error,private_eye_independent=True))
        # Fractional compressed map creates genuine same-eye collisions.
        gg={k:v.clone() for k,v in g.items()};gg['eye_to_center_splat'][...,0]*=.8
        before=state_hash(net);opt=torch.optim.Adam(net.parameters(),lr=5e-5)
        pred=net(x,gg);loss=official_loss().cuda()(pred.flatten(0,1),target);loss.backward()
        assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)
        if kind!='pa-v':assert net.network.source_importance[-1].weight.grad.abs().sum()>0
        opt.step();assert state_hash(net)!=before
        checks.append(dict(kind=kind,official_32_tensors_exact=True,common_PA_initialization_exact=True,eye_swap=True,forward_backward_optimizer=True,
            loss=float(loss.detach()),parameters=sum(p.numel() for p in net.parameters())))
        del net,opt,pred,loss
    write(OUT/'audits/unit.json',dict(complete=True,checks=checks,seconds=time.time()-start,python=sys.executable,
        code=record(OUT/'code/pa_variants.py')))
    print('UNIT PASS',json.dumps(checks),flush=True)

if __name__=='__main__':main()
