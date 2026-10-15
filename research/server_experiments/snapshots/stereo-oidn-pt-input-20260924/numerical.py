from pt_common import *
import importlib

def main():
    configure_gpu(0);torch.set_num_threads(4);verify_sources();checks=[]
    plan=read(BASE/'plan.json')
    for name in ['loss','ssim','color','model','dataset','tza']:
        module=importlib.import_module(name);p=Path(module.__file__).resolve()
        assert p.parent==BASE/'upstream/training';assert sha(p)==plan['upstream'][str(p.relative_to(BASE))]
        checks.append(record(p))
    from ssim import ms_ssim
    dev='cuda:0';objective=official.official_loss().to(dev);structure=objective.losses[1].msssim
    assert structure.win.shape[-1]==11 and torch.equal(structure.weights,torch.tensor([.2]*5,device=dev))
    torch.manual_seed(51);x=torch.rand(2,3,256,256,device=dev,requires_grad=True);y=torch.rand_like(x)
    a=objective(x,y);b=.16*torch.abs(x-y).mean()+.84*(1-ms_ssim(x,y,data_range=1.,weights=structure.weights))
    ga=torch.autograd.grad(a,x,retain_graph=True)[0];gb=torch.autograd.grad(b,x)[0]
    assert torch.allclose(a,b,atol=1e-7) and torch.allclose(ga,gb,atol=1e-8,rtol=1e-5)
    initial={}
    for kind in ['pa','mono-ft']:
        net=model(kind);initial[kind]=dict(info=net.initialization,sha256=official.state_hash(net))
        assert all(p.requires_grad for p in net.parameters())
    # Exact full-frame paired augmentation parity against independent Torch ops.
    ds=PTDataset(True);parity=[]
    for index in [0,1,8,9,10,11,18,19]:
        s=ds.samples[index];m=read(DATA/'cache'/s['state']/'state.json');aux=np.load(m['aux_cache'])
        if aux.shape[1]==9:aux=aux[:,3:9]
        xx=torch.from_numpy(np.concatenate([np.load(s['color_cache']),aux],1));yy=torch.from_numpy(np.load(m['target_cache']))
        gen=torch.Generator().manual_seed(20260924+100000+index)
        cp=torch.randperm(3,generator=gen).tolist();normal=torch.randperm(3,generator=gen).tolist()
        xx=xx[:,cp+[c+3 for c in cp]+[c+6 for c in normal]];yy=yy[:,cp]
        vf,hf,tr=[torch.rand((),generator=gen).item()<.5 for _ in range(3)]
        for axis,flag in [(-2,vf),(-1,hf)]:
            if flag:xx=xx.flip(axis);yy=yy.flip(axis)
        if tr:xx=xx.transpose(-1,-2);yy=yy.transpose(-1,-2)
        if torch.rand((),generator=gen).item()<.01:xx[:,:3]=0;yy[:]=0
        actual=ds[index];assert torch.equal(xx,actual['input']) and torch.equal(yy,actual['target'])
        original={k:np.load(m['geometry'][k]) for k in GEO}
        flags=(hf,vf,True) if tr else (vf,hf,False)
        recovered=official.full_geometry({k:v.numpy() for k,v in actual['geometry'].items()},flags)
        assert all(np.array_equal(recovered[k],original[k]) for k in GEO)
        parity.append(s['id'])
    write(ROOT/'audits/numerical.json',dict(complete=True,imports=checks,loss=float(a.detach()),loss_gradient_parity=True,
        initialization=initial,exact_augmentation_geometry_inverse=parity,test_not_used=True))
    print('NUMERICAL PASS',flush=True)

if __name__=='__main__':main()
