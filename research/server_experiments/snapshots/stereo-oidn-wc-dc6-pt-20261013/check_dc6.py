from common import *
Pair=DC6Pair
MODEL_ID=DirectConcat6OIDN.model_id
import inspect,copy

def main():
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    mono,info=base.build_model('mono-ft');net=Pair()
    assert info['exact_load'] and info['official_tensor_count']==32
    assert Path(inspect.getfile(DirectConcat6OIDN)).resolve()==OUT/'code/direct_concat.py'
    assert MODEL_REGISTRY[MODEL_ID] is Pair
    for k,v in mono.state_dict().items():
        n=net.network.state_dict()[k]
        if k=='enc_conv0.weight':assert torch.equal(n[:,:9],v*.5) and torch.equal(n[:,9:],v*.5)
        elif k=='dec_conv1a.weight':assert torch.equal(n[:,:64],v[:,:64]) and torch.equal(n[:,64:73],v[:,64:]*.5) and torch.equal(n[:,73:],v[:,64:]*.5)
        elif k in ('dec_conv0.weight','dec_conv0.bias'):assert torch.equal(n[:3],v) and torch.equal(n[3:],v)
        else:assert torch.equal(n,v),k
    assert all(p.requires_grad for p in net.parameters())
    assert sum(p.numel() for p in net.parameters())-sum(p.numel() for p in mono.parameters())==8643
    mono=mono.cuda().eval();net=net.cuda().eval();torch.manual_seed(20261012)
    errors={}
    for h,w in [(64,80),(80,64)]:
        x=torch.rand(2,2,9,h,w,device='cuda')
        with torch.no_grad():
            ref=mono(x.mean(1));out=net(x)
            assert out.shape==(2,2,3,h,w)
            err=float((out-ref[:,None]).abs().max());assert torch.allclose(out,ref[:,None].expand_as(out),atol=3e-5,rtol=3e-5),err
            same=x[:,0:1].expand(-1,2,-1,-1,-1);actual=net(same);expected=mono(x[:,0])
            eq=float((actual-expected[:,None]).abs().max());assert torch.allclose(actual,expected[:,None].expand_as(actual),atol=3e-5,rtol=3e-5)
            errors[str((h,w))]=dict(mean_input=err,identical_eyes=eq)
    net.train();before=copy.deepcopy(net.state_dict());opt=torch.optim.Adam(net.parameters(),lr=5e-5)
    x=torch.rand(1,2,9,64,80,device='cuda');target=torch.rand(1,2,3,64,80,device='cuda');target[:,1]*=.1
    loss=(net(x)-target).square().mean();loss.backward()
    for p in (net.network.enc_conv0.weight,net.network.dec_conv1a.weight,net.network.dec_conv0.weight):
        assert torch.isfinite(p.grad).all() and p.grad.abs().sum()>0
    g=net.network.dec_conv0.weight.grad
    assert (g[:3]-g[3:]).abs().max()>0
    opt.step()
    for k in ('network.enc_conv0.weight','network.dec_conv1a.weight','network.dec_conv0.weight'):assert not torch.equal(net.state_dict()[k],before[k])
    assert not torch.equal(net.network.dec_conv0.weight[:3],net.network.dec_conv0.weight[3:])
    copy_net=Pair().cuda();copy_net.load_state_dict(net.state_dict(),strict=True)
    assert state_hash(copy_net)==state_hash(net)
    with torch.no_grad():assert torch.equal(copy_net(x),net(x))
    write(OUT/'audits/model-check-dc6.json',dict(complete=True,skipped=0,official=info,source=record(OUT/'code/direct_concat.py'),
        exact_weight_mapping=True,initial_equivalence_errors=errors,independent_head_gradients=True,optimizer_updated=True,
        checkpoint_roundtrip=True,extra_parameters=8643,parameters=sum(p.numel() for p in net.parameters()),gpu=torch.cuda.get_device_name(0)))
    print('MODEL_CHECK_PASSED',errors,flush=True)
if __name__=='__main__':main()
