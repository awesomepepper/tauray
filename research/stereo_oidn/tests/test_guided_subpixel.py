import io
import pytest
import torch
from stereo_oidn.scf_guided_subpixel import (
    GuidedSubpixelHead, H8LocalGuidedSubpixelOIDN, H16LocalGuidedSubpixelOIDN,
    from_local_checkpoint_network)
from stereo_oidn.scf_h8_localskip_model import H8LocalSkipDirectOIDN
from stereo_oidn.scf_h16_localskip_model import H16LocalSkipDirectOIDN
from stereo_oidn.scf_geometry import build_scf_geometry, midpoint_camera


def example(scale):
    torch.set_num_threads(2);torch.manual_seed(42)
    h,w=64,96
    p=torch.tensor([[1.,0,0,0],[0,1.,0,0],[0,0,-100/99.99,-1/99.99],[0,0,-1.,0]]).expand(1,2,4,4).clone()
    v=torch.eye(4).expand(1,2,4,4).clone();cp,cv=midpoint_camera(p,v)
    g=build_scf_geometry(torch.full((1,2,1,h,w),2.),torch.linalg.inv(p),v,cp,cv,scales=(scale,),canvas_padding=(16,16))
    return torch.rand(1,2,9,h,w),g


def test_phase_order_and_no_averaging():
    head=GuidedSubpixelHead()
    with torch.no_grad():
        for p in head.parameters():p.zero_()
        for c in range(12):
            head.conv.weight[c,64+c,1,1]=1
            head.project.weight[c,c,0,0]=1
    raw=torch.arange(2*9*8*12).float().reshape(2,9,8,12)
    result=head(torch.randn(2,64,4,6),raw)
    torch.testing.assert_close(result,raw[:,:3],atol=0,rtol=0)


@pytest.mark.parametrize('scale,baseline,cls',[(8,H8LocalSkipDirectOIDN,H8LocalGuidedSubpixelOIDN),(16,H16LocalSkipDirectOIDN,H16LocalGuidedSubpixelOIDN)])
def test_copy_forward_gradients_and_checkpoint(scale,baseline,cls):
    x,g=example(scale);old=baseline();before={k:v.clone() for k,v in old.state_dict().items()}
    net,info=from_local_checkpoint_network(old)
    assert not info['head_trained'] and len(info['removed'])==6 and len(info['new'])==4
    assert not any(k.startswith(('mono.dec_conv1a.','mono.dec_conv1b.','mono.dec_conv0.')) for k in net.state_dict())
    for k,v in before.items():
        assert torch.equal(v,old.state_dict()[k])
        if k not in info['removed']:assert torch.equal(v,net.state_dict()[k])
    net.eval()
    with torch.no_grad():
        y,d=net(x,g,return_debug=True)
        torch.testing.assert_close(net(x.flip(1),g.swapped()).flip(1),y,atol=3e-5,rtol=3e-5)
        assert y.shape==(1,2,3,64,96) and torch.isfinite(y).all() and d['private_deep_trunks']==0
    net.train();opt=torch.optim.Adam(net.parameters(),lr=1e-4);initial=net.mono.guided_head.conv.weight.detach().clone()
    for _ in range(2):
        opt.zero_grad();loss=(net(x,g)-x[:,:,:3]).square().mean();loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
        opt.step()
    assert not torch.equal(initial,net.mono.guided_head.conv.weight)
    buffer=io.BytesIO();torch.save(net.state_dict(),buffer);buffer.seek(0)
    restored=cls();restored.load_state_dict(torch.load(buffer,weights_only=True),strict=True)
    with torch.no_grad():torch.testing.assert_close(net.eval()(x,g),restored.eval()(x,g),atol=0,rtol=0)


def test_reject_incompatible_checkpoint():
    old=H16LocalSkipDirectOIDN();old.register_parameter('extra',torch.nn.Parameter(torch.zeros(1)))
    with pytest.raises(ValueError,match='checkpoint keys'):from_local_checkpoint_network(old)
