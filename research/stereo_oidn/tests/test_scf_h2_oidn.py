"""H2 is a parallel cut of H4-return, not an upsampled 96-channel return."""
from unittest.mock import patch
import torch
from stereo_oidn.scf_geometry import build_scf_geometry,midpoint_camera,SCFGeometry
from stereo_oidn.scf_h2_model import H2StereoCenterFusionOIDN,MODEL_ID
from stereo_oidn.train import build_model

def example():
    torch.set_num_threads(2)
    p=torch.tensor([[1.,0,0,0],[0,1.,0,0],[0,0,-100/99.99,-1/99.99],[0,0,-1.,0]]).expand(1,2,4,4).clone()
    v=torch.eye(4).expand(1,2,4,4).clone()
    cp,cv=midpoint_camera(p,v)
    g=build_scf_geometry(torch.full((1,2,1,32,48),2.),torch.linalg.inv(p),v,cp,cv)
    return torch.rand(1,2,9,32,48),g

def test_parallel_cut_positions_and_native_tail():
    x,g=example();net,cfg=build_model(MODEL_ID)
    assert isinstance(net,H2StereoCenterFusionOIDN) and cfg['centering_scale']==2
    with patch.object(net.mono,'run_pool1_to_h2_compact',wraps=net.mono.run_pool1_to_h2_compact) as trunk:
        with patch.object(net.mono.dec_conv2b,'forward',wraps=net.mono.dec_conv2b.forward) as dec:
            with patch.object(net.mono,'decode_h2_to_output_compact',wraps=net.mono.decode_h2_to_output_compact) as tail:
                y,d=net(x,g,return_debug=True)
                assert trunk.call_count==dec.call_count==1
                assert trunk.call_args.args[0].shape==(1,32,16,24)
                assert dec.call_args.args[0].shape[0]==1
                assert tail.call_args.args[0].shape==(2,64,16,24)
                assert tail.call_args.args[1].shape==(2,9,32,48)
    assert y.shape==(1,2,3,32,48)
    assert d['gather_after']=='dec_conv2b_relu' and d['return_channels']==64
    assert net.local_skip_scales==(1,)

def test_identity_and_same_scale_geometry():
    x,g=example();x[:,1]=x[:,0];net=H2StereoCenterFusionOIDN()
    only2=SCFGeometry({2:g.levels[2]},g.image_size,g.schema)
    with torch.no_grad():
        actual=net(x,only2)
        expected=net.mono(x.flatten(0,1)).reshape(1,2,3,32,48)
    torch.testing.assert_close(actual,expected,atol=3e-5,rtol=3e-5)

def test_all_parameters_receive_finite_gradients():
    x,g=example();net=H2StereoCenterFusionOIDN()
    opt=torch.optim.Adam(net.parameters(),lr=1e-4)
    for _ in range(3):
        opt.zero_grad();loss=net(x,g).square().mean();loss.backward()
        assert torch.isfinite(loss)
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
        opt.step()
