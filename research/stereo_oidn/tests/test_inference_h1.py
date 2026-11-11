"""H1 layout adapter must preserve the frozen full-resolution model graph."""
import pytest
import torch
from stereo_oidn.inference_h1 import H1Inference
from stereo_oidn.scf_h1_model import H1StereoCenterFusionOIDN
from stereo_oidn.scf_geometry import build_scf_geometry, midpoint_camera, SCFGeometry


class Meter:
    def __init__(self):self.calls=[]
    def run(self,name,fn,*args):
        self.calls.append(name)
        return fn(*args)


def example():
    torch.set_num_threads(2);torch.manual_seed(1234)
    p=torch.tensor([[1.,0,0,0],[0,1.,0,0],[0,0,-100/99.99,-1/99.99],[0,0,-1.,0]]).expand(1,2,4,4).clone()
    v=torch.eye(4).expand(1,2,4,4).clone();v[:,1,0,3]=.035
    cp,cv=midpoint_camera(p,v)
    depth=torch.full((1,2,1,32,48),2.);depth[:,:,0,8:12,9:15]=0
    g=build_scf_geometry(depth,torch.linalg.inv(p),v,cp,cv,scales=(1,),canvas_padding=(0,16))
    net=H1StereoCenterFusionOIDN().eval()
    with torch.no_grad():
        # Exercise learned importance and residual fusion, not only zero-init.
        for p in net.source_importance.parameters():p.normal_(0,.03)
        for p in net.center_fusion.residual.parameters():p.normal_(0,.03)
    return net,torch.rand(1,2,9,32,48),g


@pytest.mark.parametrize('channels_last',[False,True])
def test_layout_preserves_h1_graph_and_both_eye_stages(channels_last):
    net,x,g=example();meter=Meter()
    with torch.inference_mode():
        adapter=H1Inference(net,channels_last=channels_last)
        actual=adapter(x,g,meter);expected=net(x,g)
    torch.testing.assert_close(actual,expected,atol=3e-5,rtol=3e-5)
    assert actual.is_contiguous()
    assert meter.calls.count('network.center_trunk')==1
    assert meter.calls.count('network.gather')==meter.calls.count('network.decode_h1')==2
    assert all(torch.equal(a,b) for a,b in zip(net.state_dict().values(),adapter.net.state_dict().values()))


def test_rejects_h2_geometry_and_training_use():
    net,x,g=example();adapter=H1Inference(net)
    with pytest.raises(RuntimeError,match='Inference only'):adapter(x,g,Meter())
    with torch.inference_mode(),pytest.raises(ValueError,match='scale=1'):
        adapter(x,SCFGeometry({2:g.levels[1]},g.image_size,center_size=g.center_size),Meter())
