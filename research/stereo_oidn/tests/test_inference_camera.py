"""CPU-side camera validation; CUDA equivalence is an explicit GPU acceptance run."""
from types import SimpleNamespace
import copy
import numpy as np
import pytest
from stereo_oidn.inference_geometry import _camera_values

def fixture():
    p=SimpleNamespace(h=64,w=80,padding=16)
    projection=np.array([[1.2,0,.02,0],[0,1.3,-.01,0],[0,0,-1.01,-.1],[0,0,-1,0]],dtype=np.float64)
    cameras={}
    for name,x in [('left',-.0315),('right',.0315)]:
        pose=np.eye(4);pose[0,3]=x
        cameras[name]={k:v.T.reshape(-1).tolist() for k,v in dict(projection=projection,inverse_projection=np.linalg.inv(projection),inverse_view=pose,view=np.linalg.inv(pose)).items()}
    return p,cameras

def test_pack_and_dynamic_midpoint():
    p,c=fixture();f,d=_camera_values(p,c)
    assert f.shape==(96,) and d.shape==(96,)
    assert f.dtype==np.float32 and d.dtype==np.float64
    assert np.allclose(f[80:].reshape(4,4),np.eye(4))
    for eye in c:
        pose=np.array(c[eye]['inverse_view']).reshape(4,4).T.copy();pose[1,3]=.25
        c[eye]['inverse_view']=pose.T.reshape(-1).tolist();c[eye]['view']=np.linalg.inv(pose).T.reshape(-1).tolist()
    f2,d2=_camera_values(p,c)
    assert f2[80:].reshape(4,4)[1,3]==-.25
    assert not np.array_equal(d,d2)

@pytest.mark.parametrize('kind',['nan','inverse','scale','reflection','ambiguous','size'])
def test_invalid_camera_rejected(kind):
    p,c=fixture();c=copy.deepcopy(c)
    if kind=='nan':c['left']['view'][0]=float('nan')
    elif kind=='inverse':c['left']['projection'][0]*=2
    elif kind=='scale':c['left']['inverse_view'][0]*=2
    elif kind=='reflection':c['left']['inverse_view'][0]*=-1
    elif kind=='ambiguous':
        c['left']['inverse_view'][0]*=-1;c['left']['inverse_view'][5]*=-1
    elif kind=='size':p.w=0
    with pytest.raises(ValueError):_camera_values(p,c)
