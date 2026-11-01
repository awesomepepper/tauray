"""Keep original GPU midpoint arithmetic; move validation and packing to CPU."""
from exp_common import *
packaged=module('geometry_hybrid',R/'research/stereo_oidn/stereo_oidn/inference_geometry.py')
def update(p,cameras):
    packaged.update_camera(p,cameras,preserve_gpu_midpoint=False)
    rotations=p.iv[...,:3,:3].float()
    u,s,vh=t.linalg.svd(rotations.mean(1))
    correction=t.eye(3,device=u.device).expand(len(u),-1,-1).clone()
    correction[:,-1,-1]=t.linalg.det(u@vh)
    pose=t.eye(4,device=u.device).expand(len(u),-1,-1).clone()
    pose[:,:3,:3]=u@correction@vh
    pose[:,:3,3]=p.iv[:,:,:3,3].float().mean(1)
    p.cv.copy_(t.linalg.inv(pose))
