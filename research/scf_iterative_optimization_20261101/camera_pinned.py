"""Candidate: validate/update camera constants on CPU each frame; two GPU copies.

No temporal cache and no assumption that cameras are static or rectified.
"""
import numpy as np
import torch
def update(p,cameras,storage=None):
    def pair(key,dtype):
        result=np.stack([np.asarray(cameras[e][key],dtype=dtype).reshape(4,4).T for e in ('left','right')])
        if not np.isfinite(result).all():raise ValueError('nonfinite camera')
        return result
    ip=pair('inverse_projection',np.float32);iv=pair('inverse_view',np.float32);projection=pair('projection',np.float32)
    if not np.allclose(projection@ip,np.eye(4),atol=2e-4,rtol=1e-4):raise ValueError('projection inverse mismatch')
    rotations=iv[:,:3,:3]
    if not np.allclose(rotations.transpose(0,2,1)@rotations,np.eye(3),atol=1e-4,rtol=1e-5):raise ValueError('nonrigid camera')
    if not np.allclose(np.linalg.det(rotations),1,atol=1e-4,rtol=1e-5):raise ValueError('improper camera rotation')
    u,s,vh=np.linalg.svd(rotations.mean(0))
    if s.min()<.1:raise ValueError('ambiguous midpoint rotation')
    correction=np.eye(3,dtype=np.float32);correction[-1,-1]=np.linalg.det(u@vh)
    pose=np.eye(4,dtype=np.float32);pose[:3,:3]=u@correction@vh;pose[:3,3]=iv[:,:3,3].mean(0)
    cp=projection.mean(0);cv=np.linalg.inv(pose)
    expected=np.asarray([0,0,-1,0],np.float32)
    if not np.allclose(np.linalg.inv(ip)[:,3],expected,atol=1e-5,rtol=1e-5):raise ValueError('unsupported perspective')
    if not np.allclose(cp[3],expected,atol=1e-5,rtol=1e-5):raise ValueError('unsupported center perspective')
    cp=cp.copy();cp[0]*=p.w/(p.w+2*p.padding)
    device=p.raw_xy.device
    values32=np.concatenate((ip.reshape(-1),iv.reshape(-1),cp.reshape(-1),cv.reshape(-1)))
    ip64=pair('inverse_projection',np.float64);iv64=pair('inverse_view',np.float64)
    pv64=pair('projection',np.float64)@pair('view',np.float64)
    values64=np.concatenate((ip64.reshape(-1),iv64.reshape(-1),pv64.reshape(-1)))
    # PyTorch pinned allocator tracks the async transfer lifetime. No reused or
    # mutated source buffer can race a prior frame's copy.
    host=torch.empty(1152,dtype=torch.uint8,pin_memory=True)
    host[:384].view(torch.float32).copy_(torch.from_numpy(values32))
    host[384:].view(torch.float64).copy_(torch.from_numpy(values64))
    if storage is None:packed=host.to(device,non_blocking=True)
    else:
        assert storage.device==device and storage.dtype==torch.uint8 and storage.shape==(1152,)
        packed=storage;packed.copy_(host,non_blocking=True)
    p.camera_storage=packed
    f=packed[:384].view(torch.float32);d=packed[384:].view(torch.float64)
    p.ip=f[:32].view(1,2,4,4);p.iv=f[32:64].view(1,2,4,4)
    p.cp=f[64:80].view(1,4,4);p.cv=f[80:96].view(1,4,4)
    p.ip64=d[:32].view(2,4,4);p.iv64=d[32:64].view(2,4,4);p.pv64=d[64:96].view(2,4,4)
    p.camera_updates+=1
