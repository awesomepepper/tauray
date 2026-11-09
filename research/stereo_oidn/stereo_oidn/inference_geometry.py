"""Opt-in SCF camera and sparse geometry preparation. No train-path changes.

Camera values are recomputed every frame; no stale depth/visibility/camera cache.
Native libraries are explicit. FP64 surface geometry is retained in visibility.
"""
import ctypes as C
from pathlib import Path
import numpy as np
import torch

def _camera_values(p,cameras):
    if p.h<=0 or p.w<=0 or p.padding<0:raise ValueError('invalid image/canvas dimensions')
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
    values32=np.concatenate((ip.reshape(-1),iv.reshape(-1),cp.reshape(-1),cv.reshape(-1)))
    ip64=pair('inverse_projection',np.float64);iv64=pair('inverse_view',np.float64)
    pv64=pair('projection',np.float64)@pair('view',np.float64)
    values64=np.concatenate((ip64.reshape(-1),iv64.reshape(-1),pv64.reshape(-1)))
    return values32,values64

def update_camera(p,cameras,*,async_copy=False,storage=None,preserve_gpu_midpoint=True):
    """Revalidate/recompute every frame. Optional stream-ordered fixed storage.

    p provides h,w,padding,raw_xy,camera_updates and receives camera tensors.
    With storage, callers must serialize update/use on the same CUDA stream.
    """
    if torch.is_grad_enabled():raise RuntimeError('Inference only')
    device=p.raw_xy.device
    assert device==torch.device('cuda',torch.cuda.current_device())
    values32,values64=_camera_values(p,cameras)
    if async_copy:
        host=torch.empty(1152,dtype=torch.uint8,pin_memory=True)
        host[:384].view(torch.float32).copy_(torch.from_numpy(values32))
        host[384:].view(torch.float64).copy_(torch.from_numpy(values64))
        if storage is None:packed=host.to(device,non_blocking=True)
        else:
            assert storage.device==device and storage.dtype==torch.uint8 and storage.shape==(1152,)
            packed=storage;packed.copy_(host,non_blocking=True)
        p.camera_storage=packed
        f=packed[:384].view(torch.float32);d=packed[384:].view(torch.float64)
    else:
        if storage is not None:raise ValueError('fixed storage requires async_copy')
        f=torch.from_numpy(values32).to(device);d=torch.from_numpy(values64).to(device)
    p.ip=f[:32].view(1,2,4,4);p.iv=f[32:64].view(1,2,4,4)
    p.cp=f[64:80].view(1,4,4);p.cv=f[80:96].view(1,4,4)
    p.ip64=d[:32].view(2,4,4);p.iv64=d[32:64].view(2,4,4);p.pv64=d[64:96].view(2,4,4)
    if preserve_gpu_midpoint:
        # Same GPU arithmetic as the reference, without repeated host readbacks
        # for validation. _camera_values already validated the current metadata.
        rotations=p.iv[...,:3,:3].float()
        u,s,vh=torch.linalg.svd(rotations.mean(1))
        correction=torch.eye(3,device=u.device).expand(len(u),-1,-1).clone()
        correction[:,-1,-1]=torch.linalg.det(u@vh)
        pose=torch.eye(4,device=u.device).expand(len(u),-1,-1).clone()
        pose[:,:3,:3]=u@correction@vh
        pose[:,:3,3]=p.iv[:,:,:3,3].float().mean(1)
        p.cv.copy_(torch.linalg.inv(pose))
    p.camera_updates+=1

class Visibility:
    def __init__(self,library,*,scale=4):
        if scale not in (2,4,8,16):raise ValueError('Supported sampling scales are H2, H4, H8 and H16')
        self.scale=scale
        if torch.cuda.get_device_capability()!=(8,6):raise ValueError('Validated for SM86 only')
        self.lib=C.CDLL(str(Path(library).resolve(strict=True)))
        self.fn=getattr(self.lib,'scf_confidence' if scale==4 else f'scf_confidence_h{scale}')
        self.fn.argtypes=[C.c_void_p]*8+[C.c_int]*2+[C.POINTER(C.c_longlong),C.c_void_p]
    def __call__(self,depth,normal,material,key,ip,iv,pv,xx=None,yy=None):
        assert not torch.is_grad_enabled()
        assert all(v.device==depth.device and v.is_cuda for v in (depth,normal,material,key,ip,iv,pv))
        assert depth.device==torch.device('cuda',torch.cuda.current_device())
        assert depth.dtype==normal.dtype==material.dtype==torch.float32 and key.dtype==torch.int32
        assert ip.dtype==iv.dtype==pv.dtype==torch.float64
        assert depth.shape[:2]==(2,1)
        h,w=depth.shape[-2:];s=self.scale;assert h%s==w%s==0 and min(h,w)>0
        assert normal.shape==(2,3,h,w) and material.shape==(2,4,h,w) and key.shape==(2,2,h,w)
        assert ip.shape==iv.shape==pv.shape==(2,4,4)
        ip,iv,pv=[a.contiguous() for a in (ip,iv,pv)]
        out=torch.empty((1,2,1,h//s,w//s),device=depth.device,dtype=torch.float32)
        st=(C.c_longlong*16)(*depth.stride(),*normal.stride(),*material.stride(),*key.stride())
        rc=self.fn(depth.data_ptr(),normal.data_ptr(),material.data_ptr(),key.data_ptr(),ip.data_ptr(),iv.data_ptr(),pv.data_ptr(),out.data_ptr(),h,w,st,torch.cuda.current_stream().cuda_stream)
        if rc:raise RuntimeError(rc)
        return out

class Geometry:
    def __init__(self,library):
        if torch.cuda.get_device_capability()!=(8,6):raise ValueError('Validated for SM86 only')
        self.lib=C.CDLL(str(Path(library).resolve(strict=True)))
        self.lib.scf_geometry.argtypes=[C.c_void_p]*10+[C.c_int]*2+[C.POINTER(C.c_longlong),C.c_void_p]
    def __call__(self,d,ip,iv,cp,cv,raw,fc):
        assert not torch.is_grad_enabled()
        assert all(a.is_cuda and a.device==d.device and a.dtype==torch.float32 for a in (d,ip,iv,cp,cv,raw,fc))
        assert d.device==torch.device('cuda',torch.cuda.current_device()) and d.shape[:3]==(1,2,1)
        h,w=d.shape[-2:];assert min(h,w)>0 and 2*h*w<2**31
        assert raw.shape==(1,2,2,h,w) and fc.shape==(4,h,w)
        assert ip.shape==iv.shape==(1,2,4,4) and cp.shape==cv.shape==(1,4,4)
        ip,iv,cp,cv=[x.contiguous() for x in (ip,iv,cp,cv)]
        g=torch.empty((1,2,h,w,2),device=d.device,dtype=d.dtype);v=torch.empty_like(d,memory_format=torch.contiguous_format);z=torch.empty_like(v)
        st=(C.c_longlong*13)(*d.stride(),*raw.stride(),*fc.stride())
        rc=self.lib.scf_geometry(d.data_ptr(),ip.data_ptr(),iv.data_ptr(),cp.data_ptr(),cv.data_ptr(),raw.data_ptr(),fc.data_ptr(),g.data_ptr(),v.data_ptr(),z.data_ptr(),h,w,st,torch.cuda.current_stream().cuda_stream)
        if rc:raise RuntimeError(rc)
        return g,v,z
