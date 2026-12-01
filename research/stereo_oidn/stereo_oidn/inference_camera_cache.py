"""Opt-in exact camera-constant reuse, never reuse scene-dependent maps.

One updater/state/stream. The caller must not mutate the owned camera tensors.
Only bit-identical current metadata and dimensions take the hit path. Changed
metadata always passes the original validation and GPU midpoint calculation.
"""
import struct
import torch
import numpy as np
from .inference_schedule import CameraUpdater
from .inference_geometry import _camera_values

def cpu_camera_values(p,cameras):
    """Single metadata parse; identical CPU reference arithmetic/checks."""
    if p.h<=0 or p.w<=0 or p.padding<0:raise ValueError('invalid image/canvas dimensions')
    raw=np.asarray([[cameras[e][k] for k in ('inverse_projection','inverse_view','projection','view')] for e in ('left','right')],dtype=np.float64).reshape(2,4,4,4).swapaxes(-1,-2)
    if not np.isfinite(raw).all():raise ValueError('nonfinite camera')
    v=raw.astype(np.float32);ip=v[:,0];iv=v[:,1];projection=v[:,2]
    if not np.allclose(projection@ip,np.eye(4),atol=2e-4,rtol=1e-4):raise ValueError('projection inverse mismatch')
    rotations=iv[:,:3,:3]
    if not np.allclose(rotations.transpose(0,2,1)@rotations,np.eye(3),atol=1e-4,rtol=1e-5):raise ValueError('nonrigid camera')
    if not np.allclose(np.linalg.det(rotations),1,atol=1e-4,rtol=1e-5):raise ValueError('improper camera rotation')
    u,s,vh=np.linalg.svd(rotations.mean(0))
    if s.min()<.1:raise ValueError('ambiguous midpoint rotation')
    correction=np.eye(3,dtype=np.float32);correction[-1,-1]=np.linalg.det(u@vh)
    pose=np.eye(4,dtype=np.float32);pose[:3,:3]=u@correction@vh;pose[:3,3]=iv[:,:3,3].mean(0)
    cp=projection.mean(0);cv=np.linalg.inv(pose);expected=np.asarray([0,0,-1,0],np.float32)
    if not np.allclose(np.linalg.inv(ip)[:,3],expected,atol=1e-5,rtol=1e-5):raise ValueError('unsupported perspective')
    if not np.allclose(cp[3],expected,atol=1e-5,rtol=1e-5):raise ValueError('unsupported center perspective')
    cp=cp.copy();cp[0]*=p.w/(p.w+2*p.padding)
    return np.concatenate((ip.reshape(-1),iv.reshape(-1),cp.reshape(-1),cv.reshape(-1))),np.concatenate((raw[:,0].reshape(-1),raw[:,1].reshape(-1),(raw[:,2]@raw[:,3]).reshape(-1)))

class CPUCameraUpdater(CameraUpdater):
    """Experimental CPU FP32 midpoint; separately numerical/quality gated.

    Same SVD-based definition and current-metadata checks, different backend
    rounding. Never describe this path as bit-identical to GPU SVD/inversion.
    """
    def __init__(self,device,*,fixed_views=False,fast_pack=False):
        super().__init__(device,compiled=False,fast_pack=False)
        self.info=torch.zeros(1,device=self.device,dtype=torch.int32)
        self.fixed_views=fixed_views;self.fast_pack=fast_pack
        if fixed_views:
            self.host32=self.host_array[:384].view(np.float32);self.host64=self.host_array[384:].view(np.float64)
            f=self.packed[:384].view(torch.float32);d=self.packed[384:].view(torch.float64)
            self.views=dict(ip=f[:32].view(1,2,4,4),iv=f[32:64].view(1,2,4,4),cp=f[64:80].view(1,4,4),cv=f[80:96].view(1,4,4),ip64=d[:32].view(2,4,4),iv64=d[32:64].view(2,4,4),pv64=d[64:96].view(2,4,4))
    def __call__(self,p,cameras):
        if torch.is_grad_enabled():raise RuntimeError('Inference only')
        if torch.cuda.current_stream(self.device)!=self.stream:raise RuntimeError('Stream mismatch')
        if p.raw_xy.device!=self.device:raise ValueError('Camera device mismatch')
        f,d=(cpu_camera_values if self.fast_pack else _camera_values)(p,cameras)
        if not np.isfinite(f).all() or not np.isfinite(d).all():raise ValueError('Nonfinite camera result')
        if self.pending and not self.upload_done.query():self.upload_done.synchronize()
        if self.fixed_views:self.host32[:]=f;self.host64[:]=d
        else:self.host_array[:384].view(np.float32)[:]=f;self.host_array[384:].view(np.float64)[:]=d
        self.packed.copy_(self.host,non_blocking=True);self.upload_done.record(self.stream);self.pending=True
        if self.fixed_views:
            for k,v in self.views.items():setattr(p,k,v)
        else:
            f=self.packed[:384].view(torch.float32);d=self.packed[384:].view(torch.float64)
            p.ip=f[:32].view(1,2,4,4);p.iv=f[32:64].view(1,2,4,4)
            p.cp=f[64:80].view(1,4,4);p.cv=f[80:96].view(1,4,4)
            p.ip64=d[:32].view(2,4,4);p.iv64=d[32:64].view(2,4,4);p.pv64=d[64:96].view(2,4,4)
        p.camera_info=self.info;p.camera_updates+=1
        return self.info

class ExactCameraCache:
    fields=('ip','iv','cp','cv','ip64','iv64','pv64','camera_info')
    def __init__(self,device,*,cpu=False,fixed_views=False,fast_pack=False):
        self.updater=CPUCameraUpdater(device,fixed_views=fixed_views,fast_pack=fast_pack) if cpu else CameraUpdater(device,compiled=True,fast_pack=True)
        self.signature=None;self.owner=None;self.values=None;self.hits=0;self.misses=0
    def __call__(self,p,cameras):
        if torch.is_grad_enabled():raise RuntimeError('Inference only')
        if torch.cuda.current_stream(self.updater.device)!=self.updater.stream:raise RuntimeError('Stream mismatch')
        if p.raw_xy.device!=self.updater.device:raise ValueError('Camera device mismatch')
        # Bytes distinguish signed zeros, and snapshot mutable JSON lists.
        arrays=[cameras[e][k] for e in ('left','right') for k in ('inverse_projection','inverse_view','projection','view')]
        if any(len(v)!=16 for v in arrays):raise ValueError('Expected 4x4 camera matrices')
        key=(p.h,p.w,p.padding,struct.pack('128d',*(v for a in arrays for v in a)))
        if self.owner is p and key==self.signature:
            for name,value in zip(self.fields,self.values):setattr(p,name,value)
            p.camera_updates+=1;self.hits+=1
            return p.camera_info
        self.signature=None
        result=self.updater(p,cameras)
        self.owner=p;self.values=tuple(getattr(p,k) for k in self.fields)
        self.signature=key;self.misses+=1
        return result
