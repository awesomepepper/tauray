"""Opt-in same-stream inference scheduling. Never cache scene-dependent maps.

CameraUpdater preserves GPU SVD/determinant/inverse arithmetic. inv_ex avoids
an immediate host readback; callers MUST check the returned status after their
normal frame-completion synchronization. Pinned upload reuse is event-guarded.
"""
import torch
import numpy as np
import ctypes as C
from pathlib import Path
from .inference_geometry import _camera_values

def camera_values_for_gpu(p,cameras):
    """Same checks/FP32 projection, without unused CPU midpoint pose/inverse."""
    if p.h<=0 or p.w<=0 or p.padding<0:raise ValueError('invalid image/canvas dimensions')
    raw=np.asarray([[cameras[e][k] for k in ('inverse_projection','inverse_view','projection','view')] for e in ('left','right')],dtype=np.float64).reshape(2,4,4,4).swapaxes(-1,-2)
    if not np.isfinite(raw).all():raise ValueError('nonfinite camera')
    v=raw.astype(np.float32);ip=v[:,0];iv=v[:,1];projection=v[:,2]
    if not np.allclose(projection@ip,np.eye(4),atol=2e-4,rtol=1e-4):raise ValueError('projection inverse mismatch')
    rotations=iv[:,:3,:3]
    if not np.allclose(rotations.transpose(0,2,1)@rotations,np.eye(3),atol=1e-4,rtol=1e-5):raise ValueError('nonrigid camera')
    if not np.allclose(np.linalg.det(rotations),1,atol=1e-4,rtol=1e-5):raise ValueError('improper camera rotation')
    if np.linalg.svd(rotations.mean(0),compute_uv=False).min()<.1:raise ValueError('ambiguous midpoint rotation')
    cp=projection.mean(0);expected=np.asarray([0,0,-1,0],np.float32)
    if not np.allclose(np.linalg.inv(ip)[:,3],expected,atol=1e-5,rtol=1e-5):raise ValueError('unsupported perspective')
    if not np.allclose(cp[3],expected,atol=1e-5,rtol=1e-5):raise ValueError('unsupported center perspective')
    cp=cp.copy();cp[0]*=p.w/(p.w+2*p.padding)
    f=np.concatenate((ip.reshape(-1),iv.reshape(-1),cp.reshape(-1),np.zeros(16,np.float32)))
    d=np.concatenate((raw[:,0].reshape(-1),raw[:,1].reshape(-1),(raw[:,2]@raw[:,3]).reshape(-1)))
    return f,d

def midpoint_inverse(iv):
    u,s,vh=torch.linalg.svd(iv[...,:3,:3].float().mean(1))
    correction=torch.eye(3,device=u.device).expand(len(u),-1,-1).clone()
    correction[:,-1,-1]=torch.linalg.det(u@vh)
    pose=torch.eye(4,device=u.device).expand(len(u),-1,-1).clone()
    pose[:,:3,:3]=u@correction@vh
    pose[:,:3,3]=iv[:,:,:3,3].float().mean(1)
    return torch.linalg.inv_ex(pose,check_errors=False)

class CameraUpdater:
    def __init__(self,device,*,compiled=False,fast_pack=False):
        self.device=torch.device(device)
        self.stream=torch.cuda.current_stream(self.device)
        self.host=torch.empty(1152,dtype=torch.uint8,pin_memory=True)
        self.host_array=self.host.numpy();self.fast_pack=fast_pack
        self.packed=torch.empty(1152,dtype=torch.uint8,device=self.device)
        self.upload_done=torch.cuda.Event();self.pending=False
        self.fn=torch.compile(midpoint_inverse,fullgraph=True,options={'triton.cudagraphs':False,'max_autotune':False}) if compiled else midpoint_inverse
    def __call__(self,p,cameras):
        if torch.is_grad_enabled():raise RuntimeError('Inference only')
        if torch.cuda.current_stream(self.device)!=self.stream:raise RuntimeError('CameraUpdater is bound to one stream')
        if p.raw_xy.device!=self.device:raise ValueError('Camera device mismatch')
        f,d=(camera_values_for_gpu if self.fast_pack else _camera_values)(p,cameras)
        if self.pending and not self.upload_done.query():self.upload_done.synchronize()
        self.host_array[:384].view(np.float32)[:]=f
        self.host_array[384:].view(np.float64)[:]=d
        self.packed.copy_(self.host,non_blocking=True)
        self.upload_done.record(self.stream);self.pending=True
        f=self.packed[:384].view(torch.float32);d=self.packed[384:].view(torch.float64)
        p.ip=f[:32].view(1,2,4,4);p.iv=f[32:64].view(1,2,4,4)
        p.cp=f[64:80].view(1,4,4);p.cv=f[80:96].view(1,4,4)
        p.ip64=d[:32].view(2,4,4);p.iv64=d[32:64].view(2,4,4);p.pv64=d[64:96].view(2,4,4)
        cv,info=self.fn(p.iv);p.cv.copy_(cv);p.camera_info=info
        p.camera_updates+=1
        return info

class FrameWriteback:
    """Copy and check on GPU; check status after the existing frame fence.

Destination must NOT be consumed until finish() succeeds. On nonfinite output
it contains invalid data, but the caller must withhold renderer acknowledgement.
One outstanding frame only, on the construction stream. No precision changes.
"""
    def __init__(self,library):
        if torch.cuda.get_device_capability()!=(8,6):raise ValueError('Validated for SM86 only')
        self.device=torch.device('cuda',torch.cuda.current_device());self.stream=torch.cuda.current_stream()
        self.lib=C.CDLL(str(Path(library).resolve(strict=True)))
        self.lib.scf_writeback.argtypes=[C.c_void_p]*4+[C.c_int]*2+[C.POINTER(C.c_longlong),C.c_void_p]
        self.flag=torch.empty(1,device=self.device,dtype=torch.int32)
        self.host=torch.empty(1,dtype=torch.int32,pin_memory=True)
        self.done=torch.cuda.Event();self.pending=False
    def submit(self,src,dst,camera_info=None):
        if torch.is_grad_enabled():raise RuntimeError('Inference only')
        if self.pending:raise RuntimeError('Previous frame status not consumed')
        if torch.cuda.current_stream()!=self.stream:raise RuntimeError('Stream mismatch')
        assert src.device==dst.device==self.device and src.dtype==dst.dtype==torch.float32
        assert src.shape==dst.shape and src.shape[:2]==(2,3)
        h,w=src.shape[-2:];assert 0<6*h*w<2**31 and all(s>0 for s in (*src.stride(),*dst.stride()))
        if camera_info is not None:assert camera_info.device==self.device and camera_info.dtype==torch.int32 and camera_info.numel()==1
        st=(C.c_longlong*8)(*src.stride(),*dst.stride())
        rc=self.lib.scf_writeback(src.data_ptr(),dst.data_ptr(),self.flag.data_ptr(),camera_info.data_ptr() if camera_info is not None else None,h,w,st,self.stream.cuda_stream)
        if rc:raise RuntimeError(rc)
        self.host.copy_(self.flag,non_blocking=True);self.done.record(self.stream);self.pending=True
    def finish(self):
        if not self.pending:raise RuntimeError('No pending frame')
        if not self.done.query():raise RuntimeError('Caller must synchronize frame completion before finish')
        self.pending=False;status=int(self.host[0])
        if status:raise RuntimeError(f'Frame rejected: nonfinite output bit=1, camera inverse error bit=2; status={status}')
