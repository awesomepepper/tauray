import ctypes as C
from pathlib import Path
import torch
class Geometry:
    def __init__(self,library):
        self.lib=C.CDLL(str(Path(library).resolve(strict=True)))
        self.lib.scf_geometry.argtypes=[C.c_void_p]*10+[C.c_int]*2+[C.POINTER(C.c_longlong),C.c_void_p]
    def __call__(self,d,ip,iv,cp,cv,raw,fc):
        assert not torch.is_grad_enabled()
        assert all(a.is_cuda and a.device==d.device and a.dtype==torch.float32 for a in (d,ip,iv,cp,cv,raw,fc))
        assert d.device==torch.device('cuda',torch.cuda.current_device()) and d.shape[:3]==(1,2,1)
        h,w=d.shape[-2:];assert raw.shape==(1,2,2,h,w) and fc.shape==(4,h,w)
        assert ip.shape==iv.shape==(1,2,4,4) and cp.shape==cv.shape==(1,4,4)
        ip,iv,cp,cv=[x.contiguous() for x in (ip,iv,cp,cv)]
        g=torch.empty((1,2,h,w,2),device=d.device,dtype=d.dtype);v=torch.empty_like(d,memory_format=torch.contiguous_format);z=torch.empty_like(v)
        st=(C.c_longlong*13)(*d.stride(),*raw.stride(),*fc.stride())
        rc=self.lib.scf_geometry(d.data_ptr(),ip.data_ptr(),iv.data_ptr(),cp.data_ptr(),cv.data_ptr(),raw.data_ptr(),fc.data_ptr(),g.data_ptr(),v.data_ptr(),z.data_ptr(),h,w,st,torch.cuda.current_stream().cuda_stream)
        if rc:raise RuntimeError(rc)
        return g,v,z
