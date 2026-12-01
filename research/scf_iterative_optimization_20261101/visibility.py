import ctypes as C
from pathlib import Path
import torch
class Visibility:
    def __init__(self,library):
        self.lib=C.CDLL(str(Path(library).resolve(strict=True)))
        self.lib.scf_confidence.argtypes=[C.c_void_p]*8+[C.c_int]*2+[C.POINTER(C.c_longlong),C.c_void_p]
    def __call__(self,depth,normal,material,key,ip,iv,pv,xx=None,yy=None):
        assert not torch.is_grad_enabled()
        assert all(v.device==depth.device and v.is_cuda for v in (depth,normal,material,key,ip,iv,pv))
        assert depth.device==torch.device('cuda',torch.cuda.current_device())
        assert depth.dtype==normal.dtype==material.dtype==torch.float32 and key.dtype==torch.int32
        assert ip.dtype==iv.dtype==pv.dtype==torch.float64
        assert depth.shape[:2]==(2,1)
        h,w=depth.shape[-2:];assert h%4==w%4==0 and min(h,w)>0
        assert normal.shape==(2,3,h,w) and material.shape==(2,4,h,w) and key.shape==(2,2,h,w)
        assert ip.shape==iv.shape==pv.shape==(2,4,4)
        ip,iv,pv=[a.contiguous() for a in (ip,iv,pv)]
        out=torch.empty((1,2,1,h//4,w//4),device=depth.device,dtype=torch.float32)
        st=(C.c_longlong*16)(*depth.stride(),*normal.stride(),*material.stride(),*key.stride())
        rc=self.lib.scf_confidence(depth.data_ptr(),normal.data_ptr(),material.data_ptr(),key.data_ptr(),ip.data_ptr(),iv.data_ptr(),pv.data_ptr(),out.data_ptr(),h,w,st,torch.cuda.current_stream().cuda_stream)
        if rc:raise RuntimeError(rc)
        return out
