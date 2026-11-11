"""Opt-in inference-only CUDA backend; no autograd or state-dict changes.

Build native_inference/kernels.cu with tools/build_scf_native.py, then pass the
library path explicitly. Validated on RTX A6000 / SM86, FP16 tensors with FP32
convolution accumulation. PU input color must already be finite/nonnegative.
No approximate fastMath. Keep a baseline fallback and validate each new model.
"""
import ctypes as C
from pathlib import Path
import torch
import torch.nn.functional as F
P=Path(__file__).resolve().parent
class Native:
    def __init__(self,pu,library):
        self.lib=C.CDLL(str(Path(library).resolve(strict=True)));self.g=pu.forward.__globals__
        expected={'A':1.41283765e3,'B':1.64593172,'C':.431384981,'D':-.00294139609,'E':.192653254,'F':.00626026094,'G':.998620152,'Y0':1.57945760e-6,'Y1':.0322087631,'X0':.00223151711,'X1':.370974749}
        if any(self.g.get('PU_'+k)!=v for k,v in expected.items()):
            raise ValueError('CUDA kernels require the validated OIDN PU coefficients')
        if torch.cuda.get_device_capability()!=(8,6):
            raise ValueError('This library is validated for SM86 only; rebuild and validate for another architecture')
        self.lib.scf_conv.argtypes=[C.c_void_p]*4+[C.c_int]*7+[C.c_void_p]*2;self.lib.scf_conv.restype=C.c_int
        self.lib.scf_pack.argtypes=[C.c_void_p]*5+[C.c_int]*2+[C.POINTER(C.c_longlong),C.c_float,C.c_void_p];self.lib.scf_pack.restype=C.c_int
        self.lib.scf_inverse.argtypes=[C.c_void_p]*3+[C.c_int]+[C.c_float]*5+[C.c_void_p];self.lib.scf_inverse.restype=C.c_int
        self.workspace=torch.empty(1024*1024,device='cuda',dtype=torch.uint8)
        self.constants=[float(1./torch.tensor(self.g['PU_'+k],dtype=torch.float32)) for k in ('NORM_SCALE','A','B','E')]+[1./self.g['PU_C']]
    def stream(self):return torch.cuda.current_stream().cuda_stream
    def conv(self,x,w,b,relu=True,tile=1):
        if torch.is_grad_enabled():raise RuntimeError('Native backend is inference-only; use torch.inference_mode()')
        assert tile in (0,1,2) and b.is_contiguous() and b.ndim==1
        assert x.device==w.device==b.device==self.workspace.device
        assert x.is_contiguous(memory_format=torch.channels_last) and w.is_contiguous(memory_format=torch.channels_last)
        assert x.dtype==w.dtype==b.dtype==torch.float16 and x.is_cuda
        n,ci,h,width=x.shape;co=w.shape[0];assert w.shape==(co,ci,3,3) and co%8==0 and ci%8==0
        out=torch.empty((n,co,h,width),device=x.device,dtype=x.dtype,memory_format=torch.channels_last)
        rc=self.lib.scf_conv(x.data_ptr(),w.data_ptr(),b.data_ptr(),out.data_ptr(),n,h,width,ci,co,tile,int(relu),self.workspace.data_ptr(),self.stream())
        if rc:raise RuntimeError(f'CUTLASS status {rc}')
        return out
    def pack(self,color,albedo,normal,exposure):
        if torch.is_grad_enabled():raise RuntimeError('Native backend is inference-only; use torch.inference_mode()')
        assert color.shape==albedo.shape==normal.shape and exposure.numel()==1
        assert color.device==albedo.device==normal.device==exposure.device==self.workspace.device
        assert color.shape[0:2]==(2,3) and color.dtype==albedo.dtype==normal.dtype==exposure.dtype==torch.float32
        h,w=color.shape[-2:];out=torch.empty((1,2,9,h,w),device=color.device,dtype=torch.float16)
        strides=(C.c_longlong*12)(*color.stride(),*albedo.stride(),*normal.stride())
        rc=self.lib.scf_pack(color.data_ptr(),albedo.data_ptr(),normal.data_ptr(),exposure.data_ptr(),out.data_ptr(),h,w,strides,self.g['PU_NORM_SCALE'],self.stream())
        if rc:raise RuntimeError(f'pack status {rc}')
        return out
    def inverse(self,y,exposure):
        if torch.is_grad_enabled():raise RuntimeError('Native backend is inference-only; use torch.inference_mode()')
        assert y.device==exposure.device==self.workspace.device and exposure.dtype==torch.float32 and exposure.numel()==1
        assert y.dtype==torch.float16 and y.is_contiguous()
        out=torch.empty(y.shape,device=y.device,dtype=torch.float32)
        rc=self.lib.scf_inverse(y.data_ptr(),exposure.data_ptr(),out.data_ptr(),y.numel(),*self.constants,self.stream())
        if rc:raise RuntimeError(f'inverse status {rc}')
        return out

class Tail:
    def __init__(self,baseline,native,tile=1):
        assert baseline.w1.shape==(64,80,3,3) and baseline.w2.shape==(32,64,3,3) and baseline.w0.shape==(3,32,3,3)
        self.base=baseline;self.native=native;self.tile=tile
        self.w0=F.pad(baseline.w0,(0,0,0,0,0,0,0,5)).contiguous(memory_format=torch.channels_last)
        self.b0=F.pad(baseline.b0,(0,5))
    def __call__(self,x,raw):
        b=self.base;n=self.native;t=self.tile
        x=b.prep(x,raw)
        x=n.conv(x,b.w1,b.b1,True,t)
        x=n.conv(x,b.w2,b.b2,True,0)
        return n.conv(x,self.w0,self.b0,False,0)[:,:3].contiguous()

class H2:
    def __init__(self,baseline,native,tile=2):self.base=baseline;self.native=native;self.tile=tile
    def __call__(self,x):
        b=self.base;n=self.native;t=self.tile
        return n.conv(n.conv(x,b.w1,b.b1,True,t),b.w2,b.b2,True,t)
