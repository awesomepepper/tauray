"""Opt-in SCF inference frontend: shared exposure, NHWC packing and fused pooling.

No training/state-dict changes. Requires clean finite nonnegative color and the
validated OIDN PU constants. Rebuild and revalidate for other GPUs or models.
"""
import ctypes as C
from pathlib import Path
import torch
import torch.nn.functional as F
P=Path(__file__).resolve().parent
class Front:
    def __init__(self,scale,padded=False,library=None):
        if library is None:raise ValueError('Pass an explicitly built frontend library')
        if torch.cuda.get_device_capability()!=(8,6):raise ValueError('Validated for SM86 only')
        self.lib=C.CDLL(str(Path(library).resolve(strict=True)));self.scale=scale;self.pc=16 if padded else 9
        self.lib.exposure.argtypes=[C.c_void_p]*4+[C.c_int]*2+[C.POINTER(C.c_longlong),C.c_void_p]
        self.lib.pack.argtypes=[C.c_void_p]*5+[C.c_int]*2+[C.POINTER(C.c_longlong),C.c_float,C.c_int,C.c_void_p]
    def exposure(self,color):
        if torch.is_grad_enabled():raise RuntimeError('Inference-only; use torch.inference_mode()')
        assert color.shape[:2]==(2,3) and color.dtype==torch.float32 and color.is_cuda
        h,w=color.shape[-2:];assert h>0 and w>0 and h%16==w%16==0
        assert color.device==torch.device('cuda',torch.cuda.current_device())
        bins=torch.empty((2,h//16,w//16),device=color.device,dtype=torch.float32);eyes=torch.empty(2,device=color.device,dtype=torch.float32);out=torch.empty((),device=color.device,dtype=torch.float32)
        st=(C.c_longlong*4)(*color.stride())
        rc=self.lib.exposure(color.data_ptr(),bins.data_ptr(),eyes.data_ptr(),out.data_ptr(),h,w,st,torch.cuda.current_stream().cuda_stream)
        if rc:raise RuntimeError(rc)
        return out
    def pack(self,color,albedo,normal,exposure):
        if torch.is_grad_enabled():raise RuntimeError('Inference-only; use torch.inference_mode()')
        assert exposure.numel()==1 and color.device==albedo.device==normal.device==exposure.device
        assert color.device==torch.device('cuda',torch.cuda.current_device())
        assert color.shape==albedo.shape==normal.shape and color.shape[:2]==(2,3)
        assert all(v.is_cuda and v.dtype==torch.float32 for v in (color,albedo,normal,exposure))
        h,w=color.shape[-2:];assert h>0 and w>0
        out=torch.empty((2,self.pc,h,w),device=color.device,dtype=torch.float16,memory_format=torch.channels_last)
        st=(C.c_longlong*12)(*color.stride(),*albedo.stride(),*normal.stride())
        rc=self.lib.pack(color.data_ptr(),albedo.data_ptr(),normal.data_ptr(),exposure.data_ptr(),out.data_ptr(),h,w,st,self.scale,self.pc,torch.cuda.current_stream().cuda_stream)
        if rc:raise RuntimeError(rc)
        return out.unsqueeze(0)
class RawFront(Front):
    """Opt-in cleaning fused into exposure and pack; accepts raw HDR color."""
    def __init__(self,scale,padded=False,library=None):
        super().__init__(scale,padded,library)
        self.lib.exposure_raw.argtypes=self.lib.exposure.argtypes
        self.lib.pack_raw.argtypes=self.lib.pack.argtypes
        self.lib.exposure=self.lib.exposure_raw
        self.lib.pack=self.lib.pack_raw

class Encoder:
    def __init__(self,base,padded=False,fused_pool=True):
        self.base=base;self.fused_pool=fused_pool;self.padded=padded
        assert base.layers['enc_conv0'][0].shape[1]==9
        if padded:
            w,b,s,p,d,g=base.layers['enc_conv0'];self.first=(F.pad(w,(0,0,0,0,0,7)).contiguous(memory_format=torch.channels_last),b,s,p,d,g)
        opts={'triton.cudagraphs':False,'max_autotune':False}
        def pool1(x):
            p=F.max_pool2d(x,2,2)
            return p,p.contiguous()
        self.pool1=torch.compile(pool1,fullgraph=True,options=opts)
        self.pool2=torch.compile(lambda x:F.max_pool2d(x,2,2).contiguous(),fullgraph=True,options=opts)
    def encode(self,inputs):return self.detail(inputs,lambda n,f,*a:f(*a))
    def detail(self,inputs,run):
        if torch.is_grad_enabled():raise RuntimeError('Inference-only; use torch.inference_mode()')
        assert inputs.ndim==5 and inputs.shape[1]==2 and inputs.shape[2]==(16 if self.padded else 9)
        b=inputs.shape[0];x=inputs.flatten(0,1);e=self.base
        x=run('encoder.layout',e.layout,x)
        if self.padded:
            w,bi,s,p,d,g=self.first
            x=run('encoder.enc_conv0',torch.ops.aten.cudnn_convolution_relu.default,x,w,bi,s,p,d,g)
        else:x=run('encoder.enc_conv0',e.conv,'enc_conv0',x)
        x=run('encoder.enc_conv1',e.conv,'enc_conv1',x)
        if self.fused_pool:
            p1,local=run('encoder.pool1_layout',self.pool1,x)
            x=run('encoder.enc_conv2',e.conv,'enc_conv2',p1)
            p2=run('encoder.pool2_layout',self.pool2,x)
        else:
            p1=run('encoder.pool1',e.pool,x);x=run('encoder.enc_conv2',e.conv,'enc_conv2',p1)
            p2=run('encoder.pool2',e.pool,x)
            local,p2=run('encoder.output_layout',lambda:(e.to_nchw(p1),e.to_nchw(p2)))
        raw=inputs[:,:,:9]
        return dict(input=raw,pool1=local.reshape(b,2,*local.shape[1:]),pool2=p2.reshape(b,2,*p2.shape[1:]))
