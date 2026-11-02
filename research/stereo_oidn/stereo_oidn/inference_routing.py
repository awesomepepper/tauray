"""Opt-in SM86 SCF routing; no change to online geometry or learned parameters.

Gather expects finite grids, masks, center and coverage from validated SCF
geometry/model outputs. This is not a general grid_sample replacement.
"""
import ctypes as C
from pathlib import Path
import torch
P=Path(__file__).resolve().parent
class Routing:
    def __init__(self,library=None,gather_mode=1):
        if library is None:raise ValueError('Pass an explicitly built routing library')
        if gather_mode not in (0,1):raise ValueError('gather_mode must be 0 or 1')
        if torch.cuda.get_device_capability()!=(8,6):raise ValueError('Validated for SM86 only')
        self.lib=C.CDLL(str(Path(library).resolve(strict=True)));self.gather_mode=gather_mode
        self.lib.scf_splat.argtypes=[C.c_void_p]*8+[C.c_int]*6+[C.c_void_p]
        self.lib.scf_gather.argtypes=[C.c_void_p]*5+[C.c_int]*6+[C.POINTER(C.c_longlong),C.c_int,C.c_void_p]
    def splat(self,features,grid,valid,logits,output_size=None):
        if torch.is_grad_enabled():raise RuntimeError('Inference only')
        n,c,h,w=features.shape;oh,ow=output_size or (h,w)
        assert features.dtype==logits.dtype==torch.float16 and grid.dtype==valid.dtype==torch.float32
        assert grid.shape==(n,h,w,2) and valid.shape==logits.shape==(n,1,h,w)
        assert all(x.is_cuda and x.device==features.device for x in (features,grid,valid,logits))
        assert features.device==torch.device('cuda',torch.cuda.current_device())
        assert min(n,c,h,w,oh,ow)>0 and max(n*c*h*w,n*(c+2)*oh*ow)<2**31
        f,g,m,l=[x.contiguous() for x in (features,grid,valid,logits)]
        meta=torch.empty((n,h,w,48),device=f.device,dtype=torch.uint8)
        accum=torch.empty((n,c+2,oh,ow),device=f.device,dtype=torch.float32)
        out=torch.empty((n,c,oh,ow),device=f.device,dtype=f.dtype)
        cov=torch.empty((n,1,oh,ow),device=f.device,dtype=f.dtype)
        rc=self.lib.scf_splat(f.data_ptr(),g.data_ptr(),m.data_ptr(),l.data_ptr(),meta.data_ptr(),accum.data_ptr(),out.data_ptr(),cov.data_ptr(),n,c,h,w,oh,ow,torch.cuda.current_stream().cuda_stream)
        if rc:raise RuntimeError(rc)
        return out,cov
    def gather(self,center,coverage,grid,valid,dtype):
        if torch.is_grad_enabled():raise RuntimeError('Inference only')
        b,e,h,w,_=grid.shape;oh,ow=center.shape[-2:];c=center.shape[1]
        assert center.shape==(b,c,oh,ow) and grid.shape[-1]==2
        assert e==2 and center.dtype==coverage.dtype==dtype==torch.float16
        assert valid.shape==(b,2,1,h,w) and coverage.shape==(b,1,oh,ow)
        assert grid.dtype==valid.dtype==torch.float32
        assert all(x.is_cuda and x.device==center.device for x in (center,coverage,grid,valid))
        assert center.device==torch.device('cuda',torch.cuda.current_device())
        assert min(b,c,h,w,oh,ow)>0 and max(b*2*c*h*w,b*c*oh*ow)<2**31
        g=grid.contiguous();m=valid.contiguous();out=torch.empty((b,2,c,h,w),device=center.device,dtype=dtype)
        strides=(C.c_longlong*8)(*center.stride(),*coverage.stride())
        rc=self.lib.scf_gather(center.data_ptr(),coverage.data_ptr(),g.data_ptr(),m.data_ptr(),out.data_ptr(),b,c,h,w,oh,ow,strides,self.gather_mode,torch.cuda.current_stream().cuda_stream)
        if rc:raise RuntimeError(rc)
        return out

class H4RoutingForward:
    """Wrap the validated staged H4->H4 inference adapter, never the train path.

    The base provides fn_encode/importance/fusion/trunk/gather/join/h2/h1.
    This deliberately does not work with H4->H2, which returns at another level.
    """
    def __init__(self,base,routing):
        self.base=base
        self.routing=routing

    def __call__(self,x,geo,events=None):
        if torch.is_grad_enabled():raise RuntimeError('Inference only')
        a=self.base
        def mark(i):
            if events is not None:events[i].record()
        b=x.shape[0];ch,cw=geo.center_size or geo.image_size;source=geo.levels[4]
        mark(0)
        f=a.fn_encode(x);features,local=f['pool2'],f['pool1'];mark(1)
        ratio=source.grid.new_tensor((cw/geo.image_size[1],ch/geo.image_size[0]))
        logits=a.fn_importance(source,features,ratio);mark(2)
        routed,support=self.routing.splat(features.flatten(0,1),source.grid.flatten(0,1),
            source.valid.flatten(0,1),logits,(ch//4,cw//4))
        routed=routed.reshape(b,2,48,ch//4,cw//4)
        support=support.reshape(b,2,1,ch//4,cw//4);mark(3)
        center,coverage=a.fn_fusion(routed,support);mark(4)
        center=a.fn_trunk(center);mark(5)
        returned=self.routing.gather(center,coverage,source.grid,source.valid,local.dtype);mark(6)
        joined=a.fn_join(returned,local);mark(7)
        decoded=a.fn_h2(joined);mark(8)
        output=a.fn_h1(decoded,f['input'].flatten(0,1));mark(9)
        return output.reshape(b,2,*output.shape[1:])

class H8RoutingForward:
    """H8->H8 only: 64-channel pool3 splat, 112-channel gather, native H4 tail.

    Wraps the optimized H8 staged adapter, preserving its same learned modules.
    No H4-grid resize, extra local branch or checkpoint conversion is performed.
    """
    def __init__(self,base,routing):
        if getattr(base,'kind',None)!='h8':raise ValueError('Requires the H8 staged adapter')
        self.base=base;self.routing=routing
        self._ratio_key=None;self._ratio_value=None

    def canvas_ratio(self,source,image_size,center_size):
        # Immutable shape metadata only. No camera/depth/visibility is cached.
        # Avoid a blocking two-scalar H2D upload after the encoder is queued.
        key=(source.device,source.dtype,tuple(image_size),tuple(center_size))
        if key!=self._ratio_key:
            if torch.cuda.is_current_stream_capturing():raise RuntimeError('Warm up the current canvas shape before capture')
            self._ratio_value=source.new_tensor((center_size[1]/image_size[1],center_size[0]/image_size[0]))
            self._ratio_key=key
        return self._ratio_value

    def __call__(self,x,geo,events=None,*,profile=False):
        if torch.is_grad_enabled():raise RuntimeError('Inference only')
        a=self.base;b=x.shape[0];ch,cw=geo.center_size;source=geo.levels[8]
        assert source.grid.shape==(b,2,x.shape[-2]//8,x.shape[-1]//8,2)
        def mark(i):
            if events is not None:events[i].record()
        def step(name,fn,*args):
            if not profile:return fn(*args)
            with torch.profiler.record_function('h8::'+name):return fn(*args)
        mark(0);front=step('encode',a.encode,x);features=front['pool3'];mark(1)
        ratio=self.canvas_ratio(source.grid,geo.image_size,geo.center_size)
        logits=step('importance',a.importance,source,features,ratio);mark(2)
        routed,support=step('splat',self.routing.splat,features.flatten(0,1),source.grid.flatten(0,1),source.valid.flatten(0,1),logits,(ch//8,cw//8))
        routed=routed.reshape(b,2,64,ch//8,cw//8);support=support.reshape(b,2,1,ch//8,cw//8);mark(3)
        center,coverage=step('fusion',a.fusion,routed,support);mark(4)
        center=step('center_trunk',a.trunk,center);mark(5)
        returned=step('gather',self.routing.gather,center,coverage,source.grid,source.valid,features.dtype);mark(6)
        returned=step('native_h4',a.local_or_h4,returned,front);mark(7)
        joined=step('join_h2',a.h2.base.join,returned,front['pool1']);mark(8)
        decoded=step('decode_h2',a.h2,joined);mark(9)
        output=step('decode_h1',a.tail,decoded,front['input'].flatten(0,1));mark(10)
        return output.reshape(b,2,*output.shape[1:])
