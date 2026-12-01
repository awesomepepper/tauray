"""Four deployed denoisers, identical raw RGB/albedo/normal inputs."""
import ctypes as C
import hashlib,json,os,sys,time
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parent
OLD=Path('/data2/syq/stereo-oidn-scf-canvas-perf-20261020')
sys.path.insert(0,str(OLD))
import live_worker as bridge
c=bridge.c
PY='/data3/syq/mono-oidn-official-20260918/env/bin/python'
LIB=Path('/data2/syq/residual-experts-oidn-test-20260915-jh0kuvyb/deps/oidn-2.5.1.x86_64.linux/lib/libOpenImageDenoise.so.2.5.1')
METHODS=('rt-balanced','rt-high','mono-ft','scf-h4-wide')
SCENES=('bathroom','living-room-2','modern-hall','staircase','bathroom2','living-room','kitchen')
UUID='GPU-9b007ef7-fb93-d395-3913-b87617b626b3'
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_name(p.name+'.tmp');t.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n');t.replace(p)
def setup():
    torch.set_num_threads(4);torch.cuda.set_device(0)
    torch.backends.cudnn.benchmark=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
def checkpoint(method):
    f=(c.OUT/'results/scf-h4-on/status.json' if method=='scf-h4-wide' else c.BASE/'results/mono-ft-on/status.json')
    s=read(f);assert s['stage']=='complete' and s['epoch']==2000
    if 'checkpoint_sha256' not in s:
        prior=read(c.BASE/'evaluation-hdr-20260923/on/protocol.json')['sources']['mono-ft-on']
        assert prior['path']==s['checkpoint'];s['checkpoint_sha256']=prior['sha256']
    assert sha(s['checkpoint'])==s['checkpoint_sha256']
    return s
def clean(a):
    return dict(color=torch.nan_to_num(a['color'],nan=0.,posinf=0.,neginf=0.).clamp_min(0),
                albedo=torch.nan_to_num(a['albedo'],nan=0.,posinf=0.,neginf=0.).clamp(0,1),
                normal=torch.nan_to_num(a['normal'],nan=0.,posinf=0.,neginf=0.).clamp(-1,1))
def prepare(a):
    a=clean(a);exp=bridge.exposure(a['color'])
    x=torch.cat((c.base.PUTransferFunction().forward(a['color']*exp),a['albedo'],a['normal']*.5+.5),1).contiguous()[None].half()
    return x,exp
class Native:
    """OIDN CUDA RT, internal official weights; two independent eye filters."""
    def __init__(self,quality,h,w):
        self.lib=C.CDLL(str(LIB));L=self.lib
        sig={
            'oidnNewCUDADevice':(C.c_void_p,[C.POINTER(C.c_int),C.POINTER(C.c_void_p),C.c_int]),
            'oidnCommitDevice':(None,[C.c_void_p]),
            'oidnGetDeviceError':(C.c_int,[C.c_void_p,C.POINTER(C.c_char_p)]),
            'oidnGetDeviceInt':(C.c_int,[C.c_void_p,C.c_char_p]),
            'oidnNewFilter':(C.c_void_p,[C.c_void_p,C.c_char_p]),
            'oidnSetSharedFilterImage':(None,[C.c_void_p,C.c_char_p,C.c_void_p,C.c_int]+[C.c_size_t]*5),
            'oidnSetFilterBool':(None,[C.c_void_p,C.c_char_p,C.c_bool]),
            'oidnSetFilterInt':(None,[C.c_void_p,C.c_char_p,C.c_int]),
            'oidnCommitFilter':(None,[C.c_void_p]),
            'oidnExecuteFilterAsync':(None,[C.c_void_p]),
            'oidnReleaseFilter':(None,[C.c_void_p]),'oidnReleaseDevice':(None,[C.c_void_p])}
        for name,(result,args) in sig.items():
            f=getattr(L,name);f.restype=result;f.argtypes=args
        dev=C.c_int(0);stream=C.c_void_p(torch.cuda.current_stream().cuda_stream)
        self.device=L.oidnNewCUDADevice(C.byref(dev),C.byref(stream),1)
        self.check();assert self.device
        L.oidnCommitDevice(self.device);self.check()
        self.version=L.oidnGetDeviceInt(self.device,b'version');self.check()
        self.storage={k:torch.empty((2,h,w,3),device='cuda',dtype=torch.float32) for k in ('color','albedo','normal','output')}
        self.filters=[]
        for eye in range(2):
            f=L.oidnNewFilter(self.device,b'RT');assert f
            for k,v in self.storage.items():
                L.oidnSetSharedFilterImage(f,k.encode(),v[eye].data_ptr(),3,w,h,0,12,w*12)
            L.oidnSetFilterBool(f,b'hdr',True);L.oidnSetFilterBool(f,b'cleanAux',True)
            L.oidnSetFilterInt(f,b'quality',5 if quality=='rt-balanced' else 6)
            # Native per-eye automatic exposure; do not inject training PU or custom weights.
            L.oidnCommitFilter(f);self.check();self.filters.append(f)
        self.metadata=dict(library=str(LIB),sha256=sha(LIB),version=self.version,quality=quality,
            device='CUDA 0, same PyTorch CUDA stream',hdr=True,cleanAux=True,inputScale='native default per-eye autoexposure',
            weights='embedded official RT weights, not custom TZA',eyes='two independent RT filters, sequential on one GPU')
    def check(self):
        msg=C.c_char_p();err=self.lib.oidnGetDeviceError(getattr(self,'device',None),C.byref(msg))
        if err:raise RuntimeError((err,msg.value.decode() if msg.value else ''))
    def prepare(self,a):
        a=clean(a)
        for k in ('color','albedo','normal'):self.storage[k].copy_(a[k].permute(0,2,3,1))
    def forward(self):
        for f in self.filters:self.lib.oidnExecuteFilterAsync(f)
        self.check()
        return self.storage['output'].permute(0,3,1,2)
    def close(self):
        torch.cuda.synchronize()
        for f in self.filters:self.lib.oidnReleaseFilter(f)
        self.filters=[];self.lib.oidnReleaseDevice(self.device)

class Denoiser:
    def __init__(self,method,h,w):
        self.method=method;self.native=None
        if method.startswith('rt-'):
            self.native=Native(method,h,w);self.metadata=self.native.metadata
        else:
            s=checkpoint(method);saved=torch.load(s['checkpoint'],map_location='cpu',weights_only=True)
            net=c.Pair() if method=='scf-h4-wide' else c.base.PairNetwork('mono-ft')
            net.load_state_dict(saved['model_state'],strict=True)
            assert c.state_hash(net)==s['model_sha256']
            self.net=net.network.cuda().half().eval()
            self.metadata=dict(checkpoint=s['checkpoint'],sha256=s['checkpoint_sha256'],epoch=2000,
                inputScale='official per-eye estimate, geometric-mean shared pair exposure',precision='FP16 NCHW eager',
                canvas_padding=[0,512] if method=='scf-h4-wide' else None)
    def prepare(self,a,cameras=None,geometry=None):
        if self.native:self.native.prepare(a);return None
        geo=None
        if self.method=='scf-h4-wide':
            geo=geometry if geometry is not None else bridge.geometry_from_ndc_capture(
                a['depth'][None],cameras,visibility=bridge.confidence(a,cameras),canvas_padding=(0,512))
        x,exp=prepare(a)
        return x,exp,geo
    def forward(self,prepared):
        if self.native:return self.native.forward()
        x,exp,geo=prepared
        with torch.autocast('cuda',dtype=torch.float16):
            return self.net(x,geo)[0] if self.method=='scf-h4-wide' else self.net(x[0])
    def finish(self,y,prepared):
        return y if self.native else c.base.PUTransferFunction().inverse(y.float().clamp_min(0))/prepared[1]

def assert_paused():
    states=read(ROOT/'paused.json');assert len(states)==2
    for j in states.values():
        pid=j['status']['pid']
        assert Path(f'/proc/{pid}/stat').read_text().split()[2]=='T',('training not stopped',pid)
