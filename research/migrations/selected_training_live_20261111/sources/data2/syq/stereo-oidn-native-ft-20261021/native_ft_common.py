import os,sys,ctypes as C
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE','0')
from pathlib import Path
ROOT=Path(__file__).resolve().parent
PRIOR=Path('/data2/syq/stereo-oidn-rt-comparison-20261021')
sys.path.insert(0,str(PRIOR))
import suite_common as old
from suite_common import torch,np,read,write,sha,setup,c,bridge,clean

def assert_paused():
    states=read(ROOT/'paused.json');assert len(states)==2
    for s in states.values():
        pid=s['status']['pid']
        assert Path(f'/proc/{pid}/stat').read_text().split()[2]=='T',pid

class NativeFT(old.Native):
    def __init__(self,h,w,weights=None,quality='rt-balanced'):
        super().__init__(quality,h,w)
        audit=read(ROOT/'export-audit.json')
        weights=Path(weights or audit['export'])
        if str(weights)==audit['export']:assert sha(weights)==audit['export_sha256']
        self.blob=C.create_string_buffer(weights.read_bytes())
        L=self.lib
        L.oidnSetSharedFilterData.restype=None
        L.oidnSetSharedFilterData.argtypes=[C.c_void_p,C.c_char_p,C.c_void_p,C.c_size_t]
        L.oidnSetFilterFloat.restype=None
        L.oidnSetFilterFloat.argtypes=[C.c_void_p,C.c_char_p,C.c_float]
        for f in self.filters:
            L.oidnSetSharedFilterData(f,b'weights',self.blob,len(self.blob)-1)
            L.oidnSetFilterFloat(f,b'inputScale',1.)
            L.oidnCommitFilter(f);self.check()
        self.metadata.update(weights=dict(path=str(weights),sha256=sha(weights)),
            inputScale='same official noisy-only per-eye estimator, geometric-mean pair exposure; oidnSetFilterFloat for both eyes each frame',
            source_checkpoint=audit['source_checkpoint'],source_checkpoint_sha256=audit['checkpoint_sha256'],
            quality=quality,quality_note='custom archive determines architecture; quality also controls native fastMath',source=sha(__file__))
        if str(weights)!=audit['export']:
            self.metadata.pop('source_checkpoint');self.metadata.pop('source_checkpoint_sha256')
    def prepare(self,a):
        a=clean(a);self.exposure=bridge.exposure(a['color'])
        scale=float(self.exposure)
        assert np.isfinite(scale) and scale>0
        for k in ('color','albedo','normal'):self.storage[k].copy_(a[k].permute(0,2,3,1))
        for f in self.filters:
            self.lib.oidnSetFilterFloat(f,b'inputScale',scale)
            self.lib.oidnCommitFilter(f)
        self.check()

class Denoiser:
    def __init__(self,method,h,w):
        assert method=='mono-ft'
        self.native=NativeFT(h,w);self.metadata=self.native.metadata
    def prepare(self,a,cameras=None,geometry=None):self.native.prepare(a)
    def forward(self,prepared):return self.native.forward()
    def finish(self,y,prepared):return y
