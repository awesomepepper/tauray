"""Seven-model reuse-on comparison; isolated adapters, no training code changes."""
import os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
for name in ('tmp','cache','inductor','triton'):(ROOT/name).mkdir(exist_ok=True)
os.environ['TORCHINDUCTOR_CACHE_DIR']=str(ROOT/'inductor')
os.environ['TRITON_CACHE_DIR']=str(ROOT/'triton')
sys.path.insert(0,'/data2/syq/stereo-oidn-rt-comparison-20261021')
import suite_common as old
from suite_common import torch,np,json,time,read,write,sha,bridge,c,PY,UUID,SCENES
sys.path.insert(0,str(ROOT))
from seven_prep import OptimizedPrep
from stereo_oidn.scf_model import StereoCenterFusionOIDN
from stereo_oidn.scf_h4_model import H4ReturnStereoCenterFusionOIDN
from stereo_oidn.scf_geometry import SCFGeometry,SCFLevel
from model import UNetLarge
METHODS=('rt-balanced','rt-high','mono-ft','high-ft','scf-original','scf-h2-wide','scf-h4-wide')
SOURCES={
 'scf-original':('/data2/syq/stereo-oidn-scf-20261008/results/scf-on/attempts/1791437906215170751/checkpoints/epoch-2000.pth','85aafcacc6ef3e54b5222881e73ace6fb85ed0bfeefb163a32943c68ab541005'),
 'scf-h2-wide':('/data2/syq/stereo-oidn-scf-wide-20261018/on/results/scf-wide-on/attempts/1792329943026182151/checkpoints/epoch-2000.pth','246317d434733f2a48f485fe5d5b15b216aebb3ccf72d1ceca4617afe53644c1'),
 'scf-h4-wide':('/data2/syq/stereo-oidn-scf-h4-20261020/on/results/scf-h4-on/attempts/1792503937948933671/checkpoints/epoch-2000.pth','4795d0dc355c2f1e2d3799f82847aa009c024f576aa8232f56ab6f8eb2cc2519'),
 'mono-ft':('/data2/syq/stereo-oidn-official-six-20260919/results/mono-ft-on/checkpoints/epoch-2000.pth','7e8cd58b177fbcf1b4385d41edc6e5f244287bd71fff5a7b4d367c5e332aba4b'),
 'high-ft':('/data2/syq/stereo-oidn-high-ft-20261021/results/high-ft-on/attempts/1792587279482882608/checkpoints/epoch-2000.pth','bc18a6ef38feac71862668152ecc1184191208c1a5db03fc072f73cde510a640')}
def setup():old.setup()
def assert_paused():
    states=read(ROOT/'paused.json');assert len(states)==2
    for j in states.values():
        for pid in (j['pgid'],j['status']['pid']):
            assert Path(f'/proc/{pid}/stat').read_text().split()[2]=='T',('training not stopped',pid)
class Denoiser:
    def __init__(self,method,h,w):
        self.method=method;self.native=None;self.scf=method.startswith('scf-')
        self.padding=512 if method.endswith('wide') else 0
        if method.startswith('rt-'):
            self.native=old.Native(method,h,w);self.metadata=self.native.metadata;return
        path,digest=SOURCES[method];assert sha(path)==digest,method
        saved=torch.load(path,map_location='cpu',weights_only=True)
        net=(H4ReturnStereoCenterFusionOIDN() if method=='scf-h4-wide' else StereoCenterFusionOIDN()) if self.scf else (UNetLarge(9,3) if method=='high-ft' else c.base.PairNetwork('mono-ft').network)
        holder=torch.nn.Module();holder.add_module('network',net)
        holder.load_state_dict(saved['model_state'],strict=True)
        self.net=net.cuda().half().eval()
        self.prep=OptimizedPrep(h,w,self.scf,self.padding,4 if method=='scf-h4-wide' else 2,True)
        self.metadata=dict(checkpoint=path,sha256=digest,epoch=2000,model=type(net).__name__,
            inputScale='official per-eye estimate, geometric-mean shared pair exposure',precision='FP16 NCHW eager',
            canvas_padding=[0,self.padding] if self.scf else None,
            camera_policy='force fresh camera constants each frame; pixel coordinates cached; all depth and visibility fresh')
    def prepare(self,a,cameras=None,geometry=None):
        if self.native:self.native.prepare(a);return None
        if geometry is not None or not self.scf:
            color=self.prep.clean(a['color']);exp=bridge.exposure(color)
            return self.prep.pack(color,a['albedo'],a['normal'],exp).contiguous(),exp,geometry
        return self.prep(a,cameras)
    def forward(self,p):
        if self.native:return self.native.forward()
        x,exp,g=p
        with torch.autocast('cuda',dtype=torch.float16):
            return self.net(x,g)[0] if self.scf else self.net(x[0])
    def finish(self,y,p):
        return y if self.native else c.base.PUTransferFunction().inverse(y.float().clamp_min(0))/p[1]
