"""Inference-only H4-return adapters. Never modify frozen/training implementations."""
import os,sys,json,time,hashlib
from pathlib import Path
P=Path(__file__).resolve().parent
for k,sub in (('TMPDIR','tmp'),('XDG_CACHE_HOME','cache'),('TORCHINDUCTOR_CACHE_DIR','inductor'),('TRITON_CACHE_DIR','triton')):
    (P/sub).mkdir(exist_ok=True);os.environ[k]=str(P/sub)
os.environ.setdefault('TORCHINDUCTOR_COMPILE_THREADS','1')
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE','0')
sys.path.insert(0,'/data2/syq/stereo-oidn-scf-h4-20261020/on')
import common as c
import torch,numpy as np
import torch.nn.functional as F
from stereo_oidn.scf_model import importance_splat
from stereo_oidn.scf_geometry import SCFGeometry,SCFLevel
read=c.read;write=c.write;sha=c.sha
NAMES=('encode','importance','splat','fusion','center_trunk','gather','upsample_join','decode_h2','decode_h1')
CHECKPOINT=Path('/data2/syq/stereo-oidn-scf-h4-20261020/on/results/scf-h4-on/attempts/1792503937948933671/checkpoints/epoch-2000.pth')
CHECKSUM='4795d0dc355c2f1e2d3799f82847aa009c024f576aa8232f56ab6f8eb2cc2519'
def setup():
    torch.set_num_threads(4);torch.cuda.set_device(0)
    torch.backends.cudnn.benchmark=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
def model():
    assert sha(CHECKPOINT)==CHECKSUM
    net=c.Pair();state=torch.load(CHECKPOINT,map_location='cpu',weights_only=True)
    net.load_state_dict(state['model_state'],strict=True)
    return net.network.cuda().half().eval()
def sample(scene='kitchen',pose='p00',seed=None):
    layer='kitchen' if scene=='kitchen' else 'oldnoise'
    mf,_=c.cohort(layer);samples=read(mf)['samples']
    choices=[s for s in samples if s['scene']==scene and s['pose_id']==pose]
    s=choices[0] if seed is None else next(s for s in choices if str(seed) in s['id'])
    for field in ('sample_archive','static_archive'):
        assert sha(s[field]['path'])==s[field]['sha256']
    with np.load(s['sample_archive']['path']) as z:a={k:torch.from_numpy(z[k].copy()).cuda().float() for k in ('color','albedo','normal')}
    with np.load(s['static_archive']['path']) as z:t=torch.from_numpy(z['target'].copy()).cuda().float().clamp_min(0)
    # Same official preprocessing as prior evaluation, entirely outside forward timing.
    sys.path.insert(0,'/data2/syq/stereo-oidn-rt-comparison-20261021')
    import suite_common as ref
    x,exp=ref.prepare(a)
    index=read(c.OUT/'geometry-index.json')['samples']
    g={k:v[None].cuda().float() for k,v in c.load_geometry(s,index).items()}
    geo=c.geometry_bundle(g,tuple(x.shape[-2:]))
    return x,geo,exp,t,s

class Staged:
    def __init__(self,net,packed_gather=False,batched_fusion=False,compile_parts=False,channels_last=False,fused_return=False,cache_constants=False):
        self.net=net;self.packed_gather=packed_gather;self.batched_fusion=batched_fusion;self.channels_last=channels_last
        self.fused_return=fused_return
        self.cache_constants=cache_constants;self.ratios={}
        if channels_last:net.to(memory_format=torch.channels_last)
        self.fn_encode=net._encode_front
        self.fn_importance=self.importance
        self.fn_fusion=self.fusion
        self.fn_trunk=net.mono.run_pool2_to_h4_compact
        self.fn_gather=self.gather
        self.fn_join=self.join
        self.fn_h2=self.h2
        self.fn_h1=net.mono.decode_h2_to_output_compact
        if compile_parts:
            for field in ('fn_encode','fn_importance','fn_fusion','fn_trunk','fn_gather','fn_join','fn_h2','fn_h1'):
                setattr(self,field,torch.compile(getattr(self,field),fullgraph=True,options={'triton.cudagraphs':False,'max_autotune':False}))
    def importance(self,source,features,ratio):
        inputs=torch.cat((torch.log1p(source.center_depth.clamp_min(0))/16,source.visibility,
                          (source.grid*ratio).movedim(-1,2).clamp(-1,1)),2)
        return 12*torch.tanh(self.net.source_importance(inputs.flatten(0,1).to(features.dtype)))
    def fusion(self,routed,support):
        if not self.batched_fusion:return self.net.center_fusion(routed,support)
        l,r=routed[:,0],routed[:,1];sl,sr=support[:,0],support[:,1]
        with torch.autocast('cuda',enabled=False):
            base=((l.float()*sl.float()+r.float()*sr.float())/(sl.float()+sr.float()).clamp_min(1e-8)).to(routed.dtype)
        v=torch.cat((torch.cat((l,r,sl,sr),1),torch.cat((r,l,sr,sl),1)),0)
        z=self.net.center_fusion.residual(v);left,right=z.chunk(2,0)
        residual=.5*(left+right);cov=(sl+sr).clamp(0,1)
        return (base+residual)*(cov>0),cov
    def gather(self,center,coverage,grid,valid,dtype):
        if self.fused_return:
            from fast_gather import fused_gather
            return fused_gather(center,coverage,grid,valid,dtype)
        b,_,h,w,_=grid.shape
        with torch.autocast('cuda',enabled=False):
            if self.packed_gather:
                # Pack both output-eye coordinate grids horizontally. Shared center
                # features are not replicated; feature/support channels sampled once.
                g=torch.cat((grid[:,0],grid[:,1]),2).float()
                fields=torch.cat((center.float(),coverage.float()),1)
                sampled=F.grid_sample(fields,g,align_corners=False)
                sampled=sampled.reshape(b,97,h,2,w).permute(0,3,1,2,4)
                s=sampled[:,:,-1:]*valid.float()
                r=sampled[:,:,:96]*valid.float()*(s>0)
                return r.to(dtype)
            returned=[]
            for eye in range(2):
                g=grid[:,eye].float();mask=valid[:,eye].float()
                s=F.grid_sample(coverage.float(),g,align_corners=False)*mask
                r=F.grid_sample(center.float(),g,align_corners=False)
                returned.append(r*mask*(s>0))
            return torch.stack(returned,1).to(dtype)
    def join(self,returned,local):
        b=local.shape[0]
        up=self.net.mono._upsample(returned.flatten(0,1)).reshape(b,2,96,*local.shape[-2:])
        return torch.cat((up,local),2).flatten(0,1)
    def h2(self,joined):return F.relu(self.net.mono.dec_conv2b(F.relu(self.net.mono.dec_conv2a(joined))))
    def __call__(self,x,geo,events=None):
        def mark(i):
            if events is not None:events[i].record()
        b=x.shape[0];ch,cw=geo.center_size or geo.image_size;source=geo.levels[4]
        mark(0)
        if self.channels_last:x=x.flatten(0,1).contiguous(memory_format=torch.channels_last).reshape_as(x)
        front=self.fn_encode(x);features,local=front['pool2'],front['pool1'];mark(1)
        key=(geo.image_size,ch,cw)
        if self.cache_constants:
            if key not in self.ratios:self.ratios[key]=source.grid.new_tensor((cw/geo.image_size[1],ch/geo.image_size[0]))
            ratio=self.ratios[key]
        else:ratio=source.grid.new_tensor((cw/geo.image_size[1],ch/geo.image_size[0]))
        logits=self.fn_importance(source,features,ratio);mark(2)
        routed,support=importance_splat(features.flatten(0,1),source.grid.flatten(0,1),source.valid.flatten(0,1),logits,(ch//4,cw//4))
        routed=routed.reshape(b,2,48,ch//4,cw//4).to(features.dtype)
        support=support.reshape(b,2,1,ch//4,cw//4).to(features.dtype);mark(3)
        center,coverage=self.fn_fusion(routed,support);mark(4)
        center=self.fn_trunk(center);mark(5)
        returned=self.fn_gather(center,coverage,source.grid,source.valid,local.dtype);mark(6)
        joined=self.fn_join(returned,local);mark(7)
        decoded=self.fn_h2(joined);mark(8)
        output=self.fn_h1(decoded,front['input'].flatten(0,1));mark(9)
        return output.reshape(b,2,*output.shape[1:])
