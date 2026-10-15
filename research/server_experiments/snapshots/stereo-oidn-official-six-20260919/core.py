"""Official OIDN numerics with explicitly paired data/model adapters.

No old stereo loss or fixed-unity exposure wrapper is imported here.
"""
import os, sys, json, hashlib, math, shutil, functools, argparse
from pathlib import Path
ROOT=Path(__file__).resolve().parent
CACHE=Path('/data1/syq/stereo-oidn-official-six-20260919')
PY='/data3/syq/mono-oidn-official-20260918/env/bin/python'
SOURCE=Path('/data2/syq/stereo-oidn-quest3-d1-training-mask-fixed-20260916/dataset/dataset_manifest.json')
WEIGHT=Path('/data2/syq/weights/oidn-2.5.1/rt_hdr_calb_cnrm.tza')
WEIGHT_SHA='d0057057bd76c64e3e67b449728ef8f4fd2f11ccfb74c1e59b9d50dafd50ee0e'
FAMILIES=['bathroom','living-room-2','modern-hall','staircase','bathroom2','living-room']
MODELS={'mono-ft':'mono','pa':'centered-trunk-h4-h2-pa-splat','c':'centered-trunk-h4-h2-compact-splat'}
GEO_FIELDS=['eye_to_center_splat','eye_to_center_splat_mask','center_to_eye_grid','center_to_eye_mask','depth','stereo_safe_mask','risk_mask']
sys.path[:0]=[str(ROOT/'upstream/training'),str(ROOT/'code')]
os.environ.setdefault('PYTHONDONTWRITEBYTECODE','1')
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE','0')
os.environ.setdefault('TMPDIR',str(ROOT/'tmp'))
os.environ.setdefault('XDG_CACHE_HOME',str(ROOT/'cache'))
os.environ.setdefault('TORCHINDUCTOR_CACHE_DIR',str(ROOT/'cache/inductor'))
import numpy as np
import torch
from color import autoexposure, PUTransferFunction
from loss import get_loss_function
from stereo_oidn.geometry import GeometryBundle, materialize_geometry_pyramid

def read(p): return json.loads(Path(p).read_text())
def write(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    q=p.with_name(p.name+f'.{os.getpid()}.tmp');q.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n');q.replace(p)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def record(p):return dict(path=str(p),sha256=sha(p),bytes=Path(p).stat().st_size)
def state_hash(model):
    h=hashlib.sha256()
    for k,v in sorted(model.state_dict().items()):
        a=v.detach().cpu().contiguous().numpy();h.update(k.encode());h.update(a.tobytes())
    return h.hexdigest()
def reserve():
    for p in [ROOT,CACHE]:assert shutil.disk_usage(p).free>45*1024**3,f'45GiB reserve reached: {p}'
def loss_config():return argparse.Namespace(features=['hdr','alb','nrm'],loss='l1_msssim',msssim_weights=[.2]*5)
def official_loss():return get_loss_function(loss_config())

def pair_exposure(target):
    """Official per-eye estimator, geometric-mean pair aggregation (declared adaptation)."""
    values=[autoexposure(np.moveaxis(np.maximum(a,0),0,-1)) for a in target]
    assert all(math.isfinite(v) and v>0 for v in values)
    return math.exp((math.log(values[0])+math.log(values[1]))/2),values

def official_color(a,exposure,device='cuda:0'):
    """Official preprocess operation order, including FP16 storage (not inference)."""
    t=torch.as_tensor(np.maximum(a,0).copy(),device=device)
    t*=exposure
    with torch.no_grad():out=PUTransferFunction().forward(t).clamp(max=1).cpu().numpy()
    assert np.isfinite(out).all()
    return np.nan_to_num(out.astype(np.float16))

def build_model(kind,seed=20260919):
    from model import UNet
    from stereo_oidn.models import PreActivationH4H2CenteredTrunkStereoOIDN,CompactH4H2CenteredTrunkStereoOIDN
    from stereo_oidn.oidn_weights import apply_official_mono_weights
    torch.manual_seed(seed)
    if kind=='mono-ft':network=UNet(9,3)
    elif kind=='pa':network=PreActivationH4H2CenteredTrunkStereoOIDN()
    elif kind=='c':network=CompactH4H2CenteredTrunkStereoOIDN()
    else:raise ValueError(kind)
    if kind=='mono-ft':
        import tza
        assert sha(WEIGHT)==WEIGHT_SHA
        archive=tza.Reader(str(WEIGHT));state=network.state_dict();assert set(archive._table)==set(state)
        loaded={}
        for k,v in state.items():
            a,layout=archive[k];assert a.shape==tuple(v.shape) and np.isfinite(a).all()
            assert layout==('oihw' if v.ndim==4 else 'x')
            loaded[k]=torch.from_numpy(a.copy()).to(v.dtype)
        network.load_state_dict(loaded,strict=True)
        assert all(torch.equal(v,loaded[k]) for k,v in network.state_dict().items())
        info=dict(source=record(WEIGHT),official_tensor_count=len(loaded),exact_load=True)
    else:info=apply_official_mono_weights(network,WEIGHT)
    assert all(p.requires_grad for p in network.parameters())
    return network,info

class PairNetwork(torch.nn.Module):
    def __init__(self,kind):
        super().__init__();self.kind=kind;self.network,self.initialization=build_model(kind)
    def forward(self,x,geometry):
        if self.kind=='mono-ft':
            y=self.network(x.flatten(0,1));return y.reshape(x.shape[0],2,*y.shape[1:])
        g=GeometryBundle(**geometry)
        g=materialize_geometry_pyramid(g,scales=(1,2,4,8,16))
        return self.network(x,g,return_debug=False)

def spatial(a,vflip,hflip,transpose,grid=False):
    ya,xa=(-3,-2) if grid else (-2,-1)
    if vflip:a=np.flip(a,ya)
    if hflip:a=np.flip(a,xa)
    if transpose:a=np.swapaxes(a,ya,xa)
    return a

def transform_geometry(arrays,box,flags,tile=256):
    """Same crop/transform for both eyes and center; normalized coordinates rebased.

    Keep interpolation taps inside the actual (unpadded) crop. No edge clamping.
    Geometric normals are intentionally not part of augmented network normals.
    """
    oy,ox,sy,sx=box;vf,hf,tr=flags
    h,w=arrays['depth'].shape[-2:]
    result={}
    gy,gx=(sx,sy) if tr else (sy,sx)
    for name in GEO_FIELDS:
        a=arrays[name]
        if name in ['eye_to_center_splat','center_to_eye_grid']:
            b=np.array(a[:,oy:oy+sy,ox:ox+sx,:],dtype=np.float32,copy=True)
            x=(b[...,0]+1)*w*.5-.5-ox;y=(b[...,1]+1)*h*.5-.5-oy
            inside=np.isfinite(x)&np.isfinite(y)&(x>=0)&(x<=sx-1)&(y>=0)&(y<=sy-1)
            if hf:x=sx-1-x
            if vf:y=sy-1-y
            if tr:x,y=y,x
            b=np.stack(((x+.5)*2/tile-1,(y+.5)*2/tile-1),axis=-1)
            b=spatial(b,vf,hf,tr,True);inside=spatial(inside[:,None],vf,hf,tr)
            out=np.full((2,tile,tile,2),2,dtype=np.float32);out[:,:gy,:gx]=b
            mask_name=name+'_mask' if name.endswith('splat') else 'center_to_eye_mask'
            mask=np.array(arrays[mask_name][:,:,oy:oy+sy,ox:ox+sx],copy=True)
            mask=spatial(mask,vf,hf,tr)*inside
            padded=np.zeros((2,1,tile,tile),np.float32);padded[:,:,:gy,:gx]=mask
            result[name]=out;result[mask_name]=padded
        elif name in ['eye_to_center_splat_mask','center_to_eye_mask']:continue
        else:
            b=np.array(a[:,:,oy:oy+sy,ox:ox+sx],copy=True)
            b=spatial(b,vf,hf,tr)
            fill=1 if name=='risk_mask' else 0
            out=np.full((2,1,tile,tile),fill,dtype=np.float32);out[:,:,:gy,:gx]=b
            result[name]=out
    return result

def full_geometry(arrays,flags):
    """Lossless full-frame spatial transforms; retain original mask entries."""
    vf,hf,tr=flags;result={}
    for name,a in arrays.items():
        grid=name in ['eye_to_center_splat','center_to_eye_grid']
        b=spatial(a,vf,hf,tr,grid).copy()
        if grid:
            if hf:b[...,0]*=-1
            if vf:b[...,1]*=-1
            if tr:b=b[...,[1,0]].copy()
        result[name]=np.ascontiguousarray(b)
    return result

class PairedDataset(torch.utils.data.Dataset):
    def __init__(self,reuse,smoke=False):
        self.samples=read(ROOT/'config'/f'train-{reuse}.json')['samples']
        if smoke:
            self.samples=self.samples[:48]
        self._epoch=torch.tensor([1],dtype=torch.int64).share_memory_();self.reuse=reuse
    @property
    def epoch(self):return int(self._epoch[0])
    @epoch.setter
    def epoch(self,value):self._epoch[0]=int(value)
    def __len__(self):return len(self.samples)
    def __getitem__(self,index):
        s=self.samples[index];d=CACHE/'states'/s['capture_scene']
        # Same per-sample augmentation in every model; full frames, no crop/pad.
        gen=torch.Generator().manual_seed(20260919+self.epoch*100000+index)
        def rand():return torch.rand((),generator=gen).item()
        def randint(n):return torch.randint(n,(),generator=gen).item()
        x=np.load(d/(s['id']+'.npy'),mmap_mode='r');y=np.load(d/'target.npy',mmap_mode='r')
        assert x.shape[-2:]==(1760,1680)
        color=torch.randperm(3,generator=gen).tolist();normal=torch.randperm(3,generator=gen).tolist()
        channels=color+[c+3 for c in color]+[c+6 for c in normal]
        x=np.array(x[:,channels],copy=True)
        y=np.array(y[:,color],copy=True)
        vf=rand()<.5;hf=rand()<.5;tr=rand()<.5
        x=spatial(x,vf,hf,tr);y=spatial(y,vf,hf,tr)
        x=np.ascontiguousarray(x);y=np.ascontiguousarray(y)
        if rand()<.01:x[:,:3]=0;y[:]=0
        geo={k:np.load(d/(k+'.npy'),mmap_mode='r') for k in GEO_FIELDS}
        geo=full_geometry(geo,(vf,hf,tr))
        return {'input':torch.from_numpy(x),'target':torch.from_numpy(y),
                'geometry':{k:torch.from_numpy(v) for k,v in geo.items()},'id':s['id']}

def to_device(batch,device):
    return batch['input'].to(device,non_blocking=True),batch['target'].to(device,non_blocking=True),{k:v.to(device,non_blocking=True).float() for k,v in batch['geometry'].items()}
