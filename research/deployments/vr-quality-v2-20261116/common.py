import hashlib,json,os,struct,time
from pathlib import Path
import numpy as np
ROOT=Path('/ssd7/syq/stereo-oidn-migration');REPO=ROOT/'repo'
KITCHEN=Path('/ssd8/syq/vr-quality-v2-20261116')
OUT=Path(os.environ.get('VR_QUALITY_OUTPUT',KITCHEN))
SCENE=os.environ.get('VR_QUALITY_SCENE','kitchen')
FOCUS_DISTANCE=float(os.environ.get('VR_QUALITY_FOCUS','5.8'))
HERE=Path(__file__).resolve().parent
PY=str(ROOT/'environment/vr-quality/bin/python')
EYES=('left','right');H=1760;W=1680
MODELS=('h16-lsd-on','mono-ft-off');TRAJECTORIES=('static','lateral','turn_stop')
FRAMES=list(range(29,120));MEASURE=list(range(30,120))
EXPOSURE=2.3988286969253294
def read(p):return json.loads(Path(p).read_text())
def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+f'.{os.getpid()}.tmp');t.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n');t.replace(p)
def render_template():
    if SCENE=='kitchen':
        folder=ROOT/'outputs/scf-h16-nsight-20261111/final/kitchen-p00-scf-h16-on'
    else:
        folder=ROOT/'outputs/seven-scenes-rtx4090'/f'{SCENE}-p00-scf-h16-on'
    return read(folder/'command.json')['command']

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def status(phase,**kw):write(Path(os.environ.get('VR_STATUS_FILE',str(OUT/'status.json'))),dict(phase=phase,unix=time.time(),**kw))
def exr(p):
    import OpenEXR,Imath
    f=OpenEXR.InputFile(str(p));hdr=f.header();d=hdr['dataWindow'];h=d.max.y-d.min.y+1;w=d.max.x-d.min.x+1
    channels=[x for x in ('R','G','B','A','Y') if x in hdr['channels']]
    a=np.stack([np.frombuffer(f.channel(x,Imath.PixelType(Imath.PixelType.FLOAT)),np.float32).reshape(h,w) for x in channels]);f.close();return a
def inputs(folder,frame,all_aovs=True):
    mapping=dict(color='beauty',albedo='albedo',normal='shading_normal')
    if all_aovs:mapping.update(depth='depth',flat_normal='flat_normal',material='material',key='surface_key')
    result={}
    for k,v in mapping.items():
        arrays=[]
        for eye in EYES:
            p=folder/frame['files'][eye][v]
            if k=='key':
                b=p.read_bytes();magic,version,offset,w,h,channels,scalar=struct.unpack('<8s6I',b[:32])
                assert magic==b'TRSKEY1\0' and (w,h,channels,scalar)==(W,H,2,1)
                a=np.frombuffer(b,np.int32,offset=offset).reshape(h,w,2).transpose(2,0,1).copy()
            else:a=exr(p)
            arrays.append(a)
        result[k]=np.stack(arrays)
    return result
def display(x):
    import torch
    x=x.clamp_min(0)*EXPOSURE;x=x/(1+x)
    return torch.where(x<=.0031308,12.92*x,1.055*x.pow(1/2.4)-.055).clamp(0,1)
def save_array(path,a):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.with_suffix('.tmp').open('wb') as f:np.save(f,a)
    path.with_suffix('.tmp').replace(path)
