import sys,os
from pathlib import Path
OUT=Path(__file__).resolve().parent
BASE=Path('/data2/syq/stereo-oidn-official-six-20260919')
os.environ.setdefault('TMPDIR',str(OUT/'tmp'));os.environ.setdefault('XDG_CACHE_HOME',str(OUT/'cache'))
os.environ.setdefault('TORCHINDUCTOR_CACHE_DIR',str(OUT/'cache/inductor'))
sys.path.insert(0,str(BASE))
from core import *
sys.path.insert(0,str(BASE))
sys.path.insert(0,str(OUT/'code'))
from pa_variants import PAAblation,soft_depth_splat
from stereo_oidn.oidn_weights import apply_official_mono_weights
from train import check_source
MODEL_REGISTRY={f'centered-trunk-h4-h2-{kind}-splat':kind for kind in ('pa-v','pa-w','pa-vw')}

class VariantPair(torch.nn.Module):
    def __init__(self,kind):
        super().__init__();assert kind in MODEL_REGISTRY.values();torch.manual_seed(20260919);self.kind=kind
        self.network=PAAblation(kind);self.initialization=apply_official_mono_weights(self.network,WEIGHT)
    def forward(self,x,g):
        bundle=materialize_geometry_pyramid(GeometryBundle(**g),scales=(1,2,4,8,16))
        return self.network(x,bundle)

def audit():
    check_source(True)
    a=read(OUT/'audits/approved.json');assert a['complete']
    for path,digest in a['files'].items():assert sha(path)==digest,path

def save_atomic(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.tmp');torch.save(value,temp);temp.replace(path)
