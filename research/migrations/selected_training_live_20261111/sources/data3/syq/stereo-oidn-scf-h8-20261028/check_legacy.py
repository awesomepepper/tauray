"""Direct numerical regressions against the pre-edit backup; no pytest needed."""
from pathlib import Path
import sys,importlib.util,runpy,json
P=Path(__file__).resolve().parent
R=Path('/data2/syq/code/tauray-stereo-oidn-rig-replay-data/research/stereo_oidn')
sys.path.insert(0,str(R))
import torch
from stereo_oidn import scf_geometry as newg,scf_model as newm
torch.set_num_threads(2);torch.manual_seed(11)
def load(name,path):
    spec=importlib.util.spec_from_file_location('stereo_oidn.'+name,path)
    m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m);return m
before=P/'audits/before/files/research/stereo_oidn/stereo_oidn'
oldg=load('old_geometry_check',before/'scf_geometry.py')
# scf_model was clean before this task, so recover its tracked HEAD for auditing.
import subprocess
source=subprocess.check_output(['git','-C',str(R),'show','HEAD:research/stereo_oidn/stereo_oidn/scf_model.py'],text=True)
import types
oldm=types.ModuleType('stereo_oidn.old_splat_check');oldm.__package__='stereo_oidn';exec(compile(source,'pre-edit-scf-model','exec'),oldm.__dict__)
example=runpy.run_path(str(P/'test_model.py'))['example'];x,g=example()
for shape in ((1,3,5,7),(2,4,8,12)):
    n,c,h,w=shape;f=torch.rand(shape);grid=torch.rand(n,h,w,2)*2.4-1.2;valid=(torch.rand(n,1,h,w)>.2).float();logits=torch.rand_like(valid)
    a=oldm.importance_splat(f,grid,valid,logits);b=newm.importance_splat(f,grid,valid,logits)
    assert all(torch.equal(i,j) for i,j in zip(a,b))
pro=torch.tensor([[1.,0,0,0],[0,1.,0,0],[0,0,-100/99.99,-1/99.99],[0,0,-1.,0]]).expand(1,2,4,4).clone()
pose=torch.eye(4).expand(1,2,4,4).clone();pose[0,0,0,3]=-.0315;pose[0,1,0,3]=.0315
cp,cv=newg.midpoint_camera(pro,pose);depth=torch.rand(1,2,1,64,96)*5+.2;depth[...,0,0]=float('nan')
a=oldg.build_scf_geometry(depth,torch.linalg.inv(pro),pose,cp,cv,scales=(1,2,4,8))
b=newg.build_scf_geometry(depth,torch.linalg.inv(pro),pose,cp,cv,scales=(1,2,4,8))
assert a.schema==b.schema=='scf-physical-center-v1'
for scale in a.levels:
    for field in ('grid','valid','center_depth','visibility'):assert torch.equal(getattr(a.levels[scale],field),getattr(b.levels[scale],field))
tested=['legacy_splat_bitwise_two_shapes','legacy_geometry_bitwise_four_scales']
for name,f in runpy.run_path(str(R/'tests/test_scf_h1_oidn.py')).items():
    if name.startswith('test_'):f();tested.append(name)
(P/'audits/legacy-regression.json').write_text(json.dumps(dict(complete=True,tests=tested),indent=2)+'\n')
print('PASS',tested)
