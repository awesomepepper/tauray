"""Isolated mechanical reuse-off derivatives of the approved on experiments."""
import ast, hashlib, json, shutil
from pathlib import Path
P=Path(__file__).resolve().parent
SCF=Path('/data2/syq/stereo-oidn-scf-h4-off-20261022')
HIGH=Path('/data2/syq/stereo-oidn-high-ft-off-20261022')
OLD_SCF=Path('/data2/syq/stereo-oidn-scf-h4-20261020')
OLD_HIGH=Path('/data2/syq/stereo-oidn-high-ft-20261021')
BASE=Path('/data2/syq/stereo-oidn-official-six-20260919')
WIDE=Path('/data2/syq/stereo-oidn-scf-wide-20261018')
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,d):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(d,indent=2)+'\n')
def off(s):
    return s.replace('-on','-off').replace('/on/','/off/').replace("/on'","/off'").replace("'on'","'off'").replace('"on"','"off"').replace("'on/","'off/").replace('| on |','| off |').replace('stereo-oidn-scf-20261008','stereo-oidn-scf-off-20261012')
assert not SCF.exists() and not HIGH.exists(), 'Do not overwrite an existing experiment'
parents={}
for a in (OLD_SCF/'on/audits/approved.json',OLD_HIGH/'approved.json'):
    d=read(a);assert d['complete']
    for f,h in d['files'].items():assert sha(f)==h,('parent changed',f)
    parents.update(d['files'])
for rel in ('off/config','off/audits','off/cache','off/tmp','logs','audits','tests'):(SCF/rel).mkdir(parents=True,exist_ok=True)
for rel in ('config','audits','cache','tmp','logs'):(HIGH/rel).mkdir(parents=True,exist_ok=True)
shutil.copytree(OLD_SCF/'code',SCF/'code',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
shutil.copy2(OLD_SCF/'tests/check_model.py',SCF/'tests/check_model.py')
shutil.copy2(OLD_SCF/'canvas.json',SCF/'canvas.json')
shutil.copy2(WIDE/'off/geometry-index.json',SCF/'off/geometry-index.json')
for name in ('common.py','train.py','evaluate.py','check_data.py'):
    s=off((OLD_SCF/'on'/name).read_text());ast.parse(s);(SCF/'off'/name).write_text(s)
cfg=read(OLD_SCF/'on/config/scf-h4-on.json')
cfg.update(name='scf-h4-off',reuse='off',output=str(SCF/'off/results/scf-h4-off'),source=str(SCF/'code/stereo_oidn/scf_h4_model.py'))
write(SCF/'off/config/scf-h4-off.json',cfg)
for name in ('high_common.py','train.py','preflight_cpu.py'):
    s=off((OLD_HIGH/name).read_text());ast.parse(s);(HIGH/name).write_text(s)
cfg=read(OLD_HIGH/'config/high-ft-on.json')
cfg.update(name='high-ft-off',reuse='off',output=str(HIGH/'results/high-ft-off'),
    source_mono_config=dict(path=str(BASE/'config/mono-ft-off.json'),sha256=sha(BASE/'config/mono-ft-off.json'),bytes=(BASE/'config/mono-ft-off.json').stat().st_size),
    train_manifest=dict(path=str(BASE/'config/train-off.json'),sha256=sha(BASE/'config/train-off.json'),bytes=(BASE/'config/train-off.json').stat().st_size),
    test_manifest=dict(path=str(BASE/'config/test-off.json'),sha256=sha(BASE/'config/test-off.json'),bytes=(BASE/'config/test-off.json').stat().st_size))
write(HIGH/'config/high-ft-off.json',cfg)
# High-FT uses the same fixed-cohort evaluator and metric implementation, without geometry.
s=(SCF/'off/evaluate.py').read_text().replace('from common import *','from high_common import *\nOUT=ROOT\n'+
    'def cohort(layer):\n'+
    "    if layer=='kitchen':return BASE/'config/test-off.json',BASE/'evaluation-hdr-20260923/off'\n"+
    "    if layer=='oldnoise':return BASE/'evaluation-train-spot-20260923/off/manifest.json',BASE/'evaluation-train-spot-20260923/off'\n"+
    "    return BASE/'three-layer-spot-20260923/manifests'/f'{layer}-off.json',BASE/'three-layer-spot-20260923/evaluation'/layer/'off'\n"+
    '_HighPair=Pair\nclass Pair(_HighPair):\n    def forward(self,x,g=None):return super().forward(x)')
s=s.replace("status=read(OUT/('smoke' if smoke else 'results')/'scf-h4-off/milestones'/f'epoch-{epoch:04d}.json')", "status=read(OUT/('smoke' if smoke else 'results')/'high-ft-off/status.json')")
s=s.replace("saved['config']['kind']=='scf'","saved['config']['kind']=='high-ft'")
s=s.replace("index=read(OUT/'geometry-index.json')['samples'];verified={};begin=time.time()","verified={};begin=time.time()")
s=s.replace("geometry_index=record(OUT/'geometry-index.json'),", "geometry=None,")
s=s.replace("g={k:v[None].to(device).float() for k,v in load_geometry(s,index).items()}","g={}")
s=s.replace('scf-h4-off','high-ft-off').replace('SCF-H4→H4 (WideCanvas)','High-FT')
s=s.replace("if not smoke:source_audit()","if not smoke:source_audit()\n    torch.backends.cudnn.allow_tf32=True\n    torch.backends.cuda.matmul.allow_tf32=False")
ast.parse(s);(HIGH/'evaluate.py').write_text(s)
for p in (SCF,HIGH):
    assert not list(p.glob('results/*/latest.training.pth')) and not list(p.glob('off/results/*/latest.training.pth'))
write(P/'setup-audit.json',dict(complete=True,parents=parents,scf=str(SCF),high=str(HIGH),
    copied_scf_code={str(f):sha(f) for f in (SCF/'code').rglob('*.py')},
    data_reused_read_only=True,fresh_official_initialization=True,world_size=2,global_pair_batch=8,epochs=2000))
print('ISOLATED_OFF_EXPERIMENTS_READY',SCF,HIGH)
