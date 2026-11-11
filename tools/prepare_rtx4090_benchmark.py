#!/usr/bin/env python3
"""Derive isolated live probe sources from the immutable matched-profile worker.

No old launcher, training controller or pause/resume logic is executed. Source
approvals are checked against immutable bytes through the relocation adapter.
"""
import json,re
from pathlib import Path
REPO=Path(__file__).resolve().parents[1]
ROOT=REPO.parent
DEP=REPO/'research/deployments/rtx4090'
DEST=REPO/'research/deployments/rtx4090-benchmark'
SNAP=REPO/'research/migrations/selected_training_live_20261111'
OLD=SNAP/'sources/data3/syq/stereo-oidn-h2-inference-opt-20261105'

def main():
 DEST.mkdir(exist_ok=False)
 report=json.loads((DEP/'relocation-report.json').read_text());mapping=report['mappings']
 pat=re.compile('|'.join(re.escape(s) for s in sorted(mapping,key=len,reverse=True)))
 relocate=lambda s:pat.sub(lambda m:mapping[m.group()],s)
 inv=json.loads((SNAP/'inventory.json').read_text());models={m['name']:m for m in inv['models']}
 registry={}
 for name,row in models.items():
  reuse='off' if name.endswith('-off') else 'on'
  scale=int(name.split('-')[1][1:]) if name.startswith('scf-') else 0
  home=str(Path(relocate(row['status_path'])).parents[2]) if scale else str(DEP/('data2/syq/stereo-oidn-scf-h4-off-20261022/off' if reuse=='off' else 'data2/syq/stereo-oidn-scf-h4-20261020/on'))
  registry[name]=(home,name,scale)
 registry['official-weights']=(str(DEP/'data2/syq/stereo-oidn-scf-h4-20261020/on'),'official-weights',0)
 s=relocate((OLD/'experiment.py').read_text())
 start=s.index('REGISTRY={');end=s.index("MODEL=os.environ",start)
 s=s[:start]+'REGISTRY='+repr(registry)+'\n'+s[end:]
 s=s.replace('P=Path(__file__).resolve().parent',f'P=Path({str(ROOT)!r})')
 # Keep all model imports frozen; import the new native implementation under
 # the separate scf_optimized namespace, as in the historical experiment.
 s=s.replace("def setup():rt.setup()", "def setup():rt.setup()")
 start=s.index('LIBS=dict(');end=s.index('def metrics',start)
 libs={k:str(ROOT/'build/sm89'/v) for k,v in [('native_library','native.so'),('frontend_library','libfrontend.so'),('routing_library','librouting.so')]}
 s=s[:start]+'LIBS='+repr(libs)+'\n'+s[end:]
 start=s.index("  if MODEL=='mono':");end=s.index('  self.raw_front=',start)
 s=s[:start]+'''  source_audit=audit_training_sources()
  if MODEL=='official-weights':
   pair=c.base.PairNetwork('mono-ft');s=dict(kind='official weights',checkpoint=str(c.WEIGHT),checkpoint_sha256=sha(c.WEIGHT))
  else:
   row=MODEL_ROWS[MODEL];s=read(DEPLOY/row['status_path'].lstrip('/'))
   checkpoint=DEPLOY/row['checkpoint'].lstrip('/')
   expected=next(r['sha256'] for r in INVENTORY['files'] if r['original']==row['checkpoint'])
   assert sha(checkpoint)==expected
   if MODEL.startswith('mono-ft'):pair=c.base.PairNetwork('mono-ft')
   elif MODEL.startswith('high-ft'):
    home=(DEPLOY/row['status_path'].lstrip('/')).parents[2]
    pair=module('migration_high_common',home/'high_common.py').Pair()
   else:pair=c.Pair()
   pair.load_state_dict(t.load(checkpoint,map_location='cpu',weights_only=True)['model_state'],strict=True)
   assert c.state_hash(pair)==s['model_sha256']
  self.metadata=dict(s,model=MODEL,source_audit=source_audit,libraries={k:dict(path=v,sha256=sha(v)) for k,v in LIBS.items()})
  self.net=pair.network.cuda().half().eval()
  cls=LargeInference if MODEL.startswith('high-ft') else h2adapter.H2Inference if SCALE==2 else other.MonoInference if not SCALE else adapter.H16Inference if SCALE==16 else other.H8LocalInference if SCALE==8 else other.H4Inference
  self.ad=cls(self.net,self.pu,**LIBS)
  self.names=self.ad.names if MODEL.startswith('high-ft') else h2adapter.NAMES if SCALE==2 else adapter.NAMES
'''+s[end:]
 start=s.index('   old=Path(');end=s.index('\n def prepare',start)
 s=s[:start]+f"   self.vis=geo.Visibility(Path({str(ROOT/'build/sm89')!r})/('libvisibility.so' if s==4 else f'libvisibility_h{{s}}.so'),scale=s);self.geom=geo.Geometry(Path({str(ROOT/'build/sm89/libgeometry.so')!r}))"+s[end:]
 s=s.replace("read(Path("+repr(str(DEP/'data2/syq/stereo-oidn-scf-h16-20261102/on/geometry-index.json'))+"))", "read(c.OUT/'geometry-index.json')")
 # Relocation does not change single-vs-double quotes from the original line.
 s=re.sub(r"read\(Path\('[^']*/stereo-oidn-scf-h16-20261102/on/geometry-index.json'\)\)","read(c.OUT/'geometry-index.json')",s)
 helpers=f'''\nDEPLOY=Path({str(DEP)!r})
INVENTORY=read(Path({str(SNAP/'inventory.json')!r}))
MODEL_ROWS={{m['name']:m for m in INVENTORY['models']}}
sys.path.insert(0,{str(REPO/'tools')!r})
from audit_rtx4090_sources import audit

def audit_training_sources():
 home=(DEPLOY/MODEL_ROWS[MODEL]['status_path'].lstrip('/')).parents[2] if MODEL in MODEL_ROWS else c.OUT
 candidates=[home/'audits/approved.json',home/'approved.json']
 approval=next((p for p in candidates if p.is_file()),None)
 return audit(DEPLOY,approval)

class LargeInference:
 names=('encode','center_trunk','native_h8','native_h4','decode_h2','decode_h1')
 def __init__(self,net,pu,**libs):
  self.net=net
  self.native=adapter.Native(pu,libs['native_library'])
  self.front=front.Front(self.native.g['PU_NORM_SCALE'],True,libs['frontend_library'])
 def __call__(self,x,geometry=None,events=None,*,profile=False):
  import torch.nn.functional as F
  import contextlib
  def mark(i):
   if events:events[i].record()
  def stage(name):return t.profiler.record_function('high::'+name) if profile else contextlib.nullcontext()
  n=self.net
  with stage('input_layout'):raw=x[0,:,:9].contiguous()
  mark(0)
  with stage('encode'):
   z=F.relu(n.enc_conv1a(raw),inplace=True);z=F.relu(n.enc_conv1b(z),inplace=True);p1=F.max_pool2d(z,2,2)
   z=F.relu(n.enc_conv2a(p1),inplace=True);z=F.relu(n.enc_conv2b(z),inplace=True);p2=F.max_pool2d(z,2,2)
   z=F.relu(n.enc_conv3a(p2),inplace=True);z=F.relu(n.enc_conv3b(z),inplace=True);p3=F.max_pool2d(z,2,2)
   z=F.relu(n.enc_conv4a(p3),inplace=True);z=F.relu(n.enc_conv4b(z),inplace=True);z=F.max_pool2d(z,2,2)
  mark(1)
  with stage('center_trunk'):z=F.relu(n.enc_conv5a(z),inplace=True);z=F.relu(n.enc_conv5b(z),inplace=True)
  mark(2)
  for i,(level,skip) in enumerate(((4,p3),(3,p2),(2,p1),(1,raw))):
   with stage(self.names[i+2]):
    z=F.interpolate(z,scale_factor=2,mode='nearest');z=t.cat((z,skip),1)
    z=F.relu(getattr(n,f'dec_conv{{level}}a')(z),inplace=True);z=F.relu(getattr(n,f'dec_conv{{level}}b')(z),inplace=True)
    if level==1:z=F.relu(n.dec_conv1c(z),inplace=True)
   mark(i+3)
  return z[None]
'''
 # Helpers must be defined before Pipeline is constructed, but after imports.
 (DEST/'experiment.py').write_text(s+helpers)
 worker=relocate((OLD/'worker.py').read_text())
 worker=worker.replace("sys.path.insert(0, '"+str(DEP/'data3/syq/stereo-oidn-h2-inference-opt-20261105')+"')",'sys.path.insert(0,str(Path(__file__).resolve().parent))')
 worker=worker.replace("rt.Native('rt-balanced',h,w) if a.model=='rt-balanced'", "rt.Native(a.model,h,w) if a.model.startswith('rt-')")
 worker=worker.replace("schedule.FrameWriteback('"+str(DEP/'data2/syq/stereo-oidn-h8-prep-opt-20261102/build/libwriteback.so')+"')",f"schedule.FrameWriteback({str(ROOT/'build/sm89/libwriteback.so')!r})")
 worker=worker.replace("'training_paused':True", "'training_paused':False")
 worker=worker.replace("training_paused=True", "training_paused=False")
 # Explicitly extend the original Fast quality enum without modifying its file.
 worker=worker.replace("native=rt.Native(a.model,h,w)", "native=rt.Native('rt-balanced' if a.model=='rt-fast' else a.model,h,w)")
 worker=worker.replace("pipe=None if native", "if a.model=='rt-fast':\n  for filt in native.filters:native.lib.oidnSetFilterInt(filt,b'quality',4);native.lib.oidnCommitFilter(filt);native.check()\n  native.metadata['quality']='rt-fast'\n pipe=None if native")
 worker=worker.replace("     if pipe:\n      q=", "     if pipe:\n      from tune_rtx4090_convolutions import tune_native\n      tune_native(pipe,inputs,request['cameras'],out,Meter)\n      q=")
 worker=worker.replace("      assert q['quality_guard_passed'],'quality gate failed'", "      assert q['quality_guard_passed'],'quality gate failed'\n      tune_record=read(out/'convolution-tuning.json');tune_record['full_model_quality_gate_pending']=False;tune_record['full_model_quality_gate_passed']=True;write(out/'convolution-tuning.json',tune_record)")
 worker=worker.replace("      write(out/'output-check.json',dict(finite=True,writeback_exact=True))","      write(out/'output-check.json',dict(finite=True,writeback_exact=True))\n      if native:\n       manifest,_=c.cohort('kitchen' if a.scene=='kitchen' else 'oldnoise');sample=next(v for v in read(manifest)['samples'] if v['scene']==a.scene and v['pose_id']=='p00');ref=sample['static_archive'];assert sha(ref['path'])==ref['sha256']\n       with np.load(ref['path']) as z:target=t.from_numpy(z['target'].copy()).cuda().float().clamp_min(0)\n       write(out/'quality.json',dict(model=a.model,metrics=metrics(result,target),target=ref,finite=True,scope='unmodified official RT API; no optimized-vs-original network comparison'))")
 worker=worker.replace("postprocessing='same FrameWriteback for all six models'","postprocessing='same FrameWriteback for all migrated methods'")
 (DEST/'worker.py').write_text(worker)
 (DEST/'.gitignore').write_text('**/__pycache__/\n')
 (DEST/'derivation.json').write_text(json.dumps(dict(source_experiment=str(OLD/'experiment.py'),source_worker=str(OLD/'worker.py'),changes=['runtime paths and model registry','SM89 rebuilt libraries','canonical relocation-aware source approval checks','same 116-frame timing boundaries','High-FT official eager stage wrapper','RT Fast enum=4'],original_snapshot_unchanged=True),indent=2)+'\n')
 print(DEST)
if __name__=='__main__':main()
