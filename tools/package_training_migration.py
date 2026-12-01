#!/usr/bin/env python3
"""Package selected models for training plus live-renderer migration.

No GPU jobs, controller execution, architecture adaptation or original-data writes.
Data/checkpoint files are content-address checked and stay outside Git.
"""
import argparse, ast, hashlib, json, os, re, shutil, subprocess, sys, tarfile, time
from pathlib import Path

REPO=Path(__file__).resolve().parents[1]
SNAP=REPO/'research/migrations/selected_training_live_20261111'
OLD=SNAP/'collection-seed'
BASE=Path('/data2/syq/stereo-oidn-official-six-20260919')
PY='/data3/syq/mono-oidn-official-20260918/env/bin/python'
SCENES={'bathroom','living-room-2','modern-hall','staircase','bathroom2','living-room','kitchen'}
ROOTS=[BASE,Path('/data2/syq/stereo-oidn-scf-h4-20261020'),
 Path('/data2/syq/stereo-oidn-scf-h4-off-20261022'),Path('/data3/syq/stereo-oidn-scf-h2-20261024'),
 Path('/data3/syq/stereo-oidn-scf-h8-20261028'),Path('/data2/syq/stereo-oidn-scf-h16-20261102'),
 Path('/data2/syq/stereo-oidn-scf-h4-localskip-20261028'),Path('/data2/syq/stereo-oidn-scf-h4-localskip-off-20261030'),
 Path('/data2/syq/stereo-oidn-scf-h8-localskip-direct-20261101'),Path('/data2/syq/stereo-oidn-scf-h16-localskip-direct-20261103'),
 Path('/data2/syq/stereo-oidn-missing-off-20261101/h8'),
 Path('/data2/syq/stereo-oidn-high-ft-20261021'),Path('/data3/syq/stereo-oidn-high-ft-off-20261022'),
 Path('/data2/syq/stereo-oidn-h16-inference-opt-20261104'),Path('/data3/syq/stereo-oidn-h2-inference-opt-20261105'),
 Path('/data2/syq/stereo-oidn-rt-comparison-20261021'),Path('/data2/syq/stereo-oidn-seven-comparison-20261022'),
 Path('/data2/syq/stereo-oidn-scf-canvas-perf-20261020'),Path('/data2/syq/stereo-oidn-native-ft-20261021')]
MODEL_NAMES={'mono-ft-on','mono-ft-off','high-ft-on','high-ft-off','scf-h2-on','scf-h2-off',
 'scf-h4-on','scf-h4-off','scf-h4-local-direct-on','scf-h4-local-direct-off',
 'scf-h4-local-residual-on','scf-h4-local-residual-off','scf-h8-on','scf-h8-off',
 'scf-h8-local-direct-on','scf-h16-on','scf-h16-local-direct-on'}
SKIP={'cache','tmp','env','.venv','.git','__pycache__','attempts','checkpoints','backup','backups',
 'superseded-queue-backup','pre-icnr-backup-VsjkmBDo','smoke','smoke-ddp','geometry','states','dataset',
 'results','results-hybrid16','results-full32','live','rejected','logs','build','build-comparison','commands'}
TEXT={'.py','.json','.md','.txt','.csv','.cu','.cc','.cpp','.h','.hpp','.hh','.toml','.sh','.cmake'}

def read(p):return json.loads(Path(p).read_text())
def write(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n');t.replace(p)
def sha(p):
 with Path(p).open('rb') as f:return digest(f)
def digest(f):
 h=hashlib.sha256()
 for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
 return h.hexdigest()
def allowed(p):return any(str(p).startswith(f'/data{i}/syq/') for i in (1,2,3))
def bad(p):
 s=str(p)
 return any(t in s for t in ('coarse_refine','coarse-refine','/stereo-oidn-guided-',
  '/stereo-oidn-h8-reconstruction-','/stereo-oidn-h8-heads-speed-',
  '/stereo-oidn-h8-gs32-','/stereo-oidn-h8-hybrid16-','/stereo-oidn-h8-full32-',
  '/stereo-oidn-h8-wide64-','/stereo-oidn-h8-deep64-','/stereo-oidn-scf-h1-',
  '/stereo-oidn-scf-2slot-','/stereo-oidn-missing-off-20261101/2slot/'))
def group(p):
 s=str(p)
 if p.suffix in ('.pth','.pt','.tza','.safetensors'):return 'weights'
 if '/scenes/' in s:return 'scenes'
 if '/geometry/' in s:return 'geometry'
 if '/states/' in s and p.suffix=='.npy':return 'training-cache'
 if p.suffix in ('.npz','.npy','.exr'):return 'dataset'
 return 'runtime-deps'

def collect():
 if (SNAP/'inventory.json').exists():raise FileExistsError('Release already collected')
 SNAP.mkdir(parents=True,exist_ok=True)
 prior=read(OLD/'inventory.json');rows={};pending=[];models=[];manifests=[];started=time.time();audit_notes=[]
 def add(path,category=None,expected=None):
  p=Path(path)
  if bad(p):raise ValueError('Excluded coarse_refine dependency: '+str(p))
  if not allowed(p):raise ValueError('Out of scope: '+str(p))
  if not p.is_file():raise FileNotFoundError(p)
  if p.is_relative_to(REPO):return
  key=str(p)
  if key in rows:
   if expected and rows[key]['sha256']!=expected:raise ValueError('Conflicting expected hash: '+key)
   return
  category=category or ('source' if p.suffix in TEXT else 'asset')
  h=sha(p)
  if expected and h!=expected:raise ValueError('Hash mismatch: '+key)
  row=dict(original=key,category=category,path=('sources/' if category=='source' else 'assets/')+key.lstrip('/'),
      sha256=h,bytes=p.stat().st_size,group=group(p) if category=='asset' else 'source')
  rows[key]=row
  if category=='source':
   dst=SNAP/row['path'];dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dst)
   assert sha(dst)==h
   if p.suffix=='.json':pending.append(p)
  if len(rows)%500==0:print('COLLECT',len(rows),'files',round(sum(r['bytes'] for r in rows.values())/2**30,2),'GiB',flush=True)
 def tree(path,category=None,source_only=False):
  for base,dirs,files in os.walk(path):
   dirs[:]=[d for d in dirs if d not in (SKIP if source_only else {'.git','__pycache__','cache','tmp'}) and 'coarse' not in d]
   for name in files:
    p=Path(base)/name
    if bad(p) or name=='.git' or name.endswith(('.pyc','.sock')):continue
    if source_only and p.parent==BASE/'config' and name.startswith(('pa-','c-')):continue
    if source_only and not (p.suffix in TEXT or name.startswith(('LICENSE','COPYING','NOTICE'))):continue
    if source_only and p.stat().st_size>16*2**20:continue
    add(p,category)
 # Retain verified benchmark source/assets but exclude legacy pause orchestration state.
 for row in prior['files']:
  p=Path(row['original'])
  if bad(p):continue
  if p.parent==BASE/'config' and p.name.startswith(('pa-','c-')):continue
  if row['category']=='asset' or any(p.is_relative_to(root) for root in ROOTS) or '/weights/' in str(p) or '/build' in str(p):
   add(p,row['category'],row['sha256'])
 for name in ('native-build-sources.json','environment-freeze.txt','host-build.json'):
  shutil.copyfile(OLD/name,SNAP/name)
 shutil.copytree(OLD/'native_sources',SNAP/'native_sources',dirs_exist_ok=True)
 for root in ROOTS:tree(root,'source',True)
 # Selected complete/current model artifacts, not the entire checkpoint history.
 status_paths=[]
 for root in ROOTS:
  for base,dirs,files in os.walk(root):
   dirs[:]=[d for d in dirs if d not in (SKIP-{'results'}) and d!='audits' and 'coarse' not in d]
   p=Path(base)
   if p.parent.name=='results' and 'status.json' in files:status_paths.append(p/'status.json')
 for p in sorted(set(status_paths)):
  s=read(p)
  if p.parent.name not in MODEL_NAMES or 'checkpoint' not in s or not Path(s['checkpoint']).is_file():continue
  # Original failed PA-on attempt has a later authenticated recovery result.
  if p.parent.name=='pa-on' and (p.parent.parent/'pa-on-recovery-20260923/status.json').exists():continue
  add(p,'source');add(s['checkpoint'],'asset',s.get('checkpoint_sha256'))
  entry=dict(status_path=str(p),name=p.parent.name,epoch=s['epoch'],stage=s.get('stage'),checkpoint=s['checkpoint'])
  full=p.parent/'latest.training.pth'
  if full.is_file():
   # torch.load and hash checks are CPU-only; retry is not used on a moving state.
   import torch
   before=sha(full);state=torch.load(full,map_location='cpu',weights_only=False);after=sha(full)
   if before!=after:raise RuntimeError('Checkpoint changed during capture: '+str(full))
   cp=state.get('checkpoint')
   if isinstance(cp,dict):add(cp['path'],'asset',cp['sha256'])
   add(full,'asset',before)
   entry['full_training_state']=dict(path=str(full),sha256=before,epoch=state.get('epoch'),
       keys=sorted(state.keys()),trusted_local_checkpoint=True)
  models.append(entry)
 # Manifest-driven exact data closure: on/off training, kitchen and three spot cohorts.
 for reuse in ('on','off'):
  candidates=[BASE/'config'/f'train-{reuse}.json',BASE/'config'/f'test-{reuse}.json',
    BASE/'evaluation-train-spot-20260923'/reuse/'manifest.json',
    BASE/'three-layer-spot-20260923/manifests'/f'newnoise-{reuse}.json',
    BASE/'three-layer-spot-20260923/manifests'/f'newpose-{reuse}.json']
  for mf in candidates:
   add(mf,'source');samples=read(mf)['samples'];assert all(s['scene'] in SCENES and s['reuse']==reuse for s in samples)
   manifests.append(dict(path=str(mf),sha256=sha(mf),samples=len(samples),ids=[s['id'] for s in samples]))
   for s in samples:
    for k in ('sample_archive','static_archive','geometry_archive'):
     r=s[k];add(r['path'],'asset',r['sha256'])
    if mf.name==f'train-{reuse}.json':
     cache=Path('/data1/syq/stereo-oidn-official-six-20260919/states')/s['capture_scene']
     # Includes official PU FP16 input/target and legacy PA geometry fields.
     tree(cache,'asset')
 # Geometry caches referenced by each archived common.py; do not guess from layer name.
 geom=[]
 for original in list(rows):
  p=Path(original)
  if p.name!='common.py':continue
  try:module=ast.parse(p.read_text())
  except SyntaxError:continue
  names={'OUT':p.parent,'ROOT':p.parent,'BASE':BASE}
  def evaluate(n):
   if isinstance(n,ast.Constant):return n.value
   if isinstance(n,ast.Name):return names[n.id]
   if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='Path':return Path(evaluate(n.args[0]))
   if isinstance(n,ast.BinOp) and isinstance(n.op,ast.Div):return evaluate(n.left)/evaluate(n.right)
   raise ValueError('Nonliteral path')
  for node in module.body:
   if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='CACHE' for t in node.targets):
    try:directory=evaluate(node.value)
    except (KeyError,ValueError,TypeError):continue
    if isinstance(directory,Path) and directory.name=='geometry' and directory.is_dir():
     tree(directory,'asset');geom.append(str(directory))
 # Authenticated frozen source dependency closure; never blindly collect raw-data paths in plans.
 done=set()
 while pending:
  p=pending.pop()
  if str(p) in done:continue
  done.add(str(p))
  try:j=read(p)
  except (ValueError,UnicodeError):continue
  files=j.get('files') if isinstance(j,dict) else None
  if isinstance(files,dict):
   for f,h in files.items():
    if isinstance(h,str) and len(h)==64 and allowed(f) and not bad(f):
     if Path(f).is_file():
      actual=sha(f)
      if actual!=h:audit_notes.append(dict(approval=str(p),file=f,expected=h,current=actual))
      # Preserve both the approval and the actual hash, never silently reapprove.
      add(f)
 # All poses used by training and tests, plus live bridge and rendering build context.
 tree('/data2/syq/stereo-oidn-quest3-d1-small-v1/config/replays','source',True)
 for f in (BASE/'train.py',BASE/'preprocess.py'):
  if f.exists():add(f,'source')
 for f in (BASE.parent/'stereo-oidn-quest3-d1-training-mask-fixed-20260916/dataset/dataset_manifest.json',
           BASE.parent/'stereo-oidn-quest3-d1-training-mask-fixed-20260916/dataset/capture_manifest.json',
           Path('/data2/syq/stereo-oidn-native-ft-20261021/export-audit.json')):add(f,'source')
 for r in read('/data2/syq/stereo-oidn-native-ft-20261021/export-audit.json')['embedded_weights'].values():
  add(r['path'],'asset',r['sha256'])
 for root in ('/data2/syq/stereo-oidn-h16-inference-opt-20261104/build',
              '/data2/syq/stereo-oidn-h16-inference-opt-20261104/build-comparison',
              '/data3/syq/stereo-oidn-h2-inference-opt-20261105/build'):tree(root)
 # Preserve command templates used by the selected-model renderer benchmark.
 for root in (Path('/data3/syq/stereo-oidn-h2-inference-opt-20261105/live'),
              Path('/data2/syq/stereo-oidn-h16-inference-opt-20261104/live')):
  for cmd in root.glob('*/command.json'):add(cmd,'source')
 write(SNAP/'historical-audit-conflicts.json',audit_notes)
 inventory=dict(version=3,scope='H2,H4,H4 LocalSkip Direct/Residual,H8,H8 LocalSkip,H16,H16 LocalSkip,Mono-FT,High-FT,official weights,native OIDN RT; training + live rendering',
  runnable_on_4090=False,files=sorted(rows.values(),key=lambda r:r['original']),models=models,manifests=manifests,
  geometry_roots=sorted(set(geom)),renderer_commands=prior['renderer_commands'],model_whitelist=sorted(MODEL_NAMES),
  historical_audit_conflicts=len(audit_notes),
  caveats=['SM89 adaptation, path migration and correctness validation remain required.',
   'No schedules are installed; archived controllers MUST NOT be launched blindly.',
   'No full historical checkpoint series or old faulty datasets included.',
   'RAW capture trees are excluded; NPZ references, inputs, cached training tensors and geometry are included.',
   'New input geometry can be rendered from bundled scenes; exact historical raw capture is not bundled.',
   'Single-4090 training must preserve global batch via accumulation; changing world size is not bitwise continuation.'],
  seconds=time.time()-started)
 write(SNAP/'inventory.json',inventory)
 write(SNAP/'collection-summary.json',dict(files=len(rows),source_files=sum(r['category']=='source' for r in rows.values()),
   asset_bytes=sum(r['bytes'] for r in rows.values() if r['category']=='asset'),models=len(models),
   manifests=[{k:v for k,v in x.items() if k!='ids'} for x in manifests],seconds=time.time()-started))
 print(json.dumps(read(SNAP/'collection-summary.json'),ensure_ascii=False),flush=True)

def plan_parts(output,limit_gib=8):
 output=Path(output);output.mkdir(parents=True,exist_ok=True)
 if (output/'resource-parts.json').exists():return read(output/'resource-parts.json')
 groups={}
 for r in read(SNAP/'inventory.json')['files']:
  if r['category']=='asset':groups.setdefault(r['group'],[]).append(r)
 parts=[]
 for g,rows in sorted(groups.items()):
  chunk=[];size=0;index=0
  for r in rows:
   if chunk and size+r['bytes']>limit_gib*2**30:
    index+=1;parts.append(dict(name=f'{g}-{index:03d}.tar.zst',bytes=size,files=chunk));chunk=[];size=0
   chunk.append(r);size+=r['bytes']
  if chunk:parts.append(dict(name=f'{g}-{index+1:03d}.tar.zst',bytes=size,files=chunk))
 result=dict(inventory_sha256=sha(SNAP/'inventory.json'),parts=parts)
 write(output/'resource-parts.json',result);return result

def pack(output):
 output=Path(output);plan=plan_parts(output)
 assert plan['inventory_sha256']==sha(SNAP/'inventory.json')
 receipts=[]
 for i,part in enumerate(plan['parts']):
  archive=output/part['name'];receipt=archive.with_suffix(archive.suffix+'.json')
  if archive.exists():
   r=read(receipt);assert sha(archive)==r['sha256'];receipts.append(r);continue
  write(output/'status.json',dict(stage='packing',completed=i,total=len(plan['parts']),current=part['name']))
  temp=archive.with_suffix(archive.suffix+'.partial')
  if temp.exists():raise FileExistsError(temp)
  print('PACK',i+1,len(plan['parts']),part['name'],round(part['bytes']/2**30,2),'GiB',flush=True)
  with temp.open('xb') as dst:
   proc=subprocess.Popen(['zstd','-T2','-3','-c'],stdin=subprocess.PIPE,stdout=dst)
   try:
    with tarfile.open(fileobj=proc.stdin,mode='w|',dereference=True) as tar:
     for row in part['files']:
      if sha(row['original'])!=row['sha256']:raise ValueError('Source changed: '+row['original'])
      tar.add(row['original'],arcname=row['path'],recursive=False)
    proc.stdin.close();assert proc.wait()==0
   except BaseException:
    proc.stdin.close();proc.wait();raise
  temp.rename(archive)
  r=dict(name=archive.name,sha256=sha(archive),bytes=archive.stat().st_size,files=len(part['files']))
  write(receipt,r);receipts.append(r)
 write(output/'archives.json',receipts)
 write(output/'status.json',dict(stage='packed',parts=len(receipts),compressed_bytes=sum(r['bytes'] for r in receipts)))

def verify(root,stream_archives=False,follow=False):
 rows=read(SNAP/'inventory.json')['files'];root=Path(root);expected={r['path']:r for r in rows if r['category']=='asset'}
 for r in rows:
  if r['category']=='source':
   if sha(SNAP/r['path'])!=r['sha256']:raise ValueError('Source snapshot changed: '+r['path'])
 for r in read(SNAP/'native-build-sources.json'):
  if sha(SNAP/r['snapshot'])!=r['sha256']:raise ValueError('Native source snapshot changed')
 if stream_archives:
  seen=set()
  parts=read(root/'resource-parts.json')['parts'] if follow else read(root/'archives.json')
  deadline=time.monotonic()+6*3600
  for part in parts:
   if follow:
    receipt=root/(part['name']+'.json')
    while not receipt.is_file():
     if time.monotonic()>deadline:raise TimeoutError(receipt)
     time.sleep(5)
    part=read(receipt)
   file=root/part['name'];assert sha(file)==part['sha256']
   p=subprocess.Popen(['zstd','-dc',str(file)],stdout=subprocess.PIPE)
   with tarfile.open(fileobj=p.stdout,mode='r|') as tar:
    for item in tar:
     if not item.isfile() or item.name not in expected or item.name in seen:raise ValueError('Unexpected archive member: '+item.name)
     with tar.extractfile(item) as f:h=digest(f)
     if h!=expected[item.name]['sha256']:raise ValueError('Archive content mismatch: '+item.name)
     seen.add(item.name)
   p.stdout.close();assert p.wait()==0
   print('VERIFIED',part['name'],flush=True)
  assert seen==set(expected)
 else:
  for name,r in expected.items():
   p=root/name
   if not p.resolve().is_relative_to(root.resolve()) or not p.is_file() or sha(p)!=r['sha256']:
    raise ValueError('Missing/changed asset: '+name)
 write(root/'verification.json',dict(verified=True,files=len(rows),sm89_validated=False,inventory_sha256=sha(SNAP/'inventory.json')))
 print('VERIFIED',len(rows),'files; SM89 remains unvalidated')

def export_sources(root,destination,python):
 """Export editable deployment files, without executing historical controllers."""
 root=Path(root).resolve();destination=Path(destination).resolve()
 if destination.exists():raise FileExistsError(destination)
 if not destination.is_relative_to(REPO/'research/deployments'):
  raise ValueError('Destination must be below repo/research/deployments')
 if not Path(python).is_absolute():raise ValueError('--python must be absolute')
 verify(root)
 rows=read(SNAP/'inventory.json')['files']
 mapping={'/data2/syq/code/tauray-stereo-oidn-rig-replay-data':str(REPO),PY:python,
          **{f'/data{i}/syq':str(destination/f'data{i}/syq') for i in (1,2,3)}}
 pattern=re.compile('|'.join(re.escape(s) for s in sorted(mapping,key=len,reverse=True)))
 destination.mkdir(parents=True);ignored=[];changed=[]
 for row in rows:
  rel=row['original'].lstrip('/');dst=destination/rel;dst.parent.mkdir(parents=True,exist_ok=True)
  if row['category']=='asset':
   dst.symlink_to(root/row['path']);ignored.append('/'+rel);continue
  text=(SNAP/row['path']).read_text();result=pattern.sub(lambda m:mapping[m.group()],text)
  dst.write_text(result)
  if text!=result:changed.append(rel)
 (destination/'.gitignore').write_text('\n'.join(ignored)+'\n**/__pycache__/\n**/cache/\n**/tmp/\n**/*.pth\n**/*.so\n')
 write(destination/'relocation-report.json',dict(runnable=False,mappings=mapping,changed_files=changed,
  blockers=['SM89 not adapted or validated','Old GPU UUIDs must be configured',
   'Historical controllers signal training: replace with target-machine-only launchers',
   'Historical source approvals must not be disabled or silently re-signed',
   'Build native libraries on target and update explicit paths'],
  source_snapshot=str(SNAP.relative_to(REPO)),asset_root=str(root)))
 print(json.dumps(dict(exported_to=str(destination),runnable=False)))

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='action',required=True)
 sub.add_parser('collect');a=sub.add_parser('pack');a.add_argument('output')
 a=sub.add_parser('verify');a.add_argument('root');a.add_argument('--archives',action='store_true');a.add_argument('--follow',action='store_true')
 a=sub.add_parser('export');a.add_argument('root');a.add_argument('destination');a.add_argument('--python',required=True)
 args=p.parse_args()
 if args.action=='collect':collect()
 elif args.action=='pack':pack(args.output)
 elif args.action=='export':export_sources(args.root,args.destination,args.python)
 else:
  if args.follow and not args.archives:p.error('--follow requires --archives')
  verify(args.root,args.archives,args.follow)
