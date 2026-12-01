#!/usr/bin/env python3
"""CPU-only strict checkpoint/import closure check on the original server."""
import argparse, json, os, subprocess, sys
from pathlib import Path
from package_training_migration import SNAP, REPO, read, write, sha, allowed

def probe(name):
 import torch
 torch.set_num_threads(2)
 inventory=read(SNAP/'inventory.json')
 row=next(m for m in inventory['models'] if m['name']==name)
 home=Path(row['status_path']).parents[2]
 sys.path.insert(0,str(home))
 if name.startswith('mono-'):
  import core as c
  net=c.PairNetwork('mono-ft')
 elif name.startswith('high-'):
  import high_common as c
  net=c.Pair()
 else:
  import common as c
  net=c.Pair()
 status=read(row['status_path'])
 state=torch.load(row['checkpoint'],map_location='cpu',weights_only=True)
 net.load_state_dict(state['model_state'],strict=True)
 expected=status.get('model_sha256')
 actual=c.state_hash(net)
 if expected:assert actual==expected,(name,expected,actual)
 paths=sorted({str(Path(m.__file__).resolve()) for m in list(sys.modules.values())
               if getattr(m,'__file__',None) and allowed(str(m.__file__))})
 listed={str(Path(r['original']).resolve()) for r in inventory['files']}
 missing=[p for p in paths if p not in listed and not Path(p).is_relative_to(REPO)
          and not Path(p).is_relative_to(Path(sys.base_prefix).resolve())
          and not Path(p).is_relative_to(Path(sys.prefix).resolve())
          and not ('/tmp/' in p and p.endswith('/_remote_module_non_scriptable.py'))
          and '/site-packages/' not in p]
 result=dict(name=name,epoch=row['epoch'],strict_load=True,state_hash=actual,
             checkpoint_sha256=sha(row['checkpoint']),imports=paths,missing=missing,
             cuda_used=False,sm89_validated=False)
 print('MIGRATION_PROBE='+json.dumps(result))

def main():
 p=argparse.ArgumentParser();p.add_argument('--model');p.add_argument('--output',type=Path)
 a=p.parse_args()
 if a.model:return probe(a.model)
 if not a.output:p.error('--output required')
 results=[]
 for m in read(SNAP/'inventory.json')['models']:
  env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
  v=subprocess.run([sys.executable,__file__,'--model',m['name']],env=env,text=True,capture_output=True)
  if v.returncode:raise RuntimeError(v.stdout+v.stderr)
  line=next(x for x in v.stdout.splitlines() if x.startswith('MIGRATION_PROBE='))
  r=json.loads(line.split('=',1)[1]);results.append(r)
  print(r['name'],'strict load OK; missing dependencies:',r['missing'],flush=True)
 write(a.output,dict(models=results,complete=all(not x['missing'] for x in results),cuda_used=False))
 if any(x['missing'] for x in results):raise RuntimeError('Missing dependencies; inspect output')

if __name__=='__main__':main()
