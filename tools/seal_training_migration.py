#!/usr/bin/env python3
"""Create offline Git bundles and seal a verified migration release."""
import argparse, shutil, subprocess
from pathlib import Path
from package_training_migration import REPO, SNAP, read, write, sha

def git(*args, cwd=REPO):
 return subprocess.check_output(['git','-C',str(cwd),*args],text=True).strip()

def submodules(root):
 folder=root/'submodules';folder.mkdir(parents=True,exist_ok=True);rows=[]
 for line in git('config','-f','.gitmodules','--get-regexp',r'submodule\..*\.path').splitlines():
  key,path=line.split(None,1);name=key[len('submodule.'):-len('.path')]
  commit=git('ls-tree','HEAD','--',path).split()[2]
  assert git('rev-parse','HEAD',cwd=REPO/path)==commit
  assert not git('status','--porcelain',cwd=REPO/path),'Dirty submodule '+path
  target=folder/(path.replace('/','_')+'.bundle')
  if not target.exists():git('bundle','create',str(target),'HEAD',cwd=REPO/path)
  git('bundle','verify',str(target),cwd=REPO/path)
  rows.append(dict(name=name,path=path,commit=commit,bundle=target.name,sha256=sha(target),
                   url=git('config','-f','.gitmodules','--get','submodule.'+name+'.url')))
  print('BUNDLE',path,flush=True)
 write(folder/'manifest.json',rows)

def seal(root):
 verified=read(root/'verification.json');assert verified['verified']
 assert verified['inventory_sha256']==sha(SNAP/'inventory.json')
 assert read(SNAP/'cpu-model-validation.json')['complete']
 branch=git('branch','--show-current');head=git('rev-parse','HEAD')
 assert not git('diff','HEAD','--','tools/package_training_migration.py','tools/install_migration_submodules.py',
                'tools/check_migration_models.py','tools/seal_training_migration.py',str(SNAP.relative_to(REPO)))
 code=root/'code.bundle'
 if code.exists():raise FileExistsError(code)
 git('bundle','create',str(code),branch);git('bundle','verify',str(code))
 shutil.copyfile(SNAP/'README.md',root/'README.md')
 inventory=read(SNAP/'inventory.json');archives=read(root/'archives.json')
 write(root/'RELEASE.json',dict(commit=head,branch=branch,scope=inventory['scope'],
  models=inventory['models'],inventory_sha256=sha(SNAP/'inventory.json'),
  asset_uncompressed_bytes=sum(r['bytes'] for r in inventory['files'] if r['category']=='asset'),
  resource_archive_bytes=sum(r['bytes'] for r in archives),
  recommended_free_space_gib=400,sm89_validated=False,ready_to_transfer=True,
  ready_to_run=False,training_jobs_changed=False,source_snapshot=str(SNAP.relative_to(REPO)),
  missing_full_training_state=[m['name'] for m in inventory['models'] if 'full_training_state' not in m],
  caveats=inventory['caveats']))
 files=sorted(p for p in root.rglob('*') if p.is_file() and p.name!='SHA256SUMS')
 assert not any(p.suffix=='.partial' for p in files)
 (root/'SHA256SUMS').write_text(''.join(sha(p)+'  '+str(p.relative_to(root))+'\n' for p in files))
 print('SEALED',head,sum(p.stat().st_size for p in files),'bytes',flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['submodules','seal']);p.add_argument('root',type=Path)
 a=p.parse_args();a.root=a.root.resolve();a.root.mkdir(parents=True,exist_ok=True)
 (submodules if a.action=='submodules' else seal)(a.root)
