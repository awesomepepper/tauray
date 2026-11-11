#!/usr/bin/env python3
"""Install pinned submodules from verified offline bundles into a fresh clone."""
import argparse,hashlib,json,subprocess
from pathlib import Path
REPO=Path(__file__).resolve().parents[1]
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
 return h.hexdigest()
def git(*args):return subprocess.check_output(['git','-C',str(REPO),*args],text=True).strip()
def register(row):
 # Command-line -c submodule.NAME.url=... is temporary: the checkout can exist
 # while Git still reports it as uninitialized. Register the normal upstream
 # after offline installation, preserving an existing user-configured URL.
 key=f"submodule.{row['name']}.url"
 current=subprocess.run(['git','-C',str(REPO),'config','--get',key],capture_output=True,text=True)
 if current.returncode==1:git('config',key,row['url'])
 elif current.returncode:raise RuntimeError(current.stderr)
 git('config',f"submodule.{row['name']}.active",'true')
def main():
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('release',type=Path)
 parser.add_argument('--check-only',action='store_true');a=parser.parse_args()
 root=a.release.resolve();rows=json.loads((root/'submodules/manifest.json').read_text())
 for row in rows:
  path=Path(row['path']);bundle=root/'submodules'/row['bundle']
  if path.is_absolute() or '..' in path.parts or not bundle.resolve().is_relative_to(root/'submodules'):
   raise ValueError('Unsafe submodule path')
  if sha(bundle)!=row['sha256']:raise ValueError('Bundle checksum mismatch')
  tree=git('ls-tree','HEAD','--',str(path)).split()
  if len(tree)<3 or tree[0]!='160000' or tree[2]!=row['commit']:raise ValueError('Gitlink revision mismatch')
  subprocess.run(['git','-C',str(REPO),'bundle','verify',str(bundle)],check=True)
  if a.check_only:continue
  dst=REPO/path
  if (dst/'.git').exists():
   dirty=subprocess.check_output(['git','-C',str(dst),'status','--porcelain'],text=True)
   head=subprocess.check_output(['git','-C',str(dst),'rev-parse','HEAD'],text=True).strip()
   if dirty or head!=row['commit']:raise ValueError('Refuse to overwrite existing submodule: '+str(path))
   register(row)
   continue
  if dst.exists() and any(dst.iterdir()):raise ValueError('Nonempty submodule directory: '+str(path))
  subprocess.run(['git','-C',str(REPO),'-c','protocol.file.allow=always','-c',
      f"submodule.{row['name']}.url={bundle}",'submodule','update','--init','--checkout','--',str(path)],check=True)
  subprocess.run(['git','-C',str(dst),'remote','set-url','origin',row['url']],check=True)
  register(row)
 print('Verified',len(rows),'submodules' if a.check_only else 'offline submodule checkouts')
if __name__=='__main__':main()
