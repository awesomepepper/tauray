import json,hashlib,datetime
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for x in iter(lambda:f.read(2**20),b''):h.update(x)
 return h.hexdigest()
def run():
 plan=json.loads((ROOT/'plan.json').read_text())
 data=json.loads(Path(plan['dataset']['path']).read_text())
 assert sha(plan['dataset']['path'])==plan['dataset']['sha256']
 records={}
 for sample in data['samples']:
  if sample['split']=='test':
   for k in ['static_archive','geometry_archive','sample_archive']:
    r=sample[k];records[r['path']]=r
 core=Path(plan['library']['path']).parent
 audit={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'test_unique_archives':len(records),'archives':list(records.values()),'verification':'StereoDataset verify_hashes=True for every full quality and performance sample; completed successful reads required','native_library_files':{p.name:sha(p) for p in core.glob('libOpenImageDenoise*.so.2.5.1')},'final_scripts':{p.name:sha(p) for p in ROOT.glob('*.py')},'initial_script_hash':plan['script']['sha256'],'runner_change':'After native RT finished, driver utilization remained 19% with only 1 MiB used. Idle assertion stopped queue; changed queue to await 3 stable idle polls and skip completed methods. No inference/metric/timing code changed; no completed results overwritten. Original and resumed logs retained.'}
 for p in ROOT.glob('*.py'):compile(p.read_text(),str(p),'exec')
 (ROOT/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
 print('audit archives',len(records),'script syntax OK')
if __name__=='__main__':run()
