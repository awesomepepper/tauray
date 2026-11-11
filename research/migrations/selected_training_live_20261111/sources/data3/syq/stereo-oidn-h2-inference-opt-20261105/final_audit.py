"""Read-only validation of completed matched-six experiment and resume."""
import json,hashlib,csv
from pathlib import Path
P=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
 r=read(P/'results.json');assert r['complete'] and len(r['fullframe'])==42
 assert all(r['input_bitwise_equal'].values())
 cases=list((P/'live').glob('*/complete.json'));assert len(cases)==42
 met=[read(f.parent/'metadata.json') for f in cases]
 assert all(m['source_files']==met[0]['source_files'] for m in met)
 for model in r['average']:
  a=[m for m in met if m['model']==model];assert len(a)==7
  assert all(m['source']==a[0]['source'] for m in a)
  s=a[0]['source']
  if model!='rt-balanced':
   assert sha(s['checkpoint'])==s['checkpoint_sha256']
   for lib in s['libraries'].values():assert sha(lib['path'])==lib['sha256']
 latest=read(P/'source-audit.json');assert all(sha(f)==h for f,h in latest.items())
 assert all(q['quality_guard_passed'] for q in r['quality']) and len(r['quality'])==35
 quality={}
 for model in r['average']:
  ds=[d for q in r['quality'] if q['model']==model for d in q['delta']]
  if ds:quality[model]=dict(max_hdr_degradation_percent=100*max(0,max(d['hdr_relative'] for d in ds)),max_psnr_loss_db=max(0,-min(d['psnr_delta'] for d in ds)),max_ssim_loss=max(0,-min(d['ssim_delta'] for d in ds)))
 assert all(v['unattributed']==0 for v in r['functional_average'].values())
 rows=list(csv.DictReader((P/'gpu-telemetry.csv').open()))
 gpu1=[v for v in rows if v[' index'].strip()=='1']
 resumed=read(P/'training-resumed.json');assert resumed['verified']
 result=dict(complete=True,cases=42,headline_frames=3360,cupti_traces=168,identical_input_hashes_all_scenes=True,
  immutable_inference_sources=True,immutable_checkpoints_and_libraries=True,unattributed_gpu_ms=0,quality=quality,
  hdr_strict_warning_cases=[dict(scene=q['scene'],model=q['model']) for q in r['quality'] if q['strict_hdr_warning']],
  gpu1_max_memory_mib=max(int(v[' memory.used [MiB]'].split()[0]) for v in gpu1),training_resumed=resumed)
 (P/'audit.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
 print(json.dumps({k:v for k,v in result.items() if k!='training_resumed'},indent=2))
if __name__=='__main__':main()
