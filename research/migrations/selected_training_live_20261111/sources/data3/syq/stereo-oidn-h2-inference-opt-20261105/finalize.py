"""Emit the requested symmetric tables only after audit and verified resume."""
import json,time,subprocess,sys,statistics
from pathlib import Path
P=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def finish():
 subprocess.run([sys.executable,str(P/'final_audit.py')],check=True)
 r=read(P/'results.json');audit=read(P/'audit.json')
 models=['h2','h8','h8-local','h16','h16-local','rt-balanced']
 labels=['H2','H8','H8 LocalSkip-Direct','H16','H16 LocalSkip-Direct','RT Balanced']
 text=['Six-model matched benchmark: reuse-on; SCF WideCanvas.','All numbers are ms/stereo frame; GPU0 RTX A6000; both training GPUs paused.',
  'Seven scenes, p00, 1680x1760 per eye; 16 warmup,80 headline frames,16 Event frames,4 CUPTI traces per case.',
  'REAL FULL FRAME', '| Stage | '+' | '.join(labels)+' |','|---|'+'---:|'*len(models)]
 def row(name,vals):text.append('| '+name+' | '+' | '.join(vals)+' |')
 for key,label in [('render_ms','Rendering'),('prepare_ms','External online preparation'),('forward_ms','Network forward / RT execute'),('post_ms','External inverse/check/writeback'),('display_ms','Tonemap/copy'),('other_ms','Bridge/synchronization/other'),('frame_ms','Real full frame'),('p95_ms','P95 (mean of per-scene P95)')]:
  row(label,[f"{r['average'][m][key]:.2f}" for m in models])
 text+=['','INTERNAL GPU ACTIVITIES (CUPTI, not unprofiled end-to-end latency)',
  '| Stage | '+' | '.join(labels)+' |','|---|'+'---:|'*len(models)]
 stages=[('exposure','Exposure'),('input_pack','Input transform/packing'),('encode','Per-eye encoder/pooling/layout'),('importance','Importance'),('splat','Center splat'),('fusion','Center fusion'),('trunk','Center trunk / RT bottleneck'),('gather','Gather'),('local','LocalSkip fusion'),('native_h8','Native-eye H16->H8 decode'),('native_h4','Native-eye H8->H4 decode'),('h2_total','Native-eye H4->H2 decode'),('h1','Native-eye H2->H output'),('inverse','Output inverse transform')]
 for key,label in stages:
  vals=[]
  for m in models:
   v=r['functional_average'][m][key]
   if v is not None:vals.append(f'{v:.3f}')
   elif (m=='h2' and key in ('native_h8','native_h4','h2_total')) or (m in ('h8','h8-local') and key=='native_h8'):vals.append('Included in center trunk')
   else:vals.append('No such stage')
  row(label,vals)
 text+=['','H2: encoder ends at H2; center trunk includes H2->H16->H2. H8: encoder ends at H8; center trunk includes H8->H16->H8.',
  'H16 and RT: encoder ends at H16; trunk is bottleneck only. These rows have different computational scope by architecture.',
  'RT execute includes per-eye autoexposure and input/output transforms; SCF forward excludes transforms. Internal rows are separate CUPTI samples, not a decomposition that sums exactly to headline timings.',
  'H2 BEFORE/AFTER (paired forward-only CUDA Event measurements; 8 warmups and20 measured iterations per method/scene)']
 comparisons=[]
 for scene in r['protocol']['scenes']:
  q=read(P/'live'/f'{scene}-p00-h2'/'h2-forward-comparison.json')['mean_ms'];comparisons.append(q)
  text.append(scene+': '+json.dumps(q))
 before=statistics.mean(q['original'] for q in comparisons);after=statistics.mean(q['optimized'] for q in comparisons)
 text.append(f'Mean original={before:.3f}; optimized={after:.3f}; reduction={100*(1-after/before):.2f}%.')
 text+=['','H2 QUALITY GUARD',json.dumps(audit['quality']['h2']),
  'Training restored: '+json.dumps(audit['training_resumed']['status']),
  'PER-SCENE REAL FULL FRAME: see fullframe.csv; complete internal details: functional-stages.csv and gpu-busy-stages.csv.']
 (P/'TABLES.txt').write_text('\n'.join(text)+'\n')
 print('\n'.join(text),flush=True)
def main():
 deadline=time.time()+4*3600
 while time.time()<deadline:
  if (P/'training-resumed.json').exists():
   status=read(P/'status.json')
   if status.get('stage')=='testing_complete':finish();return
   raise RuntimeError('Training resumed after benchmark failure; inspect status.json')
  time.sleep(15)
 raise TimeoutError('Finalization wait exceeded4h; inspect run.log and training-resume.log')
if __name__=='__main__':main()
