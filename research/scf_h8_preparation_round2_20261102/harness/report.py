import json,statistics,importlib.util,csv
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('traces','/data2/syq/stereo-oidn-h8-optimized-fullframe-20261102/trace_groups.py');tr=importlib.util.module_from_spec(spec);spec.loader.exec_module(tr)
def read(p):return json.loads(p.read_text())
def rows(p):return [json.loads(x) for x in p.read_text().splitlines()]
def main():
 result=[];stages=[];busy=[]
 for d in sorted((P/'live').glob('*/*')):
  if not (d/'complete.json').exists():continue
  scene,pose,mode=d.name.rsplit('-',2);fs=rows(d/'frame-timing.jsonl');ws=rows(d/'worker.jsonl');vk=tr.old.vkframes(d/'vulkan-timing.log')
  assert len(fs)==len(ws)==120 and read(d/'parity.json')['passed']
  samples=[]
  for i in range(16,96):
   assert fs[i]['frame']==ws[i]['frame']==i
   v=vk[i];r=dict(frame_ms=fs[i]['completed_frame_ms'],render_ms=sum(v[k] for k in ('scene update','envmap','gbuffer rasterization','restir native left','restir native right','stereo restir v2.1')),prepare_ms=ws[i]['prepare_gpu_ms'],forward_ms=ws[i]['network_gpu_ms'],post_ms=ws[i]['inverse_write_gpu_ms'],display_ms=v['tonemap (2 viewports)']+v['copy gbuffer'])
   r['other_ms']=r['frame_ms']-sum(r[k] for k in ('render_ms','prepare_ms','forward_ms','post_ms','display_ms'));samples.append(r)
  result.append(dict(group=d.parent.name,scene=scene,pose=pose,mode=mode,frames=80,**{k:statistics.mean(x[k] for x in samples) for k in samples[0]},p95_ms=float(np.percentile([x['frame_ms'] for x in samples],95)),forward_p95_ms=float(np.percentile([x['forward_ms'] for x in samples],95)),gc_events=sum(len(x['gc_events']) for x in ws[16:96]),path=str(d)))
  for k in ws[96]['stages']:stages.append(dict(group=d.parent.name,scene=scene,pose=pose,mode=mode,stage=k,ms=statistics.mean(x['stages'][k] for x in ws[96:116])))
  ts=[tr.parse(d/f'trace-{i}.json') for i in range(116,120)]
  for k in sorted(set().union(*(x['groups'].keys() for x in ts))):busy.append(dict(group=d.parent.name,scene=scene,pose=pose,mode=mode,stage=k,ms=statistics.mean(x['groups'].get(k,0) for x in ts)))
 r=dict(fullframe=result,event_stages=stages,gpu_busy=busy)
 (P/'results.json').write_text(json.dumps(r,indent=2)+'\n')
 for name,data in [('fullframe.csv',result),('event-stages.csv',stages),('gpu-busy.csv',busy)]:
  if data:
   with (P/name).open('w') as f:w=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator='\n');w.writeheader();w.writerows(data)
 print(json.dumps([dict(group=x['group'],scene=x['scene'],pose=x['pose'],mode=x['mode'],frame_ms=x['frame_ms'],p95_ms=x['p95_ms']) for x in result],indent=2))
if __name__=='__main__':main()
