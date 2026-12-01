import json, statistics, csv, re, argparse
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def rows(p):return [json.loads(x) for x in p.read_text().splitlines()]
def vkframes(path):
 result={};current=None
 for line in path.read_text().splitlines():
  match=re.match(r'FRAME (\d+):',line)
  if match:current=int(match[1]);result[current]={}
  match=re.match(r'\s*\[(.+)\] ([0-9.eE+-]+) ms',line)
  if match:
   key,value=match.groups();result[current][key]=result[current].get(key,0)+float(value)
 return result
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--groups',nargs='+');a=ap.parse_args()
 if a.groups is None:a.groups=[d.name for d in (P/'live').iterdir() if d.is_dir() and (d.name.startswith('main') or d.name=='baseline')]
 result=[];stages=[];quality=[]
 for group in a.groups:
  for d in sorted((P/'live'/group).glob('*')):
   if not (d/'complete.json').exists():continue
   meta=read(d/'metadata.json');cmd=read(d/'command.json')['command']
   replay=next(x.split('=',1)[1] for x in cmd if x.startswith('--stereo-camera-replay='))
   scene=Path(replay).parent.name;pose=Path(replay).stem;model=meta['model'];mode=meta['mode']
   fs=rows(d/'frame-timing.jsonl');ws=rows(d/'worker.jsonl');vk=vkframes(d/'vulkan-timing.log')
   assert len(fs)==len(ws)==112
   q=read(d/'quality.json');assert q['quality_guard_passed'] and q['output_writeback_exact']
   identity=dict(group=group,scene=scene,pose=pose,model=model,mode=mode)
   quality.append(dict(**identity,**q));samples=[]
   for i in range(16,96):
    assert fs[i]['frame']==ws[i]['frame']==i
    v=vk[i];r=dict(frame_ms=fs[i]['completed_frame_ms'],render_ms=sum(v[k] for k in ('scene update','envmap','gbuffer rasterization','restir native left','restir native right','stereo restir v2.1')),prepare_ms=ws[i]['prepare_gpu_ms'],forward_ms=ws[i]['network_gpu_ms'],post_ms=ws[i]['inverse_write_gpu_ms'],display_ms=v['tonemap (2 viewports)']+v['copy gbuffer'])
    r['other_ms']=r['frame_ms']-sum(r[k] for k in ('render_ms','prepare_ms','forward_ms','post_ms','display_ms'));samples.append(r)
   result.append(dict(**identity,frames=80,**{k:statistics.mean(x[k] for x in samples) for k in samples[0]},p95_ms=float(np.percentile([x['frame_ms'] for x in samples],95)),forward_p95_ms=float(np.percentile([x['forward_ms'] for x in samples],95)),path=str(d)))
   for k in ws[96]['stages']:stages.append(dict(**identity,stage=k,ms=statistics.mean(x['stages'][k] for x in ws[96:112])))
 averages=[]
 for model,mode in sorted({(x['model'],x['mode']) for x in result}):
  selected=[x for x in result if x['model']==model and x['mode']==mode]
  averages.append(dict(model=model,mode=mode,scenes=len(selected),**{k:statistics.mean(x[k] for x in selected) for k in ('render_ms','prepare_ms','forward_ms','post_ms','display_ms','other_ms','frame_ms','p95_ms')}))
 network=[]
 for model in sorted({x['model'] for x in result if x['mode']=='optimized'}):
  for stage in sorted({x['stage'] for x in stages if x['stage'].startswith('network.')}):
   values=[x for x in stages if x['model']==model and x['mode']=='optimized' and x['stage']==stage]
   absent=(model=='mono' and stage.split('.')[1] in ('importance','splat','fusion','gather','local_fusion','native_h8','native_h4')) or (stage=='network.local_fusion' and 'local' not in model) or (stage=='network.native_h8' and not model.startswith('h16')) or (stage=='network.native_h4' and not model.startswith(('h16','h8')))
   network.append(dict(model=model,stage=stage,scenes=len(values),ms=None if absent else statistics.mean(x['ms'] for x in values)))
 complete=sum(x['mode']=='optimized' for x in result)==56 and sum(x['group']=='baseline' for x in result)==14
 out=dict(complete=complete,fullframe=result,event_stages=stages,network_stage_averages=network,quality=quality,averages=averages)
 (P/'results.json').write_text(json.dumps(out,indent=2)+'\n')
 for name,data in [('fullframe.csv',result),('event-stages.csv',stages),('averages.csv',averages),('network-stages.csv',network)]:
  if data:
   with (P/name).open('w') as f:w=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator='\n');w.writeheader();w.writerows(data)
 print(json.dumps(averages,indent=2))
if __name__=='__main__':main()
