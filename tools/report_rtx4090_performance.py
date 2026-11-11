#!/usr/bin/env python3
"""Matched full-frame, CUDA-event and CUPTI reports with separate timing scopes."""
import argparse,collections,csv,importlib.util,json,re,statistics
from pathlib import Path
REPO=Path(__file__).resolve().parents[1];DEP=REPO/'research/deployments/rtx4090'

def read(p):return json.loads(p.read_text())
def lines(p):return [json.loads(s) for s in p.read_text().splitlines()]
def write(p,v):p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
def module(name,p):
 spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def trace(path,model,labels):
 es=read(path)['traceEvents'];scopes=[v for v in es if v.get('cat')=='user_annotation' and v.get('name','').startswith(('h2::','h8::','h16::','high::','stage::'))]
 runtime={v['args']['correlation']:v for v in es if v.get('cat') in ('cuda_runtime','cuda_driver') and 'correlation' in v.get('args',{})}
 gpu=sorted([v for v in es if v.get('cat') in ('kernel','gpu_memcpy','gpu_memset')],key=lambda v:v['ts']);assert gpu,'No CUPTI GPU activities'
 native_map={};groups=collections.defaultdict(float);audit=[]
 if model.startswith('rt-'):
  ks=[v for v in gpu if v['cat']=='kernel' and ('oidn::' in v['name'] or 'cutlass' in v['name'])]
  native_labels=list(labels)
  if model=='rt-high':
   enc=[]
   for level in range(1,5):enc += [(f'enc_conv{level}a','cutlass'),(f'enc_conv{level}b','cutlass'),(f'pool{level}','GPUPool')]
   native_labels=labels[:4]+enc+labels[13:]
   native_labels=[('dec_conv1c' if label=='dec_conv0' else label,token) for label,token in native_labels]
  assert len(ks)==2*len(native_labels),(model,len(ks),len(native_labels))
  assert len({k['args']['stream'] for k in ks})==1,'RT eyes must run serially on one stream'
  for eye in range(2):
   for i,(label,token) in enumerate(native_labels):
    k=ks[eye*len(native_labels)+i];assert token in k['name'],(model,eye,label,k['name']);native_map[id(k)]='rt.'+label
 for k in gpu:
  group=native_map.get(id(k))
  if group is None:
   launch=runtime.get(k.get('args',{}).get('correlation'))
   options=[] if launch is None else [s for s in scopes if s['tid']==launch['tid'] and s['ts']<=launch['ts']<=s['ts']+s['dur']]
   group=min(options,key=lambda s:s['dur'])['name'] if options else 'unattributed'
   if group.startswith(('h2::','h8::','h16::','high::')):group='network.'+group.split('::')[1]
   elif group.startswith('stage::'):group=group[7:]
  groups[group]+=k['dur']/1000
  audit.append(dict(group=group,kind=k['cat'],kernel=k['name'],ms=k['dur']/1000,correlation=k.get('args',{}).get('correlation')))
 total=sum(k['dur'] for k in gpu)/1000;assert abs(sum(groups.values())-total)<1e-5
 write(path.with_name(path.stem+'-attribution.json'),dict(groups=groups,total_gpu_busy_ms=total,activities=audit))
 return dict(groups=dict(groups),total=total)

def csvout(path,rows):
 if rows:
  with path.open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
 import numpy as np
 p=argparse.ArgumentParser();p.add_argument('output',type=Path);a=p.parse_args()
 old=module('legacy_rt_labels',DEP/'data3/syq/stereo-oidn-rt-scf-fullprofile-20261025/report.py')
 full=[];events=[];busy=[];functional=[];failed=[];inputs={};quality=[]
 for out in sorted(a.output.glob('kitchen-p00-*')):
  model=out.name.removeprefix('kitchen-p00-')
  if not (out/'complete.json').exists():failed.append(dict(model=model,error=read(out/'failed.json') if (out/'failed.json').exists() else 'incomplete'));continue
  fs=lines(out/'frame-timing.jsonl');ws=lines(out/'worker.jsonl');vs=old.vkframes(out/'vulkan-timing.log');assert len(fs)==len(ws)==116
  rows=[]
  for i in range(16,96):
   assert fs[i]['frame']==ws[i]['frame']==i;v=vs[i]
   r=dict(frame_ms=fs[i]['completed_frame_ms'],render_ms=sum(v[k] for k in ('scene update','envmap','gbuffer rasterization','restir native left','restir native right'))+v.get('stereo restir v2.1',0.),prepare_ms=ws[i]['prepare_gpu_ms'],forward_or_rt_api_ms=ws[i]['network_gpu_ms'],inverse_write_ms=ws[i]['inverse_write_gpu_ms'],tonemap_copy_ms=v['tonemap (2 viewports)']+v['copy gbuffer'])
   r['bridge_other_ms']=r['frame_ms']-sum(r[k] for k in ('render_ms','prepare_ms','forward_or_rt_api_ms','inverse_write_ms','tonemap_copy_ms'));rows.append(r)
  summary=dict(model=model,frames=80,**{k:statistics.mean(r[k] for r in rows) for k in rows[0]},frame_p95_ms=float(np.percentile([r['frame_ms'] for r in rows],95)),rt_api_includes_internal_transforms=model.startswith('rt-'))
  summary.update({k.removesuffix('_ms')+'_p95_ms':float(np.percentile([r[k] for r in rows],95)) for k in rows[0]})
  full.append(summary)
  csvout(out/'headline-frame-stages.csv',[dict(frame=i+16,**r) for i,r in enumerate(rows)])
  for key in sorted(set().union(*(w['stages'] for w in ws[96:112]))):
   values=[w['stages'].get(key,0) for w in ws[96:112]];events.append(dict(model=model,stage=key,mean_ms=statistics.mean(values),p95_ms=float(np.percentile(values,95))))
  traces=[trace(out/f'trace-{i}.json',model,old.LABELS) for i in range(112,116)]
  keys=sorted(set().union(*(t['groups'] for t in traces)));g={k:statistics.mean(t['groups'].get(k,0) for t in traces) for k in keys}
  busy.extend(dict(model=model,stage=k,mean_gpu_busy_ms=v,p95_gpu_busy_ms=float(np.percentile([t['groups'].get(k,0) for t in traces],95)),samples=4) for k,v in g.items())
  f=dict(model=model,scope='CUPTI GPU busy; separate profiled frames',total_gpu_busy_ms=statistics.mean(t['total'] for t in traces))
  if model.startswith('rt-'):
   add=lambda prefix:sum(v for k,v in g.items() if k.startswith(prefix))
   f.update(exposure_ms=add('rt.autoexposure'),input_pack_ms=g.get('rt.input.process',0),encode_ms=sum(v for k,v in g.items() if k.startswith(('rt.enc_conv0','rt.enc_conv1','rt.enc_conv2','rt.enc_conv3','rt.enc_conv4','rt.pool'))),center_trunk_ms=add('rt.enc_conv5'),inverse_ms=g.get('rt.output.process',0),checked_writeback_ms=g.get('post.checked_writeback',0))
   for level,label in [(4,'decode_h8_ms'),(3,'decode_h4_ms'),(2,'decode_h2_ms'),(1,'decode_h1_ms')]:
    f[label]=sum(v for k,v in g.items() if k.startswith((f'rt.dec{level}.',f'rt.dec_conv{level}')))
   f['decode_h1_ms']+=g.get('rt.dec_conv0',0)
  else:
   for key in ['encode','importance','splat','fusion','center_trunk','gather','local_fusion','native_h8','native_h4','join_h2','decode_h2','decode_h1']:f[key+'_ms']=g.get('network.'+key,0)
   f.update(exposure_ms=g.get('prepare.exposure',0),input_pack_ms=g.get('prepare.pu_pack',0),inverse_ms=g.get('post.inverse',0),checked_writeback_ms=g.get('post.checked_writeback',0))
   if not model.startswith('scf-'):
    for key in ('importance','splat','fusion','gather','local_fusion'):f[key+'_ms']=None
   elif '-local-' not in model:f['local_fusion_ms']=None
   if model.startswith(('scf-h2-','scf-h4-','scf-h8-','mono-ft-')) or model=='official-weights':
    f['native_h8_ms']=None
   if model.startswith(('scf-h2-','scf-h4-','mono-ft-')) or model=='official-weights':f['native_h4_ms']=None
   if model.startswith('scf-h2-'):
    f['join_h2_ms']=None;f['decode_h2_ms']=None
  functional.append(f)
  inputs[model]=dict(reuse=read(out/'command.json')['reuse'],hashes=read(out/'input-hashes.json'),cameras=read(out/'cameras.json'))
  if (out/'quality.json').exists():quality.append({**read(out/'quality.json'),'model':model})
 comparable={}
 for reuse in ('on','off'):
  group=[v for v in inputs.values() if v['reuse']==reuse];comparable[reuse]=all(v['hashes']==group[0]['hashes'] and v['cameras']==group[0]['cameras'] for v in group) if group else None
 assert all(v is not False for v in comparable.values()),'Inputs/cameras differ within the same reuse condition'
 result=dict(complete=not failed,hardware='RTX 4090',scope='kitchen p00; 1680x1760 per eye, two eyes',protocol=dict(warmup=16,headline_frames=80,event_frames=16,cupti_frames=4),fullframe=full,functional=functional,input_bitwise_equal=comparable,quality=quality,failed=failed,notes=['RT API execution includes internal exposure and input/output transforms.','CUPTI activity sums and CUDA-event durations are separate scopes; neither is rescaled to headline frame latency.','SCF stages retain their original scale-dependent boundaries.','Kernel launches, synchronization and bridge waits contribute to bridge_other_ms.'])
 write(a.output/'results.json',result);write(a.output/'input-audit.json',inputs)
 csvout(a.output/'fullframe.csv',full);csvout(a.output/'event-stages.csv',events);csvout(a.output/'gpu-busy-stages.csv',busy)
 fields=sorted(set().union(*(r for r in functional))) if functional else []
 csvout(a.output/'functional-stages.csv',[{k:r.get(k) for k in fields} for r in functional])
 text=['RTX 4090 kitchen matched performance','All values ms per stereo frame; 16 warmup + 80 unprofiled + 16 event + 4 CUPTI frames.', 'RT API includes internal exposure/transforms. CUPTI sums are not headline latency.','', 'FULL FRAME']+[json.dumps(r) for r in full]+['','FUNCTIONAL CUPTI GPU BUSY']+[json.dumps(r) for r in functional]+['','FAILED']+[json.dumps(r) for r in failed]
 (a.output/'RESULTS.txt').write_text('\n'.join(text)+'\n');print(json.dumps(dict(complete=result['complete'],models=len(full),failed=failed),indent=2))
if __name__=='__main__':main()
