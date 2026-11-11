"""Same-scope CUPTI kernel attribution for all models. Never rescale timings."""
import json,csv,statistics,importlib.util,collections
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('legacy_rt_labels','/data3/syq/stereo-oidn-rt-scf-fullprofile-20261025/report.py')
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
SCENES=['kitchen','bathroom','living-room-2','modern-hall','staircase','bathroom2','living-room']
MODELS=['h2','h8','h8-local','h16','h16-local','rt-balanced']
def read(p):return json.loads(p.read_text())
def lines(p):return [json.loads(x) for x in p.read_text().splitlines()]
def write(p,d):p.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def csvout(name,rows):
 with (P/name).open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def parse(path,native):
 es=read(path)['traceEvents']
 scopes=[v for v in es if v.get('cat')=='user_annotation' and v.get('name','').startswith(('h2::','h8::','h16::','stage::'))]
 runtime={v['args']['correlation']:v for v in es if v.get('cat') in ('cuda_runtime','cuda_driver') and 'correlation' in v.get('args',{})}
 gpu=sorted([v for v in es if v.get('cat') in ('kernel','gpu_memcpy','gpu_memset')],key=lambda v:v['ts'])
 native_map={};groups=collections.defaultdict(float);audit=[]
 if native:
  kernels=[v for v in gpu if v['cat']=='kernel' and ('oidn::' in v['name'] or 'cutlass' in v['name'])]
  assert len(kernels)==66,(path,len(kernels))
  assert len({k['args']['stream'] for k in kernels})==1
  for eye in range(2):
   for i,(label,token) in enumerate(old.LABELS):
    k=kernels[eye*33+i];assert token in k['name'],(path,label,k['name'])
    native_map[id(k)]='rt::'+label
 for k in gpu:
  group=native_map.get(id(k))
  if group is None:
   launch=runtime.get(k.get('args',{}).get('correlation'))
   options=[] if launch is None else [v for v in scopes if v['tid']==launch['tid'] and v['ts']<=launch['ts']<=v['ts']+v['dur']]
   group=min(options,key=lambda v:v['dur'])['name'] if options else 'unattributed'
  if group.startswith(('h2::','h8::','h16::')):group='network.'+group.split('::')[1]
  elif group.startswith('stage::'):group=group[7:]
  groups[group]+=k['dur']/1000
  audit.append(dict(group=group,kind=k['cat'],kernel=k['name'],ms=k['dur']/1000,correlation=k.get('args',{}).get('correlation')))
 total=sum(v['dur'] for v in gpu)/1000
 assert abs(sum(groups.values())-total)<1e-5
 write(path.with_name(path.stem+'-attribution.json'),dict(groups=groups,total_gpu_busy_ms=total,activities=audit))
 return dict(groups=groups,total=total)
def functional(g,native):
 def add(*ks):return sum(g.get(k,0) for k in ks)
 if not native:
  return dict(camera=g.get('prepare.camera',0),visibility=g.get('prepare.visibility',0),geometry=g.get('prepare.geometry',0),
   exposure=g.get('prepare.exposure',0),input_pack=g.get('prepare.pu_pack',0),external_clean=None,external_copy=None,
   encode=g.get('network.encode',0),importance=g.get('network.importance',0),splat=g.get('network.splat',0),fusion=g.get('network.fusion',0),
   trunk=g.get('network.center_trunk',0),gather=g.get('network.gather',0),local=g.get('network.local_fusion',0),
   native_h8=g.get('network.native_h8',0),native_h4=g.get('network.native_h4',0),
   h2_join=g.get('network.join_h2',0),h2_conv=g.get('network.decode_h2',0),h2_total=add('network.join_h2','network.decode_h2'),
   h1=g.get('network.decode_h1',0),inverse=g.get('post.inverse',0),checked_writeback=g.get('post.checked_writeback',0),unattributed=g.get('unattributed',0))
 return dict(camera=None,visibility=None,geometry=None,exposure=add(*['rt::autoexposure.'+s for s in ('downsample','reduce','final')]),
  input_pack=g.get('rt::input.process',0),external_clean=g.get('prepare.clean',0),external_copy=g.get('prepare.input_copy',0),
  encode=add(*[f'rt::enc_conv{i}' for i in range(5)],*[f'rt::pool{i}' for i in range(1,5)]),importance=None,splat=None,fusion=None,
  trunk=add('rt::enc_conv5a','rt::enc_conv5b'),gather=None,local=None,
  native_h8=add('rt::dec4.upsample','rt::dec_conv4a.main','rt::dec_conv4a.skip_add','rt::dec_conv4b'),
  native_h4=add('rt::dec3.upsample','rt::dec_conv3a.main','rt::dec_conv3a.skip_add','rt::dec_conv3b'),
  h2_join=g.get('rt::dec2.upsample',0),h2_conv=add('rt::dec_conv2a.main','rt::dec_conv2a.skip_add','rt::dec_conv2b'),
  h2_total=add('rt::dec2.upsample','rt::dec_conv2a.main','rt::dec_conv2a.skip_add','rt::dec_conv2b'),
  h1=add('rt::dec1.upsample','rt::dec_conv1a.main','rt::dec_conv1a.skip_add','rt::dec_conv1b','rt::dec_conv0'),
  inverse=g.get('rt::output.process',0),checked_writeback=g.get('post.checked_writeback',0),unattributed=g.get('unattributed',0))
def main():
 full=[];busy=[];func=[];events=[];inputs=[];quality=[];commands=[]
 for scene in SCENES:
  for model in MODELS:
   d=P/'live'/f'{scene}-p00-{model}';assert read(d/'complete.json')['complete']
   fs=lines(d/'frame-timing.jsonl');ws=lines(d/'worker.jsonl');vs=old.vkframes(d/'vulkan-timing.log')
   assert len(fs)==len(ws)==116
   lat=[]
   for i in range(16,96):
    assert fs[i]['frame']==ws[i]['frame']==i
    v=vs[i];r=dict(frame_ms=fs[i]['completed_frame_ms'],render_ms=sum(v[k] for k in ('scene update','envmap','gbuffer rasterization','restir native left','restir native right','stereo restir v2.1')),
     prepare_ms=ws[i]['prepare_gpu_ms'],forward_ms=ws[i]['network_gpu_ms'],post_ms=ws[i]['inverse_write_gpu_ms'],display_ms=v['tonemap (2 viewports)']+v['copy gbuffer'])
    r['other_ms']=r['frame_ms']-sum(r[k] for k in ('render_ms','prepare_ms','forward_ms','post_ms','display_ms'));lat.append(r)
   full.append(dict(scene=scene,model=model,frames=80,**{k:statistics.mean(r[k] for r in lat) for k in lat[0]},p95_ms=float(np.percentile([r['frame_ms'] for r in lat],95))))
   for k in sorted(set().union(*(w['stages'] for w in ws[96:112]))):
    events.append(dict(scene=scene,model=model,stage=k,ms=statistics.mean(w['stages'].get(k,0) for w in ws[96:112])))
   traces=[parse(d/f'trace-{i}.json',model=='rt-balanced') for i in range(112,116)]
   groups={k:statistics.mean(x['groups'].get(k,0) for x in traces) for k in set().union(*(x['groups'] for x in traces))}
   for k,v in sorted(groups.items()):busy.append(dict(scene=scene,model=model,stage=k,ms=v))
   f=functional(groups,model=='rt-balanced')
   if model in ('h8','h8-local'):f['native_h8']=None
   if model in ('h2','h8','h16'):f['local']=None
   if model=='h2':
    for key in ('native_h8','native_h4','h2_join','h2_conv','h2_total'):f[key]=None
   func.append(dict(scene=scene,model=model,**f,total_gpu_busy_ms=statistics.mean(x['total'] for x in traces)))
   inputs.append(dict(scene=scene,model=model,hashes=read(d/'input-hashes.json'),cameras=read(d/'cameras.json')))
   command=read(d/'command.json');command['command']=[v for v in command['command'] if not v.startswith(('--headless=','--timing-output='))];commands.append(dict(scene=scene,model=model,command=command['command'],renderer_sha256=command['renderer_sha256']))
   if model!='rt-balanced':quality.append(dict(scene=scene,model=model,**read(d/'quality.json')))
 for scene in SCENES:
  rows=[r for r in commands if r['scene']==scene];assert all(r['command']==rows[0]['command'] and r['renderer_sha256']==rows[0]['renderer_sha256'] for r in rows)
  rows=[r for r in inputs if r['scene']==scene];assert all(r['cameras']==rows[0]['cameras'] for r in rows)
 input_exact={s:all(r['hashes']==[v for v in inputs if v['scene']==s][0]['hashes'] for r in inputs if r['scene']==s) for s in SCENES}
 average={m:{k:statistics.mean(r[k] for r in full if r['model']==m) for k in ('render_ms','prepare_ms','forward_ms','post_ms','display_ms','other_ms','frame_ms','p95_ms')} for m in MODELS}
 stages={m:{k:None if all(r[k] is None for r in func if r['model']==m) else statistics.mean(r[k] for r in func if r['model']==m and r[k] is not None) for k in func[0] if k not in ('scene','model')} for m in MODELS}
 result=dict(complete=True,protocol=dict(gpu=0,training_paused=True,scenes=SCENES,poses=['p00'],warmup=16,headline_frames=80,event_frames=16,cupti_frames=4,resolution=[1680,1760]),average=average,functional_average=stages,fullframe=full,functional=func,input_bitwise_equal=input_exact,quality=quality)
 write(P/'results.json',result);write(P/'input-audit.json',dict(cases=inputs,bitwise_equal=input_exact,commands=commands))
 csvout('fullframe.csv',full);csvout('functional-stages.csv',func);csvout('gpu-busy-stages.csv',busy);csvout('event-stages.csv',events)
 csvout('averages.csv',[dict(model=m,**v) for m,v in average.items()]);csvout('functional-averages.csv',[dict(model=m,**v) for m,v in stages.items()])
 text=['Matched six models: H2/H8/H8 LocalSkip-Direct/H16/H16 LocalSkip-Direct WideCanvas and native RT Balanced','STATUS: COMPLETE',
  'All reuse-on, same A6000 GPU0; both training GPUs paused. Seven scenes p00, identical renderer/flags/cameras/seeds,1680x1760/eye.',
  '16 warmup,80 unprofiled headline frames,16 separate event frames,4 separate CUPTI traces per case. 42 cases.',
  'Same fused finite-check/writeback and acknowledge-before-logging policy for all models.',
  'RT default per-eye exposure; SCF shared exposure. Native RT execute includes internal transforms; SCF forward excludes transforms.',
  'Internal functional table uses CUPTI GPU activities for ALL methods. No mixing Event and CUPTI; do not sum to unprofiled headline latency.',
  'H2 encoding ends at H2; its central trunk includes H2->H16->H2 and all H2 decoder work. Encode endpoint H8 for H8 models, H16 for H16/RT. H8 trunk includes H8->H16->H8; H16/RT trunk is bottleneck only.',
  'Frame14 raw input bitwise equivalence by scene: '+str(input_exact),'', 'REAL FRAME (ms/stereo frame)']
 for m,v in average.items():text.append(m+' '+json.dumps(v))
 text+=['','FUNCTIONAL GPU BUSY (ms/stereo frame; null=not present, native_h8 for H8 included in center trunk)']
 for m,v in stages.items():text.append(m+' '+json.dumps(v))
 text+=['','PER SCENE']+[json.dumps(r) for r in full]
 (P/'RESULTS.txt').write_text('\n'.join(text)+'\n')
 print(json.dumps(dict(complete=True,average=average,input_bitwise_equal=input_exact),indent=2))
if __name__=='__main__':main()
