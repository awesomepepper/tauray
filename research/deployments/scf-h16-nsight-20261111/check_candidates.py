"""Small same-input H16 layout and decoder convolution experiment."""
import json,fcntl,statistics,importlib
import torch as t
import experiment as e
ROOT=e.P;OUT=ROOT/'outputs/scf-h16-nsight-20261111'
@t.inference_mode()
def main():
 lock=(ROOT/'outputs/gpu-benchmark.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 e.setup();data=t.load(OUT/'live-input.pt',map_location='cpu',weights_only=True);inputs={}
 for k,v in data['inputs'].items():inputs[k]=t.empty_strided(v['value'].shape,v['stride'],device='cuda',dtype=v['value'].dtype).copy_(v['value'])
 pipe=e.Pipeline(1760,1680,'optimized');native=pipe.ad.native;raw=native.conv
 tune=json.loads((OUT/'baseline/kitchen-p00-scf-h16-on/convolution-tuning.json').read_text());choices={tuple(v['shape']):v['selected_tile'] for v in tune['shapes']}
 def key(x,w):return (x.shape[0],x.shape[1],x.shape[2],x.shape[3],w.shape[0])
 def conv(x,w,b,relu=True,tile=1):return raw(x,w,b,relu,choices.get(key(x,w),tile))
 native.conv=conv
 p=pipe.prepare(inputs,data['cameras'],e.Meter())
 layouts=importlib.import_module('scf_optimized.inference_h16_layout_opt').H16Layouts(pipe.ad)
 layouts.enabled=False;reference=pipe.ad.encode(p[0]);yb=pipe.run(p,e.Meter())
 layouts.enabled=True;candidate=pipe.ad.encode(p[0]);yc=pipe.run(p,e.Meter())
 checks={k:dict(exact=t.equal(reference[k],candidate[k]),old_stride=list(reference[k].stride()),new_stride=list(candidate[k].stride())) for k in reference}
 assert all(v['exact'] for v in checks.values()),checks
 d=yc.float()-yb.float();output_delta=dict(rmse=d.square().mean().sqrt().item(),max_abs=d.abs().max().item(),exact=t.equal(yb,yc))
 assert output_delta['rmse']<1e-4 and output_delta['max_abs']<=.002
 times={'baseline':[],'nhwc_skips':[]}
 for i in range(28):
  for name in (list(times) if i%2==0 else list(times)[::-1]):
   layouts.enabled=name=='nhwc_skips'
   a=t.cuda.Event(enable_timing=True);b=t.cuda.Event(enable_timing=True)
   a.record();y=pipe.run(p,e.Meter());b.record();b.synchronize()
   if i>=8:times[name].append(a.elapsed_time(b))
 print('layout forward', {k:statistics.mean(v) for k,v in times.items()},flush=True)
 calls={}
 def capture(x,w,b,relu=True,tile=1):
  calls.setdefault(key(x,w),(x,w,b,relu,tile));return conv(x,w,b,relu,tile)
 native.conv=capture;layouts.enabled=True;pipe.run(p,e.Meter());native.conv=conv
 rows=[]
 for shape,(x,w,b,relu,tile) in calls.items():
  def run(which):
   if which=='native':return conv(x,w,b,relu,tile)
   if relu:return t.ops.aten.cudnn_convolution_relu.default(x,w,b,[1,1],[1,1],[1,1],1)
   return t.nn.functional.conv2d(x,w,b,padding=1)
  ref=run('native');v=run('cudnn');d=v.float()-ref.float()
  delta=dict(rmse=d.square().mean().sqrt().item(),max_abs=d.abs().max().item(),finite=t.isfinite(v).all().item())
  ts={'native':[],'cudnn':[]}
  for i in range(28):
   for name in (list(ts) if i%2==0 else list(ts)[::-1]):
    a=t.cuda.Event(enable_timing=True);b_event=t.cuda.Event(enable_timing=True);a.record();v=run(name);b_event.record();b_event.synchronize()
    if i>=8:ts[name].append(a.elapsed_time(b_event))
  row=dict(shape=shape,delta=delta,mean_ms={k:statistics.mean(v) for k,v in ts.items()},samples_ms=ts)
  rows.append(row);print({k:v for k,v in row.items() if k!='samples_ms'},flush=True)
 result=dict(layout_checks=checks,layout_output_delta=output_delta,forward_ms=times,forward_mean_ms={k:statistics.mean(v) for k,v in times.items()},convolutions=rows)
 (OUT/'candidate-checks.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
