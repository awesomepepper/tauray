"""Tune existing CUTLASS tile choices on actual live activations, before gates.

FP16 operands/epilogues and FP32 accumulation stay unchanged. Candidate
correctness uses the existing native-convolution absolute limits; full-model
HDR/PSNR/SSIM quality gates run after selection. No headline frame includes it.
"""
import json
from pathlib import Path
import torch

def tune_native(pipe,inputs,cameras,out,meter):
 native=pipe.ad.native;original=native.conv;calls={}
 def key(x,w):return (x.shape[0],x.shape[1],x.shape[2],x.shape[3],w.shape[0])
 def capture(x,w,b,relu=True,tile=1):
  calls.setdefault(key(x,w),(x,w,b,relu,tile))
  return original(x,w,b,relu,tile)
 native.conv=capture
 try:
  prepared=pipe.prepare(inputs,cameras,meter());pipe.run(prepared,meter())
 finally:native.conv=original
 choices={};records=[]
 for shape,(x,w,b,relu,default) in calls.items():
  reference=original(x,w,b,relu,default);candidates=[]
  for tile in (0,1,2):
   result=original(x,w,b,relu,tile);delta=result.float()-reference.float()
   rmse=float(delta.square().mean().sqrt());maximum=float(delta.abs().max())
   valid=bool(torch.isfinite(result).all()) and rmse<1e-4 and maximum<=.002
   timings=[]
   if valid:
    for i in range(28):
     begin=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
     begin.record();result=original(x,w,b,relu,tile);end.record();end.synchronize()
     if i>=8:timings.append(begin.elapsed_time(end))
   candidates.append(dict(tile=tile,valid=valid,rmse=rmse,max_abs=maximum,mean_ms=sum(timings)/len(timings) if timings else None,samples_ms=timings))
  best=min((v for v in candidates if v['valid']),key=lambda v:v['mean_ms'])['tile']
  choices[shape]=best;records.append(dict(shape=list(shape),default_tile=default,selected_tile=best,candidates=candidates))
 def selected(x,w,b,relu=True,tile=1):return original(x,w,b,relu,choices.get(key(x,w),tile))
 native.conv=selected
 path=Path(out)/'convolution-tuning.json'
 path.write_text(json.dumps(dict(gpu=torch.cuda.get_device_name(),shapes=records,warmup=8,samples=20,source='actual live-frame activations',precision='unchanged FP16 operands/epilogue, FP32 accumulation',full_model_quality_gate_pending=True),indent=2)+'\n')
 calls.clear()
