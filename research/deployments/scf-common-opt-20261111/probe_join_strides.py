"""Isolated exact-copy join candidates; no model or arithmetic changes."""
import json,time,statistics,sys,fcntl,os
from pathlib import Path
import torch as t
import triton
from stereo_oidn.inference_io_decoder import _join_tiled,_join,join_hwc
ROOT=Path(__file__).resolve().parents[4]
OUT=ROOT/'outputs/scf-common-opt-20261111';OUT.mkdir(exist_ok=True)
lock=(ROOT/'outputs/gpu-benchmark.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
t.cuda.set_device(0);t.set_num_threads(4);t.manual_seed(20261111)
@t.inference_mode()
def main():
 results=[]
 for label,ca,cb,h,w,pad in [('h2-nchw',96,32,880,840,0),('h4-nchw',112,48,440,420,0),('h4-mixed',112,48,440,420,0),('h8-nchw',96,64,220,210,0)]:
  a=t.randn((2,ca,h//2,w//2),device='cuda',dtype=t.float16).contiguous(memory_format=t.channels_last)
  raw=t.randn((2,16 if cb==9 else cb,h,w),device='cuda',dtype=t.float16).contiguous(memory_format=t.channels_last);b=raw[:,:cb]
  if not label.endswith('mixed'):a=a.contiguous()
  b=b.contiguous()
  co=ca+cb+pad;out=t.empty((2,co,h,w),device='cuda',dtype=t.float16,memory_format=t.channels_last)
  reference=join_hwc(a,b,pad)
  candidates=[('tiled',bp,bc,nw) for bp in (16,32,64,128) for bc in (8,16,32,64,128) for nw in (4,8) if bp*bc>=nw*32]
  candidates += [('flat',block,0,nw) for block in (256,512,1024,2048) for nw in (4,8)]
  rows=[]
  for kind,bp,bc,nw in candidates:
   def run():
    if kind=='tiled':_join_tiled[(triton.cdiv(h*w,bp),triton.cdiv(co,bc),2)](a,b,out,h,w,ca,cb,co,*a.stride(),*b.stride(),bp,bc,num_warps=nw)
    else:_join[(triton.cdiv(2*h*w*co,bp),)](a,b,out,h,w,ca,cb,co,*a.stride(),*b.stride(),2,bp,num_warps=nw)
   try:
    run();t.cuda.synchronize();assert t.equal(out,reference)
    times=[]
    for i in range(18):
     begin=t.cuda.Event(enable_timing=True);end=t.cuda.Event(enable_timing=True);begin.record();run();end.record();end.synchronize()
     if i>=6:times.append(begin.elapsed_time(end))
    rows.append(dict(kind=kind,bp=bp,bc=bc,num_warps=nw,median_ms=statistics.median(times),mean_ms=statistics.mean(times),exact=True))
   except Exception as e:rows.append(dict(kind=kind,bp=bp,bc=bc,num_warps=nw,error=str(e)))
  rows.sort(key=lambda x:x.get('median_ms',1e9));old=next(x for x in rows if x['kind']=='tiled' and x['bp']==32 and x['bc']==32 and x['num_warps']==4)
  result=dict(label=label,shape=list(a.shape),raw_stride=list(b.stride()),baseline=old,best=rows[0],candidates=rows);results.append(result)
  (OUT/'join-strides-probe.json').write_text(json.dumps(results,indent=2)+'\n');print(label,'baseline',old['median_ms'],'best',rows[:3],flush=True)
  del a,b,raw,out,reference;t.cuda.empty_cache()
main()
