"""Matched single-GPU live benchmark; unprofiled timing and CUPTI separate."""
import sys, os, argparse, socket, array, contextlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from experiment import *

class ProfileMeter(Meter):
 def run(self,name,fn,*args):
  if self.profile:
   with t.profiler.record_function('stage::'+name):
    return super().run(name,fn,*args)
  return super().run(name,fn,*args)

@t.inference_mode()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--socket',required=True);ap.add_argument('--output',type=Path,required=True)
 ap.add_argument('--model',required=True);ap.add_argument('--scene',required=True);a=ap.parse_args()
 setup();out=a.output
 server=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM);server.bind(a.socket);os.chmod(a.socket,0o600);server.listen(1)
 conn,_=server.accept();conn.settimeout(1200);data,anc,flags,_=conn.recvmsg(1,socket.CMSG_SPACE(4));assert data==b'F' and not flags
 fds=array.array('i')
 for lev,kind,v in anc:
  if lev==socket.SOL_SOCKET and kind==socket.SCM_RIGHTS:fds.frombytes(v[:4])
 assert len(fds)==1
 file=conn.makefile('rb');meta=bridge.receive(file);h,w=meta['height'],meta['width']
 assert (h,w)==(1760,1680)
 assert bytes(meta['uuid']).hex()==str(t.cuda.get_device_properties(0).uuid).removeprefix('GPU-').replace('-','')
 external=bridge.ExternalArray(fds[0],meta);buffer=t.as_tensor(external,device='cuda');assert buffer.data_ptr()==external.pointer.value
 inputs=bridge.unpack(buffer,h,w)
 native=rt.Native('rt-balanced' if a.model=='rt-fast' else a.model,h,w) if a.model.startswith('rt-') else None
 if a.model=='rt-fast':
  for filt in native.filters:native.lib.oidnSetFilterInt(filt,b'quality',4);native.lib.oidnCommitFilter(filt);native.check()
  native.metadata['quality']='rt-fast'
 pipe=None if native else Pipeline(h,w,'optimized')
 post=schedule.FrameWriteback('/ssd7/syq/stereo-oidn-migration/build/sm89/libwriteback.so')
 write(out/'metadata.json',dict(model=a.model,source=native.metadata if native else pipe.metadata,python=sys.executable,torch=t.__version__,gpu=t.cuda.get_device_name(),size=[h,w],training_paused=False,
  source_files={str(f):sha(f) for f in (R/'research/stereo_oidn/stereo_oidn').glob('inference_*.py')},postprocessing='same FrameWriteback for all migrated methods',pose='p00'))
 bridge.send(conn,{'ok':True});frame=0
 try:
  with (out/'worker.jsonl').open('x') as log:
   while (request:=bridge.receive(file)) is not None:
    if frame==14:
     assert bool(t.isfinite(inputs['color']).all()) and bool((inputs['color']>0).any())
     write(out/'cameras.json',request['cameras'])
     # Independent live render runs must supply identical raw buffers at frame14.
     raw_hash={k:hashlib.sha256(v.cpu().contiguous().numpy().tobytes()).hexdigest() for k,v in inputs.items()}
     write(out/'input-hashes.json',raw_hash)
     if pipe:
      from tune_rtx4090_convolutions import tune_native
      tune_native(pipe,inputs,request['cameras'],out,Meter)
      q=pipe.parity(inputs,request['cameras'],a.scene,'p00');write(out/'quality.json',q)
      assert q['quality_guard_passed'],'quality gate failed'
      tune_record=read(out/'convolution-tuning.json');tune_record['full_model_quality_gate_pending']=False;tune_record['full_model_quality_gate_passed']=True;write(out/'convolution-tuning.json',tune_record)
      if a.model=='h2':
       # Isolated GPU forward only, identical live input/camera/weights.
       # Excluded from real-frame timing; CUDA events, no profiler.
       ref=pipe.prepare(inputs,request['cameras'],Meter(),True)
       opt=pipe.prepare(inputs,request['cameras'],Meter())
       pairs=[('original',ref,True),('optimized',opt,False)]
       timings={k:[] for k,_,_ in pairs}
       for repeat in range(28):
        for name,prepared,original in (pairs if repeat%2==0 else pairs[::-1]):
         begin=t.cuda.Event(enable_timing=True);end=t.cuda.Event(enable_timing=True)
         begin.record();value=pipe.run(prepared,Meter(),original);end.record();end.synchronize()
         if repeat>=8:timings[name].append(begin.elapsed_time(end))
       write(out/'h2-forward-comparison.json',dict(ms=timings,mean_ms={k:float(np.mean(v)) for k,v in timings.items()},warmup=8,samples=20,scope='GPU forward only; same frozen weights, input and camera; no profiler'))
       del ref,opt,value
    profile=frame>=112;m=ProfileMeter(frame>=96,profile)
    ctx=t.profiler.profile(activities=[t.profiler.ProfilerActivity.CPU,t.profiler.ProfilerActivity.CUDA]) if profile else contextlib.nullcontext()
    with ctx as prof:
     events=[t.cuda.Event(enable_timing=True) for _ in range(4)]
     start=time.perf_counter();events[0].record()
     if native:
      clean=m.run('prepare.clean',rt.clean,inputs)
      def copy_inputs():
       for k in ('color','albedo','normal'):native.storage[k].copy_(clean[k].permute(0,2,3,1))
      m.run('prepare.input_copy',copy_inputs);p=None
     else:p=pipe.prepare(inputs,request['cameras'],m)
     events[1].record()
     if native:y=native.forward()
     else:y=pipe.run(p,m)
     events[2].record()
     result=y if native else m.run('post.inverse',pipe.ad.native.inverse,y[0],p[1])
     m.run('post.checked_writeback',post.submit,result,inputs['color'],None if native else getattr(pipe.p,'camera_info',None))
     events[3].record();events[3].synchronize();post.finish()
     if frame==14:
      assert t.equal(result,inputs['color'])
      write(out/'output-check.json',dict(finite=True,writeback_exact=True))
      if native:
       manifest,_=c.cohort('kitchen' if a.scene=='kitchen' else 'oldnoise');sample=next(v for v in read(manifest)['samples'] if v['scene']==a.scene and v['pose_id']=='p00');ref=sample['static_archive'];assert sha(ref['path'])==ref['sha256']
       with np.load(ref['path']) as z:target=t.from_numpy(z['target'].copy()).cuda().float().clamp_min(0)
       write(out/'quality.json',dict(model=a.model,metrics=metrics(result,target),target=ref,finite=True,scope='unmodified official RT API; no optimized-vs-original network comparison'))
     row=dict(frame=frame,worker_wall_ms=(time.perf_counter()-start)*1000,prepare_gpu_ms=events[0].elapsed_time(events[1]),network_gpu_ms=events[1].elapsed_time(events[2]),inverse_write_gpu_ms=events[2].elapsed_time(events[3]),stages=m.values())
    if profile:prof.export_chrome_trace(str(out/f'trace-{frame}.json'))
    bridge.send(conn,{'ok':True,'frame':request['frame']})
    log.write(json.dumps(row,allow_nan=False)+'\n');log.flush();frame+=1
  assert frame==116
  write(out/'memory.json',dict(peak_allocated_gib=t.cuda.max_memory_allocated()/2**30,includes_quality_oracle=True))
 finally:
  if native:native.close()
  conn.close();server.close()
if __name__=='__main__':main()
