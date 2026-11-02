import os
if os.environ.get('SCF_WORKER_CPUS'):os.sched_setaffinity(0,{int(v) for v in os.environ['SCF_WORKER_CPUS'].split(',')})
from experiment import *
import argparse
@t.inference_mode()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--socket',required=True);ap.add_argument('--output',required=True);ap.add_argument('--mode',choices=MODES,required=True);args=ap.parse_args()
 base.setup();assert (P/'training-paused.json').exists();out=Path(args.output)
 server=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM);server.bind(args.socket);os.chmod(args.socket,0o600);server.listen(1)
 conn,_=server.accept();conn.settimeout(1200);data,anc,flags,_=conn.recvmsg(1,socket.CMSG_SPACE(4));assert data==b'F' and not flags
 fds=array.array('i')
 for lev,kind,v in anc:
  if lev==socket.SOL_SOCKET and kind==socket.SCM_RIGHTS:fds.frombytes(v[:4])
 assert len(fds)==1
 file=conn.makefile('rb');meta=bridge.receive(file);h,w=meta['height'],meta['width']
 assert bytes(meta['uuid']).hex()==str(t.cuda.get_device_properties(0).uuid).removeprefix('GPU-').replace('-','')
 external=bridge.ExternalArray(fds[0],meta);buffer=t.as_tensor(external,device='cuda');assert buffer.data_ptr()==external.pointer.value
 a=bridge.unpack(buffer,h,w);native=base.rt.Native('rt-balanced',h,w) if args.mode=='rt' else None
 pipe=None if native else Pipeline(h,w,args.mode)
 post=None if native else schedule.FrameWriteback(PREV/'build/libwriteback.so')
 write(out/'metadata.json',dict(mode=args.mode,source=native.metadata if native else pipe.metadata,python=sys.executable,torch=t.__version__,gpu=t.cuda.get_device_name(),size=[h,w],unchanged_network=True,cpu_affinity=sorted(os.sched_getaffinity(0)),torch_cpu_threads=t.get_num_threads()))
 fixed=[t.cuda.Event(enable_timing=True) for _ in range(4)];gc_enabled=gc.isenabled()
 bridge.send(conn,{'ok':True});frame=0;gc_events=[]
 def gc_event(phase,info):gc_events.append(dict(phase=phase,time=time.perf_counter(),generation=info['generation']))
 gc.callbacks.append(gc_event)
 try:
  with (out/'worker.jsonl').open('x') as log:
   while (request:=bridge.receive(file)) is not None:
    if frame==14:
     scene,pose,_=out.name.rsplit('-',2)
     quality=pipe.parity(a,request['cameras'],scene,pose) if pipe else dict(passed=True,quality_guard_passed=True,scope='Native RT finite-output/copy check, not a before/after network quality comparison')
     write(out/'parity.json',quality)
     assert quality['quality_guard_passed'],quality
     if args.mode in ('scheduled','deferred'):gc.collect();gc.disable()
    profile=frame>=116;m=Meter(frame>=96,profile)
    ctx=t.profiler.profile(activities=[t.profiler.ProfilerActivity.CPU,t.profiler.ProfilerActivity.CUDA]) if profile else contextlib.nullcontext()
    with ctx as prof:
     ev=fixed if args.mode in ('scheduled','deferred') else [t.cuda.Event(enable_timing=True) for _ in range(4)]
     start=time.perf_counter();n_gc=len(gc_events);ev[0].record()
     if native:
      clean=m.run('external.clean',base.rt.clean,a)
      def copy_inputs():
       for k in ('color','albedo','normal'):native.storage[k].copy_(clean[k].permute(0,2,3,1))
      m.run('external.input_copy',copy_inputs);p=None
     else:p=pipe.prepare(a,request['cameras'],m)
     ev[1].record();y=native.forward() if native else pipe.run(p,m);ev[2].record()
     result=y if native else m.run('post.inverse',pipe.ad.native.inverse,y[0],p[1])
     if post:m.run('post.checked_writeback',post.submit,result,a['color'],getattr(pipe.p,'camera_info',None))
     else:
      def check():
       assert bool(t.isfinite(result).all()),'nonfinite output'
      m.run('post.finite_check',check);m.run('post.writeback',a['color'].copy_,result)
     ev[3].record();ev[3].synchronize()
     if post:post.finish() # same frame fence; NEVER acknowledge an invalid frame
     if frame==14:
      quality['output_writeback_exact']=t.equal(result,a['color']);assert quality['output_writeback_exact']
      write(out/'parity.json',quality)
     bridge.send(conn,{'ok':True,'frame':request['frame']})
     row=dict(frame=frame,worker_wall_ms=(time.perf_counter()-start)*1000,prepare_gpu_ms=ev[0].elapsed_time(ev[1]),network_gpu_ms=ev[1].elapsed_time(ev[2]),inverse_write_gpu_ms=ev[2].elapsed_time(ev[3]),stages=m.values(),gc_events=gc_events[n_gc:])
    if profile:prof.export_chrome_trace(str(out/f'trace-{frame}.json'))
    log.write(json.dumps(row,allow_nan=False)+'\n');log.flush()
    frame+=1
    if args.mode=='deferred' and frame>14:
     # No unbounded GC suppression: do collections after acknowledgement so
     # they can overlap the next render, never omit them from a long-lived worker.
     if frame%256==0:gc.collect(2)
     elif frame%64==0:gc.collect(1)
     elif gc.get_count()[0]>gc.get_threshold()[0]:gc.collect(0)
 finally:
  if pipe:write(out/'camera-cache.json',dict(hits=pipe.cached_camera.hits,misses=pipe.cached_camera.misses))
  if native:native.close()
  gc.callbacks.remove(gc_event)
  if gc_enabled:gc.enable()
  conn.close();server.close()
if __name__=='__main__':main()
