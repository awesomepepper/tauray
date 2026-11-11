from experiment import *
import argparse, socket, array
@t.inference_mode()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--socket',required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--mode',choices=['original','optimized'],required=True);ap.add_argument('--scene',required=True);ap.add_argument('--pose',default='p00');a=ap.parse_args()
 setup();out=a.output
 server=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM);server.bind(a.socket);os.chmod(a.socket,0o600);server.listen(1)
 conn,_=server.accept();conn.settimeout(1200);data,anc,flags,_=conn.recvmsg(1,socket.CMSG_SPACE(4));assert data==b'F' and not flags
 fds=array.array('i')
 for lev,kind,v in anc:
  if lev==socket.SOL_SOCKET and kind==socket.SCM_RIGHTS:fds.frombytes(v[:4])
 assert len(fds)==1
 file=conn.makefile('rb');meta=bridge.receive(file);h,w=meta['height'],meta['width']
 assert bytes(meta['uuid']).hex()==str(t.cuda.get_device_properties(0).uuid).removeprefix('GPU-').replace('-','')
 external=bridge.ExternalArray(fds[0],meta);buffer=t.as_tensor(external,device='cuda');assert buffer.data_ptr()==external.pointer.value
 inputs=bridge.unpack(buffer,h,w);pipe=Pipeline(h,w,a.mode)
 post=schedule.FrameWriteback('/data2/syq/stereo-oidn-h8-prep-opt-20261102/build/libwriteback.so')
 write(out/'metadata.json',dict(model=MODEL,mode=a.mode,source=pipe.metadata,python=sys.executable,torch=t.__version__,gpu=t.cuda.get_device_name(),size=[h,w],gpu1='training continues; see group-gpu-telemetry.csv in experiment root',source_files={str(f):sha(f) for f in (R/'research/stereo_oidn/stereo_oidn').glob('inference_*.py')}))
 bridge.send(conn,{'ok':True});frame=0
 try:
  with (out/'worker.jsonl').open('x') as log:
   while (request:=bridge.receive(file)) is not None:
    if frame==14:
     quality=pipe.parity(inputs,request['cameras'],a.scene,a.pose);write(out/'quality.json',quality)
     assert quality['quality_guard_passed'],'quality gate failed; retained quality.json'
    m=Meter(frame>=96);events=[t.cuda.Event(enable_timing=True) for _ in range(4)]
    start=time.perf_counter();events[0].record()
    p=pipe.prepare(inputs,request['cameras'],m,original=a.mode=='original');events[1].record()
    y=pipe.run(p,m,original=a.mode=='original');events[2].record()
    if a.mode=='original':
     result=m.run('post.inverse',lambda:pipe.pu.inverse(y[0].float().clamp_min(0))/p[1])
    else:result=m.run('post.inverse',pipe.ad.native.inverse,y[0],p[1])
    m.run('post.checked_writeback',post.submit,result,inputs['color'],getattr(pipe.p,'camera_info',None))
    events[3].record();events[3].synchronize();post.finish()
    if frame==14:
     assert t.equal(result,inputs['color']);quality['output_writeback_exact']=True;write(out/'quality.json',quality)
    bridge.send(conn,{'ok':True,'frame':request['frame']})
    row=dict(frame=frame,worker_wall_ms=(time.perf_counter()-start)*1000,prepare_gpu_ms=events[0].elapsed_time(events[1]),network_gpu_ms=events[1].elapsed_time(events[2]),inverse_write_gpu_ms=events[2].elapsed_time(events[3]),stages=m.values())
    log.write(json.dumps(row,allow_nan=False)+'\n');log.flush();frame+=1
  write(out/'memory.json',dict(peak_allocated_gib=t.cuda.max_memory_allocated()/2**30,peak_reserved_gib=t.cuda.max_memory_reserved()/2**30,includes_quality_oracle=True))
 finally:conn.close();server.close()
if __name__=='__main__':main()
