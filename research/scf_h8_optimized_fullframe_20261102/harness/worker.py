from bench_common import *
import argparse,socket,array,contextlib
@t.inference_mode()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--socket',required=True);ap.add_argument('--output',required=True);ap.add_argument('--model',choices=['rt-balanced','scf-h8-wide'],required=True);ap.add_argument('--scene',required=True);ap.add_argument('--pose',required=True);args=ap.parse_args()
    setup();out=Path(args.output);server=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM);server.bind(args.socket);os.chmod(args.socket,0o600);server.listen(1)
    conn,_=server.accept();conn.settimeout(1200);data,anc,flags,_=conn.recvmsg(1,socket.CMSG_SPACE(4));assert data==b'F' and not flags
    fds=array.array('i')
    for lev,kind,v in anc:
        if lev==socket.SOL_SOCKET and kind==socket.SCM_RIGHTS:fds.frombytes(v[:4])
    assert len(fds)==1
    file=conn.makefile('rb');meta=bridge.receive(file);h,w=meta['height'],meta['width']
    assert bytes(meta['uuid']).hex()==str(t.cuda.get_device_properties(0).uuid).removeprefix('GPU-').replace('-','')
    external=bridge.ExternalArray(fds[0],meta);buffer=t.as_tensor(external,device='cuda');assert buffer.data_ptr()==external.pointer.value
    a=bridge.unpack(buffer,h,w);native=rt.Native('rt-balanced',h,w) if args.model=='rt-balanced' else None
    pipe=None if native else Pipeline(h,w)
    write(out/'metadata.json',dict(model=args.model,source=native.metadata if native else pipe.metadata,python=sys.executable,torch=t.__version__,gpu=t.cuda.get_device_name(),size=[h,w],precision='Native RT embedded defaults' if native else 'FP16 weights/activations, FP32 PU/geometry, FP64 surface positions, TF32 off'))
    bridge.send(conn,{'ok':True});frame=0
    with (out/'worker.jsonl').open('x') as log:
        while (request:=bridge.receive(file)) is not None:
            if frame==14:
                assert bool((a['color']>0).any()),'black render'
                if pipe:
                    q=pipe.quality(a,request['cameras'],args.scene,args.pose);write(out/'quality.json',q)
                    if not q['passed'] or (args.scene,args.pose)==('staircase','p00'):
                        np.savez(out/'quality-raw-aovs.npz',**{k:v.cpu().numpy() for k,v in a.items()})
                        write(out/'quality-cameras.json',request['cameras'])
                    # Timing a reviewed numerical-warning candidate is not a
                    # quality pass. Preserve q['passed']==False and all inputs.
                    warning_only=(args.scene,args.pose) in {('staircase','p00'),('bathroom2','p08')} and all(v['psnr'] and v['ssim'] for v in q['gates'])
                    assert q['passed'] or warning_only,q
            profile=frame>=62;m=Meter(frame>=46,profile)
            ctx=t.profiler.profile(activities=[t.profiler.ProfilerActivity.CPU,t.profiler.ProfilerActivity.CUDA]) if profile else contextlib.nullcontext()
            with ctx as prof:
                ev=[t.cuda.Event(enable_timing=True) for _ in range(4)];start=time.perf_counter();ev[0].record()
                if native:
                    clean=m.run('external.clean',rt.clean,a)
                    def copy_inputs():
                        for k in ('color','albedo','normal'):native.storage[k].copy_(clean[k].permute(0,2,3,1))
                    m.run('external.input_copy',copy_inputs);p=None
                else:p=pipe.prepare(a,request['cameras'],m)
                ev[1].record();y=native.forward() if native else pipe.run(p,m);ev[2].record()
                result=y if native else m.run('post.inverse',pipe.ad.native.inverse,y[0],p[1])
                def check():assert bool(t.isfinite(result).all()),'nonfinite output'
                m.run('post.finite_check',check);m.run('post.writeback',a['color'].copy_,result)
                ev[3].record();ev[3].synchronize()
                row=dict(frame=frame,worker_wall_ms=(time.perf_counter()-start)*1000,prepare_gpu_ms=ev[0].elapsed_time(ev[1]),network_gpu_ms=ev[1].elapsed_time(ev[2]),inverse_write_gpu_ms=ev[2].elapsed_time(ev[3]),stages=m.values())
            if profile:prof.export_chrome_trace(str(out/f"{'rt' if native else 'h8'}-trace-{frame}.json"))
            log.write(json.dumps(row,allow_nan=False)+'\n');log.flush();bridge.send(conn,{'ok':True,'frame':request['frame']});frame+=1
    if native:native.close()
    conn.close();server.close()
if __name__=='__main__':main()
