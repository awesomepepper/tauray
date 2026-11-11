from suite_common import *
import argparse,array,socket
@torch.inference_mode()
def main():
    p=argparse.ArgumentParser();p.add_argument('--socket',required=True);p.add_argument('--output',required=True)
    p.add_argument('--model',choices=METHODS,required=True);p.add_argument('--verify',action='store_true')
    a=p.parse_args();setup();assert_paused();out=Path(a.output)
    server=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM);server.bind(a.socket);os.chmod(a.socket,0o600);server.listen(1)
    conn,_=server.accept();conn.settimeout(600)
    data,anc,flags,_=conn.recvmsg(1,socket.CMSG_SPACE(4));assert data==b'F' and not flags
    fds=array.array('i')
    for lev,kind,v in anc:
        if lev==socket.SOL_SOCKET and kind==socket.SCM_RIGHTS:fds.frombytes(v[:4])
    assert len(fds)==1
    file=conn.makefile('rb');meta=bridge.receive(file);h,w=meta['height'],meta['width']
    assert bytes(meta['uuid']).hex()==str(torch.cuda.get_device_properties(0).uuid).removeprefix('GPU-').replace('-','')
    external=bridge.ExternalArray(fds[0],meta);buffer=torch.as_tensor(external,device='cuda')
    assert buffer.data_ptr()==external.pointer.value
    aovs=bridge.unpack(buffer,h,w);den=Denoiser(a.model,h,w)
    write(out/'worker-meta.json',dict(method=a.model,denoiser=den.metadata,vulkan=meta,python=sys.executable,
          torch=torch.__version__,worker_sha256=sha(__file__),common_sha256=sha(ROOT/'suite_common.py')))
    bridge.send(conn,{'ok':True});frame=0
    with (out/'worker.jsonl').open('x') as log:
        while (request:=bridge.receive(file)) is not None:
            start=time.perf_counter();events=[torch.cuda.Event(enable_timing=True) for _ in range(4)]
            events[0].record();prepared=den.prepare(aovs,request['cameras']);events[1].record()
            y=den.forward(prepared);events[2].record();result=den.finish(y,prepared)
            assert torch.isfinite(result).all(),'Nonfinite output'
            if a.verify and frame==0:
                np.save(out/'expected-frame0.npy',result.cpu().numpy())
                np.savez(out/'raw-frame0.npz',**{k:v.cpu().numpy() for k,v in aovs.items()})
                write(out/'cameras-frame0.json',request['cameras'])
            aovs['color'].copy_(result);events[3].record();events[3].synchronize()
            rec=dict(frame=frame,worker_wall_ms=(time.perf_counter()-start)*1000,
                prepare_gpu_ms=events[0].elapsed_time(events[1]),network_gpu_ms=events[1].elapsed_time(events[2]),
                inverse_write_gpu_ms=events[2].elapsed_time(events[3]),total_gpu_timeline_ms=events[0].elapsed_time(events[3]))
            log.write(json.dumps(rec)+'\n');log.flush();bridge.send(conn,{'ok':True,'frame':request['frame']});frame+=1
    if den.native:den.native.close()
    conn.close();server.close()
if __name__=='__main__':main()
