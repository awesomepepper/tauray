#!/usr/bin/env python3
"""Bounded kitchen H1 live acceptance: 16 warmup / 80 timing / 16 event / 4 CUPTI."""
import argparse
import array
import contextlib
import fcntl
import hashlib
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from migrate_rtx4090_h1 import ROOT, REPO, SOURCE, CP, CP_SHA, read, write, sha, audit_deployment
from benchmark_rtx4090_live import command_for, PROTOCOL


def worker(args):
    import torch as t
    from rtx4090_h1_live import rt, bridge, Pipeline, Meter, schedule
    rt.setup()
    with t.inference_mode():
        pipeline=Pipeline(1760,1680,channels_last=args.channels_last)
        out=args.output
        server=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM)
        server.bind(args.socket);os.chmod(args.socket,0o600);server.listen(1)
        conn,_=server.accept();conn.settimeout(1200)
        data,anc,flags,_=conn.recvmsg(1,socket.CMSG_SPACE(4));assert data==b'F' and not flags
        fds=array.array('i')
        for lev,kind,v in anc:
            if lev==socket.SOL_SOCKET and kind==socket.SCM_RIGHTS:fds.frombytes(v[:4])
        assert len(fds)==1
        file=conn.makefile('rb');meta=bridge.receive(file);h,w=meta['height'],meta['width']
        assert (h,w)==(1760,1680)
        assert bytes(meta['uuid']).hex()==str(t.cuda.get_device_properties(0).uuid).removeprefix('GPU-').replace('-','')
        external=bridge.ExternalArray(fds[0],meta);buffer=t.as_tensor(external,device='cuda')
        assert buffer.data_ptr()==external.pointer.value
        inputs=bridge.unpack(buffer,h,w)
        post=schedule.FrameWriteback(str(ROOT/'build/sm89/libwriteback.so'))
        write(out/'metadata.json',dict(model='scf-h1-on',source=pipeline.metadata,python=sys.executable,
              torch=t.__version__,gpu=t.cuda.get_device_name(),size=[h,w],pose='p00'))
        bridge.send(conn,{'ok':True});frame=0
        try:
            with (out/'worker.jsonl').open('x') as log:
                while (request:=bridge.receive(file)) is not None:
                    if frame==14:
                        write(out/'cameras.json',request['cameras'])
                        write(out/'input-hashes.json',{k:hashlib.sha256(v.cpu().contiguous().numpy().tobytes()).hexdigest() for k,v in inputs.items()})
                        quality=pipeline.parity(inputs,request['cameras']);write(out/'quality.json',quality)
                        assert quality['quality_guard_passed'], 'H1 quality gate failed'
                        # Same live inputs; timing-only comparison outside headline frames.
                        prepared=pipeline.prepare(inputs,request['cameras'],Meter())
                        candidate='staged_channels_last' if args.channels_last else 'staged_nchw'
                        times={'original':[],candidate:[]}
                        for i in range(28):
                            cases=[('original',True),(candidate,False)]
                            for label,original in cases if i%2==0 else cases[::-1]:
                                a=t.cuda.Event(enable_timing=True);b=t.cuda.Event(enable_timing=True)
                                a.record();y=pipeline.run(prepared,Meter(),original);b.record();b.synchronize()
                                if i>=8:times[label].append(a.elapsed_time(b))
                        write(out/'forward-comparison.json',dict(ms=times,mean_ms={k:sum(v)/len(v) for k,v in times.items()},
                             warmup=8,samples=20,scope='network forward only; identical prepared live input and H1 geometry'))
                        del prepared,y
                        prep_times={'pytorch':[],'native_h1':[]}
                        for i in range(12):
                            cases=[('pytorch',True),('native_h1',False)]
                            for label,original in cases if i%2==0 else cases[::-1]:
                                a=t.cuda.Event(enable_timing=True);b=t.cuda.Event(enable_timing=True)
                                a.record();prepared=pipeline.prepare(inputs,request['cameras'],Meter(),original)
                                b.record();b.synchronize()
                                if i>=4:prep_times[label].append(a.elapsed_time(b))
                                del prepared
                        write(out/'prepare-comparison.json',dict(ms=prep_times,mean_ms={k:sum(v)/len(v) for k,v in prep_times.items()},
                              warmup=4,samples=8,scope='online camera/visibility/geometry/exposure/pack; CUDA events outside headline frames'))
                    m=Meter(frame>=96,frame>=112)
                    ctx=t.profiler.profile(activities=[t.profiler.ProfilerActivity.CPU,t.profiler.ProfilerActivity.CUDA]) if frame>=112 else contextlib.nullcontext()
                    with ctx as prof:
                        events=[t.cuda.Event(enable_timing=True) for _ in range(4)]
                        start=time.perf_counter();events[0].record()
                        prepared=pipeline.prepare(inputs,request['cameras'],m);events[1].record()
                        y=pipeline.run(prepared,m);events[2].record()
                        result=m.run('post.inverse',pipeline.native.inverse,y[0],prepared[1])
                        m.run('post.checked_writeback',post.submit,result,inputs['color'],None)
                        events[3].record();events[3].synchronize();post.finish()
                        if frame==14:
                            assert t.equal(result,inputs['color']) and t.isfinite(result).all()
                            write(out/'output-check.json',dict(finite=True,writeback_exact=True))
                        row=dict(frame=frame,worker_wall_ms=(time.perf_counter()-start)*1000,
                             prepare_gpu_ms=events[0].elapsed_time(events[1]),network_gpu_ms=events[1].elapsed_time(events[2]),
                             inverse_write_gpu_ms=events[2].elapsed_time(events[3]),stages=m.values())
                    if frame>=112:prof.export_chrome_trace(str(out/f'trace-{frame}.json'))
                    bridge.send(conn,{'ok':True,'frame':request['frame']})
                    log.write(__import__('json').dumps(row,allow_nan=False)+'\n');log.flush();frame+=1
            assert frame==116
            write(out/'memory.json',dict(peak_allocated_gib=t.cuda.max_memory_allocated()/2**30,includes_quality_oracle=True))
        finally:
            conn.close();server.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--gpu',default='GPU-46fa602c-5e20-1bdb-5260-8d3c6bd76bad')
    p.add_argument('--socket',help=argparse.SUPPRESS)
    p.add_argument('--channels-last',action='store_true',help='Optional measured layout candidate; original NCHW is the default')
    a=p.parse_args()
    if a.socket:return worker(a)
    assert read(ROOT/'outputs/h1-acceptance/original-pytorch/quality.json')['complete'], 'Original PyTorch acceptance must pass first'
    assert read(ROOT/'outputs/h1-acceptance/training-smoke/training-smoke.json')['complete'], 'Training smoke must pass first'
    a.output=a.output.resolve();a.output.mkdir(parents=True,exist_ok=False)
    lock=(ROOT/'outputs/gpu-benchmark.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    audit=audit_deployment();write(a.output/'source-audit.json',audit)
    for _ in range(30):
        v=subprocess.check_output(['nvidia-smi','-i',a.gpu,'--query-gpu=utilization.gpu,memory.used','--format=csv,noheader,nounits'],text=True).strip().split(',')
        if int(v[0])<=5 and int(v[1])<=256:break
        time.sleep(1)
    else:raise RuntimeError('GPU busy; no external process was signaled')
    out=a.output/'kitchen-p00-scf-h1-on';out.mkdir()
    command,original,reuse=command_for('kitchen','scf-h1-on',out)
    files=[Path(__file__),REPO/'tools/rtx4090_h1_live.py',REPO/'research/stereo_oidn/stereo_oidn/inference_h1.py',REPO/'research/stereo_oidn/stereo_oidn/inference_geometry.py']
    hashes={str(f):sha(f) for f in files}
    write(a.output/'matrix.json',dict(scenes=['kitchen'],models=['scf-h1-on'],cases=[dict(scene='kitchen',model='scf-h1-on')],
          total=1,gpu_uuid=a.gpu,protocol=PROTOCOL,source_files=hashes,channels_last=a.channels_last))
    write(out/'command.json',dict(command=command,scene='kitchen',model='scf-h1-on',reuse=reuse,
          gpu_uuid=a.gpu,source_command=str(original),renderer_sha256=sha(ROOT/'build/renderer/tauray'),protocol=PROTOCOL))
    sock=ROOT/'tmp'/f'h1-live-{os.getpid()}.sock';children=[]
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=a.gpu,TAURAY_SCF_SOCKET=str(sock),TAURAY_FRAME_TIMING=str(out/'frame-timing.jsonl'))
    try:
        with (a.output/'gpu-telemetry.csv').open('w') as telemetry, (out/'worker.log').open('w') as log:
            monitor=subprocess.Popen(['nvidia-smi','--query-gpu=timestamp,index,uuid,utilization.gpu,memory.used,power.draw,clocks.sm,temperature.gpu','--format=csv','-l','2'],stdout=telemetry,stderr=subprocess.STDOUT);children.append(monitor)
            worker_command=[sys.executable,__file__,'--socket',str(sock),'--output',str(out)]+(['--channels-last'] if a.channels_last else [])
            child=subprocess.Popen(worker_command,cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT);children.append(child)
            for _ in range(1800):
                if sock.exists():break
                if child.poll() is not None:raise RuntimeError('H1 worker startup failed')
                time.sleep(.1)
            else:raise TimeoutError('H1 worker startup')
            with (out/'renderer.log').open('w') as rlog:
                renderer=subprocess.Popen(command,cwd=REPO,env=env,stdout=rlog,stderr=subprocess.STDOUT);children.append(renderer)
                if renderer.wait(timeout=1800):raise RuntimeError('H1 renderer failed')
            if child.wait(timeout=60):raise RuntimeError('H1 worker failed')
        assert len((out/'frame-timing.jsonl').read_text().splitlines())==116
        assert all(sha(f)==digest for f,digest in hashes.items()), 'Source changed during run'
        write(out/'complete.json',dict(complete=True,frames=116))
        write(a.output/'status.json',dict(complete=True,finished=True,total=1,cases=[dict(scene='kitchen',model='scf-h1-on',passed=True)]))
    except Exception as exc:
        write(out/'failed.json',dict(error=str(exc)))
        raise
    finally:
        for child in reversed(children):
            if child.poll() is None:
                child.terminate()
                try:child.wait(timeout=20)
                except subprocess.TimeoutExpired:child.kill();child.wait()
        sock.unlink(missing_ok=True)


if __name__=='__main__':
    main()
