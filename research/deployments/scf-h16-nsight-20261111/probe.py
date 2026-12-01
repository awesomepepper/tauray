"""Replay one verified live H16 input, with unchanged layouts and tile choices."""
import argparse,fcntl,json,hashlib,statistics,contextlib,os
from pathlib import Path
import torch as t
import experiment as e
ROOT=e.P;OUT=ROOT/'outputs/scf-h16-nsight-20261111'

def layout(x):
    if isinstance(x,t.Tensor):return dict(shape=list(x.shape),stride=list(x.stride()),dtype=str(x.dtype),bytes=x.numel()*x.element_size(),channels_last=x.ndim==4 and x.is_contiguous(memory_format=t.channels_last))
    if isinstance(x,dict):return {k:layout(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):return [layout(v) for v in x]
    return str(x)

class Meter(e.Meter):
    def run(self,name,fn,*args):
        with t.cuda.nvtx.range(name):return fn(*args)

@t.inference_mode()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--profile',action='store_true');a=ap.parse_args()
    lock=(ROOT/'outputs/gpu-benchmark.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    e.setup();data=t.load(OUT/'live-input.pt',map_location='cpu',weights_only=True)
    inputs={}
    for k,v in data['inputs'].items():
        inputs[k]=t.empty_strided(v['value'].shape,v['stride'],device='cuda',dtype=v['value'].dtype).copy_(v['value'])
    case=OUT/'baseline/kitchen-p00-scf-h16-on'
    hashes={k:hashlib.sha256(v['value'].numpy().tobytes()).hexdigest() for k,v in data['inputs'].items()}
    assert hashes==json.loads((case/'input-hashes.json').read_text())
    pipe=e.Pipeline(1760,1680,'optimized')
    tune=json.loads((case/'convolution-tuning.json').read_text());choices={tuple(v['shape']):v['selected_tile'] for v in tune['shapes']}
    native=pipe.ad.native;original=native.conv;records={};enabled=[False]
    def conv(x,w,b,relu=True,tile=1):
        shape=(x.shape[0],x.shape[1],x.shape[2],x.shape[3],w.shape[0]);tile=choices.get(shape,tile)
        name='conv:'+','.join(map(str,shape))+':tile'+str(tile)
        if enabled[0]:records.setdefault(name,dict(x=layout(x),w=layout(w),bias=layout(b),tile=tile,flops=2*x.shape[0]*x.shape[2]*x.shape[3]*w.shape[0]*x.shape[1]*9))
        with t.cuda.nvtx.range(name):return original(x,w,b,relu,tile)
    native.conv=conv
    oldencode=pipe.ad.encode
    def encode(x):
        out=oldencode(x)
        if enabled[0]:records['encoder_outputs']=layout(out)
        return out
    pipe.ad.encode=encode
    oldjoin=pipe.joins.join
    def join(x,y,pad=0):
        name=f'join:{x.shape[1]}+{y.shape[1]}+{pad}@{y.shape[-2]}x{y.shape[-1]}'
        if enabled[0]:records[name]=dict(x=layout(x),y=layout(y))
        with t.cuda.nvtx.range(name):return oldjoin(x,y,pad)
    pipe.joins.join=join
    dst=t.empty_strided(inputs['color'].shape,inputs['color'].stride(),device='cuda',dtype=t.float32)
    post=e.schedule.FrameWriteback(ROOT/'build/sm89/libwriteback.so')
    def run(profile=False):
        m=Meter(profile=profile) if profile else e.Meter()
        p=pipe.prepare(inputs,data['cameras'],m);y=pipe.run(p,m)
        z=m.run('post.inverse',native.inverse,y[0],p[1]);m.run('post.checked_writeback',post.submit,z,dst,getattr(pipe.p,'camera_info',None))
        t.cuda.synchronize();post.finish()
    for _ in range(8):run()
    timings=[]
    for _ in range(20):
        begin=t.cuda.Event(enable_timing=True);end=t.cuda.Event(enable_timing=True)
        begin.record();run();end.record();end.synchronize();timings.append(begin.elapsed_time(end))
    if a.profile:
        enabled[0]=True
        original_scope=t.profiler.record_function;t.profiler.record_function=t.cuda.nvtx.range
        try:
            t.cuda.cudart().cudaProfilerStart()
            for i in range(3):
                with t.cuda.nvtx.range(f'replay_frame_{i}'):run(True)
            t.cuda.cudart().cudaProfilerStop()
        finally:t.profiler.record_function=original_scope
    (OUT/('replay-layouts-'+os.environ['H16_PROFILE_TAG']+'.json' if 'H16_PROFILE_TAG' in os.environ else 'replay-layouts-optimized.json' if os.environ.get('SCF_H16_OPT')=='1' else 'replay-layouts.json')).write_text(json.dumps(dict(inputs=layout(inputs),records=records,choices=tune,ms=timings,mean_ms=statistics.mean(timings),scope='live snapshot replay; no renderer; includes completion sync; profiling runs separate'),indent=2)+'\n')
    print('replay mean ms',statistics.mean(timings),flush=True)
if __name__=='__main__':main()
