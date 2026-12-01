"""Small diagnostic: actual trunk output layout, synthetic coherent gather grid.

This is an isolated kernel test, not a live-scene quality/performance result.
"""
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import statistics

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
spec=importlib.util.spec_from_file_location('routing_probe_baseline',HERE.parent/'rtx4090-benchmark/experiment.py')
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
t=base.t

@t.inference_mode()
def main():
    lock=(ROOT/'outputs/gpu-benchmark.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    base.setup();t.manual_seed(20261111)
    pipe=base.Pipeline(1760,1680,'optimized');ad=pipe.ad;s=ad.scale
    h,w=1760//s,1680//s;oh,ow=h,2704//s
    x=t.rand(1,ad.source_channels,oh,ow,device='cuda',dtype=t.float16)
    with t.autocast('cuda',dtype=t.float16):center=ad.trunk(x)
    t.cuda.synchronize()
    coverage=t.ones(1,1,oh,ow,device='cuda',dtype=t.float16)
    yy,xx=t.meshgrid(t.arange(h,device='cuda'),t.arange(w,device='cuda'),indexing='ij')
    grid=t.stack(((xx.float()+512/s+.5)*2/ow-1,(yy.float()+.5)*2/oh-1),-1)[None,None].expand(1,2,h,w,2).contiguous()
    valid=t.ones(1,2,1,h,w,device='cuda',dtype=t.float32)
    centers={'actual':center,'nchw':center.contiguous(),'nhwc':center.contiguous(memory_format=t.channels_last)}
    routing=ad.routing
    def run(name):
        routing.gather_mode=0 if name=='mode0_actual' else 1
        c=center.contiguous() if name=='copy_to_nchw_then_gather' else centers.get(name,center)
        return routing.gather(c,coverage,grid,valid,t.float16)
    names=[*centers,'mode0_actual','copy_to_nchw_then_gather']
    reference=run('actual');exact={name:bool(t.equal(reference,run(name))) for name in names}
    assert all(exact.values()),exact
    times={name:[] for name in names}
    for i in range(28):
        for name in (names if i%2==0 else names[::-1]):
            a=t.cuda.Event(enable_timing=True);b=t.cuda.Event(enable_timing=True)
            a.record();out=run(name);b.record();b.synchronize()
            if i>=8:times[name].append(a.elapsed_time(b))
    result=dict(model=base.MODEL,scope='actual trained trunk on synthetic features; coherent synthetic grid; isolated gather',
        center_shape=list(center.shape),actual_center_stride=list(center.stride()),
        center_mib=center.numel()*center.element_size()/2**20,output_elements=reference.numel(),
        exact=exact,mean_ms={k:statistics.mean(v) for k,v in times.items()},samples_ms=times)
    path=ROOT/'outputs/scf-common-opt-20261111'/('routing-layout-'+base.MODEL+'.json')
    path.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='samples_ms'},indent=2),flush=True)

if __name__=='__main__':main()
