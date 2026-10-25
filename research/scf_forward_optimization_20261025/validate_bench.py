from staged import *
import argparse,statistics,traceback,importlib.util
def metric(y,target,exp):
    spec=importlib.util.spec_from_file_location('quality_metrics',Path('/data2/syq/stereo-oidn-rt-comparison-20261021/quality.py'))
    q=importlib.util.module_from_spec(spec);spec.loader.exec_module(q)
    hdr=c.base.PUTransferFunction().inverse(y[0].float().clamp_min(0))/exp
    values=q.metrics(hdr,target)
    return {k:statistics.mean(v[k] for v in values) for k in ('hdr_rmse','psnr','ssim')}
def timed(fn,count=40,warm=10,stages=None):
    for _ in range(warm):y=fn()
    torch.cuda.synchronize();samples=[]
    for _ in range(count):
        a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True)
        start=time.perf_counter();a.record();y=fn();b.record();b.synchronize()
        r=dict(gpu_ms=a.elapsed_time(b),wall_ms=(time.perf_counter()-start)*1000)
        if stages:r.update({name:stages[i].elapsed_time(stages[i+1]) for i,name in enumerate(NAMES)})
        samples.append(r)
    return dict(mean={k:statistics.mean(v[k] for v in samples) for k in samples[0]},
                median={k:statistics.median(v[k] for v in samples) for k in samples[0]},
                p95={k:float(np.percentile([v[k] for v in samples],95)) for k in samples[0]},samples=samples)
@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--variant',default='baseline');parser.add_argument('--graph',action='store_true')
    parser.add_argument('--scene',default='kitchen');parser.add_argument('--pose',default='p00');parser.add_argument('--tag',default='final')
    a=parser.parse_args();setup();assert read(P/'training-paused.json')
    x,geo,exp,target,s=sample(a.scene,a.pose);net=model()
    for _ in range(8):
        with torch.autocast('cuda',dtype=torch.float16):reference=net(x,geo)
    refmetric=metric(reference,target,exp)
    config={'baseline':{},'gather':dict(packed_gather=True),'gather-fusion':dict(packed_gather=True,batched_fusion=True),
            'compiled':dict(packed_gather=True,batched_fusion=True,compile_parts=True),
            'channels-last':dict(packed_gather=True,batched_fusion=True,channels_last=True),
            'fused':dict(fused_return=True),
            'fused-compiled':dict(fused_return=True,batched_fusion=True,compile_parts=True)}[a.variant]
    if a.graph:config['cache_constants']=True
    adapter=Staged(net,**config)
    def fn(events=None):
        with torch.autocast('cuda',dtype=torch.float16):return adapter(x,geo,events)
    result=dict(variant=a.variant,graph=a.graph,config=config,sample=s['id'],checkpoint=str(CHECKPOINT),checkpoint_sha256=CHECKSUM,
                python=sys.executable,torch=torch.__version__,gpu=str(torch.cuda.get_device_properties(0)),stages=NAMES,
                source={str(p):sha(p) for p in (P/'staged.py',Path(__file__))})
    try:
        for _ in range(8):y=fn()
        m=metric(y,target,exp);result['reference_metrics']=refmetric;result['metrics']=m
        result['metric_deltas']={k:m[k]-refmetric[k] for k in m}
        result['pu_rmse']=float((y.float()-reference.float()).square().mean().sqrt())
        result['quality_pass']=abs(m['hdr_rmse']-refmetric['hdr_rmse'])<max(1e-5,refmetric['hdr_rmse']*.001) and abs(m['psnr']-refmetric['psnr'])<.01 and abs(m['ssim']-refmetric['ssim'])<.0001
        assert result['quality_pass'],result
        stage_events=[torch.cuda.Event(enable_timing=True,external=a.graph) for _ in range(len(NAMES)+1)]
        if a.graph:
            stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):y=fn()
            torch.cuda.current_stream().wait_stream(stream);torch.cuda.synchronize()
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):out=fn()
            result['total']=timed(graph.replay)
            instrumented=torch.cuda.CUDAGraph()
            with torch.cuda.graph(instrumented):out_staged=fn(stage_events)
            result['staged']=timed(instrumented.replay,stages=stage_events)
            graph.replay();torch.cuda.synchronize()
            result['graph_metrics']=metric(out,target,exp)
            assert all(abs(result['graph_metrics'][k]-m[k])<v for k,v in (('hdr_rmse',max(1e-5,m['hdr_rmse']*.001)),('psnr',.01),('ssim',.0001)))
            # Prove replay reads updated noisy pixels AND visibility, not cached output.
            saved_x=x.clone();saved_vis=geo.levels[4].visibility.clone()
            x.mul_(.98);geo.levels[4].visibility.mul_(.7)
            graph.replay();torch.cuda.synchronize();dynamic_graph=out.clone()
            dynamic_eager=fn()
            result['graph_dynamic_pu_rmse']=float((dynamic_graph.float()-dynamic_eager.float()).square().mean().sqrt())
            assert result['graph_dynamic_pu_rmse']<.001
            x.copy_(saved_x);geo.levels[4].visibility.copy_(saved_vis)
            result['graph_dynamic_inputs_pass']=True
        else:
            result['total']=timed(fn)
            result['staged']=timed(lambda:fn(stage_events),stages=stage_events)
        result['peak_allocated_gib']=torch.cuda.max_memory_allocated()/2**30
        result['complete']=True
    except Exception:
        result.update(complete=False,error=traceback.format_exc())
    write(P/'validation'/(a.tag+'-'+a.scene+'-'+a.pose+'-'+a.variant+('-graph' if a.graph else '')+'.json'),result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('total','staged')},indent=2),flush=True)
    if result.get('complete'):print('TIMING',result['total']['median'],result['staged']['median'],flush=True)
    else:raise RuntimeError(result['error'])
if __name__=='__main__':main()
