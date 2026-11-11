"""Small H4 ablation on the existing live protocol, after accepted decoder joins."""
import importlib.util
from pathlib import Path
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('h4_layout_baseline',HERE.parent/'rtx4090-benchmark/experiment.py')
baseline=importlib.util.module_from_spec(spec);spec.loader.exec_module(baseline)
globals().update({k:v for k,v in vars(baseline).items() if not k.startswith('_')})
from scf_optimized.inference_join_opt import DecoderJoins
from scf_optimized.inference_h4_layout_opt import H4Layout,central_join,gather_nhwc


class Pipeline(baseline.Pipeline):
    def __init__(self,h,w,mode):
        super().__init__(h,w,mode)
        self.joins=DecoderJoins(self.ad)
        self.layout=H4Layout(self.ad)
        self.metadata['h4_layout_optimization']=dict(central=True,gather=True,
            reference='accepted decoder-join optimization; identical convolution library/tiles',
            precision='FP16 operands and outputs; unchanged FP32 arithmetic, no FMA contraction',
            source_sha256={name:sha(R/'research/stereo_oidn/stereo_oidn'/name) for name in ['inference_join_opt.py','inference_h4_layout_opt.py']})

    def parity(self,a,cameras,scene,pose):
        prepared=self.prepare(a,cameras,Meter())
        layout=self.layout;captured=[]
        join=self.ad.blocks.join;gather=self.ad.routing.gather
        def capture_join(*args):captured.append(('join',args));return join(*args)
        def capture_gather(*args):captured.append(('gather',args));return gather(*args)
        self.ad.blocks.join=capture_join;self.ad.routing.gather=capture_gather
        layout.validate=True
        try:self.run(prepared,Meter())
        finally:
            self.ad.blocks.join=join;self.ad.routing.gather=gather;layout.validate=False
        stage_times=[]
        for stage,args in captured:
            funcs={'reference':layout.original_join if stage=='join' else layout.original_gather,
                   'optimized':central_join if stage=='join' else gather_nhwc}
            times={name:[] for name in funcs}
            for i in range(28):
                for name in (list(funcs) if i%2==0 else list(funcs)[::-1]):
                    start=t.cuda.Event(enable_timing=True);end=t.cuda.Event(enable_timing=True)
                    start.record();v=funcs[name](*args);end.record();end.synchronize()
                    if i>=8:times[name].append(start.elapsed_time(end))
            stage_times.append(dict(stage=stage,input_shape=list(args[0].shape),mean_ms={k:float(np.mean(v)) for k,v in times.items()},samples_ms=times))
        captured.clear();del args,v
        variants={'reference':(False,False),'central_only':(True,False),'gather_only':(False,True),'both':(True,True)}
        times={name:[] for name in variants}
        for repeat in range(28):
            for name in (list(variants) if repeat%2==0 else list(variants)[::-1]):
                layout.central_enabled,layout.gather_enabled=variants[name]
                start=t.cuda.Event(enable_timing=True);end=t.cuda.Event(enable_timing=True)
                start.record();value=self.run(prepared,Meter());end.record();end.synchronize()
                if repeat>=8:times[name].append(start.elapsed_time(end))
        layout.central_enabled=layout.gather_enabled=True
        del prepared,value
        result=super().parity(a,cameras,scene,pose)
        result['h4_layout']=dict(exact_live_checks=layout.checked,isolated_stages=stage_times,
            paired_forward_ms=times,mean_ms={k:float(np.mean(v)) for k,v in times.items()},warmup=8,samples=20,
            scope='same live prepared input, weights, geometry and tuned convolution tiles; alternating variant order; no profiler')
        return result
