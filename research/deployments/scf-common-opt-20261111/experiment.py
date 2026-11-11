"""Use the frozen live protocol with an explicit, independently switchable join."""
import importlib.util
from pathlib import Path
import os

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('common_opt_baseline', HERE.parent/'rtx4090-benchmark/experiment.py')
baseline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(baseline)
globals().update({k:v for k,v in vars(baseline).items() if not k.startswith('_')})
from scf_optimized.inference_join_opt import DecoderJoins

class Pipeline(baseline.Pipeline):
    def __init__(self,h,w,mode):
        super().__init__(h,w,mode)
        self.joins = DecoderJoins(self.ad)
        self.joins.enabled = os.environ.get('SCF_COMMON_OPT','1') == '1'
        self.metadata['common_optimization'] = dict(enabled=self.joins.enabled,change='layout-aware decoder joins',
            precision='unchanged FP16 operands, FP32 accumulation',module_sha256=sha(R/'research/stereo_oidn/stereo_oidn/inference_join_opt.py'))

    def parity(self,a,cameras,scene,pose):
        # Same live inputs and fixed native tile selection for both paths.
        prepared = self.prepare(a,cameras,Meter())
        enabled = self.joins.enabled
        self.joins.enabled = True
        self.joins.validate = True
        self.run(prepared,Meter())
        self.joins.validate = False
        times = {'baseline':[],'optimized':[]}
        for repeat in range(28):
            order = list(times) if repeat%2==0 else list(times)[::-1]
            for name in order:
                self.joins.enabled = name == 'optimized'
                begin=t.cuda.Event(enable_timing=True);end=t.cuda.Event(enable_timing=True)
                begin.record();value=self.run(prepared,Meter());end.record();end.synchronize()
                if repeat>=8:times[name].append(begin.elapsed_time(end))
        self.joins.enabled = enabled
        del value,prepared
        result = super().parity(a,cameras,scene,pose)
        result['decoder_joins'] = dict(exact_live_checks=self.joins.checked,paired_forward_ms=times,
            mean_ms={k:float(np.mean(v)) for k,v in times.items()},warmup=8,samples=20,
            scope='same prepared input, weights, geometry and tuned convolution tiles; alternating order; no profiler')
        return result
