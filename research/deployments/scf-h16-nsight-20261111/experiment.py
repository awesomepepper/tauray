"""One-case H16 instrumentation; retain accepted inference and quality gates."""
import importlib.util
import os,statistics
from pathlib import Path
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('h16_common',HERE.parent/'scf-common-opt-20261111/experiment.py')
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
globals().update({k:v for k,v in vars(base).items() if not k.startswith('_') and k not in ('HERE','spec','base')})

class Pipeline(base.Pipeline):
    def __init__(self,h,w,mode):
        super().__init__(h,w,mode)
        self.h16_candidate=os.environ.get('SCF_H16_OPT','0')=='1'
        if self.h16_candidate:
            from scf_optimized.inference_h16_layout_opt import H16Layouts
            from scf_optimized.inference_h16_tail_opt import H16TailBackend
            self.layouts=H16Layouts(self.ad);self.tail_backend=H16TailBackend(self.ad)
            self.metadata['h16_optimization']=dict(layout='NHWC pool1/2/3, NCHW pool4',tail='cuDNN 64->32, 32->8, fused half-bias/RGB layout',
                sources={str(p):sha(p) for p in [R/'research/stereo_oidn/stereo_oidn/inference_h16_layout_opt.py',R/'research/stereo_oidn/stereo_oidn/inference_h16_tail_opt.py']})

    def parity(self,a,cameras,scene,pose):
        snapshot=P/'outputs/scf-h16-nsight-20261111/live-input.pt'
        if not snapshot.exists():
            tensors={k:dict(value=v.cpu().contiguous(),stride=v.stride()) for k,v in a.items()}
            t.save(dict(inputs=tensors,cameras=cameras,scene=scene,pose=pose),snapshot)
        result=super().parity(a,cameras,scene,pose)
        if self.h16_candidate:
            prepared=self.prepare(a,cameras,Meter())
            self.layouts.enabled=False;self.tail_backend.enabled=False
            encoder_ref=self.ad.encode(prepared[0]);ref=self.run(prepared,Meter())
            self.layouts.enabled=True;self.tail_backend.enabled=True
            encoder_new=self.ad.encode(prepared[0]);candidate=self.run(prepared,Meter())
            checks={k:t.equal(v,encoder_new[k]) for k,v in encoder_ref.items()}
            assert all(checks.values()),checks
            delta=candidate.float()-ref.float()
            change=dict(rmse=float(delta.square().mean().sqrt()),max_abs=float(delta.abs().max()))
            assert change['rmse']<1e-4 and change['max_abs']<=.002,change
            samples={'baseline':[],'optimized':[]}
            for i in range(28):
                for name in (list(samples) if i%2==0 else list(samples)[::-1]):
                    self.layouts.enabled=self.tail_backend.enabled=name=='optimized'
                    begin=t.cuda.Event(enable_timing=True);end=t.cuda.Event(enable_timing=True)
                    begin.record();value=self.run(prepared,Meter());end.record();end.synchronize()
                    if i>=8:samples[name].append(begin.elapsed_time(end))
            self.layouts.enabled=self.tail_backend.enabled=True
            result['h16_candidate']=dict(bias_layout_exact=self.tail_backend.bias_layout_checked,encoder_exact=checks,output_delta=change,samples_ms=samples,
                mean_ms={k:statistics.mean(v) for k,v in samples.items()},warmup=8,samples=20)
        return result
