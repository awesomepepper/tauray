"""H1 native candidate with the original live geometry and quality oracle."""
import importlib
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[2]/'tools'))
import rtx4090_h1_live as base
from rtx4090_h1_live import t,Meter,sha,ROOT,REPO
native_h1=importlib.import_module('h1_optimized.inference_h1_native')


class Pipeline(base.Pipeline):
    def __init__(self,h,w,*,channels_last=False):
        assert not channels_last,'Use this candidate with its own fixed layout policy'
        super().__init__(h,w,channels_last=False)
        self.reference_ad=self.ad
        self.ad=native_h1.H1Native(self.net,self.pu,native_library=ROOT/'build/sm89/native.so',routing_library=ROOT/'build/sm89/librouting.so')
        self.metadata.update(network='native H1 splat, compiled symmetric fusion, central joins, fused central-upsample gather, batched native tail',
            channels_last='native per-stage layouts',original_weights_unchanged=True,
            candidate_sources={str(p):sha(p) for p in [Path(__file__),REPO/'research/stereo_oidn/stereo_oidn/inference_h1_native.py']})

    def parity(self,a,cameras):
        # Original full-resolution geometry, input and image-quality gates.
        return super().parity(a,cameras)
