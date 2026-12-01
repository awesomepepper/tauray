"""Check a real stereo frame before the unattended full-quality queue."""
import torch
import evaluate as e
from common import *

e.PILOT=[30]
with torch.inference_mode():s=e.calculate('static',92160,True)
assert s['numerical_complete'] and s['frames']==[30]
for name in MODELS:
    for kind in e.REFS:
        a=s['models'][name][kind]['combined']
        assert a['bce_asinh']>=0 and 0<=a['nbi_asinh']<=2.00001
        # Nonempty shared masks are required; coverage is reported, not inflated
        # by dropping the agreed geometry checks to meet an arbitrary percentage.
        assert -1<=a['rho_asinh']<=1 and 0<a['valid_fraction']<=1
write(OUT/'real-frame-validation.json',dict(passed=True,reference_accepted_for_this_frame=s['reference_acceptance']['passed'],mean_metrics={n:s['models'][n]['mean']['combined'] for n in MODELS},failures=s['reference_acceptance']['failures']))
assert read(OUT/'video-validation.json')['passed']
print('Real stereo frame and video adapter preflight passed',flush=True)
