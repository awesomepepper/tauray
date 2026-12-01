"""One kitchen case using the original 116-frame H1 acceptance worker."""
from pathlib import Path
import sys,hashlib
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[2]/'tools'))
import benchmark_rtx4090_h1 as runner
if '--socket' in sys.argv:
    from experiment import Pipeline
    import rtx4090_h1_live as base
    base.Pipeline=Pipeline
runner.__file__=str(Path(__file__).resolve())
if __name__=='__main__':
    paths=[HERE/'experiment.py',HERE.parents[2]/'research/stereo_oidn/stereo_oidn/inference_h1_native.py']
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    before={p:sha(p) for p in paths}
    runner.main()
    assert all(sha(p)==v for p,v in before.items()),'Candidate source changed during run'
