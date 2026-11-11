"""Small candidate test by default; full matrix only at final acceptance."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[2]/'tools'))
import benchmark_rtx4090_live as runner
runner.BENCH=HERE
MODELS=['scf-h4-on','scf-h4-local-direct-on','scf-h4-local-residual-on','scf-h8-on',
        'scf-h8-local-direct-on','scf-h16-on','scf-h16-local-direct-on']
def configure(args):
    args=list(args)
    full='--full-matrix' in args
    if full:args.remove('--full-matrix')
    options={v.split('=',1)[0] for v in args}
    if '--models' not in options:
        args+=['--models',*(MODELS if full else ['scf-h4-on','scf-h8-on','scf-h16-on'])]
    if not full and '--scenes' not in options:args+=['--scenes','kitchen']
    return args
if __name__=='__main__':
    sys.argv[1:]=configure(sys.argv[1:])
    runner.main()
