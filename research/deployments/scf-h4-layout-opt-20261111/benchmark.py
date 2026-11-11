"""Representative H4 kitchen checks only; no default full matrix."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[2]/'tools'))
import benchmark_rtx4090_live as runner
runner.BENCH=HERE
if __name__=='__main__':
    options={v.split('=',1)[0] for v in sys.argv[1:]}
    if '--models' not in options:sys.argv+=['--models','scf-h4-on','scf-h4-local-direct-on','scf-h4-local-residual-on']
    if '--scenes' not in options:sys.argv+=['--scenes','kitchen']
    runner.main()
