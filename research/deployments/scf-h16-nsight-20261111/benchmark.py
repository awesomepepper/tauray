from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[2]/'tools'))
import benchmark_rtx4090_live as runner
runner.BENCH=HERE
if __name__=='__main__':
    if '--models' not in sys.argv:sys.argv+=['--models','scf-h16-on']
    if '--scenes' not in sys.argv:sys.argv+=['--scenes','kitchen']
    runner.main()
