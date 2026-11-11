"""Wait for the approved PA recovery and off evaluation, then evaluate on once."""
import sys,time,subprocess,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from core import *
OUT=Path(__file__).resolve().parent

def main():
    start=time.time()
    while True:
        off=OUT/'off/summary.json';pa=ROOT/'recovery-20260923/resolution.json'
        if off.exists() and pa.exists():
            assert read(off)['complete'] and read(pa)['complete'];break
        assert time.time()-start<5400,'PA recovery/off evaluation not finished within 90 minutes; inspect logs'
        write(OUT/'status.json',dict(stage='waiting-for-pa-final-and-off-test',unix=time.time(),off_complete=off.exists(),pa_complete=pa.exists()))
        time.sleep(10)
    write(OUT/'status.json',dict(stage='testing-on',unix=time.time()))
    command=[sys.executable,'-B','-u',str(OUT/'evaluate.py'),'on']
    write(OUT/'on-command.json',dict(command=command,gpu=os.environ['CUDA_VISIBLE_DEVICES'],python=sys.executable))
    with (ROOT/'logs/kitchen-test-on-20260923.log').open('x') as log:
        subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
    summaries={mode:read(OUT/mode/'summary.json') for mode in ['off','on']}
    assert all(s['complete'] and not s['missing'] for s in summaries.values())
    write(OUT/'summary.json',dict(complete=True,summaries=summaries,unix=time.time()))
    write(OUT/'status.json',dict(stage='complete',unix=time.time()))

if __name__=='__main__':
    try:main()
    except BaseException as e:
        write(OUT/'status.json',dict(stage='failed',error=repr(e),traceback=traceback.format_exc(),unix=time.time()));raise
