"""User-authorized two-GPU final tests after all six epoch2000 checkpoints exist."""
import sys,subprocess,time,importlib.util,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from core import *
OUT=Path(__file__).resolve().parent
GPUS={'off':'GPU-e2d175d1-1274-a896-ab0d-9d3323a1ade6','on':'GPU-17b043b5-1d91-1224-f151-ae4faeffe4fc'}

def worker(mode):
    source=ROOT/'evaluation-20260923/evaluate.py'
    spec=importlib.util.spec_from_file_location('final_evaluator',source)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    module.OUT=OUT
    module.main(mode)

def main():
    assert not (OUT/'launch.json').exists(),'Do not overwrite an existing evaluation'
    finals={}
    resolution=read(ROOT/'recovery-20260923/resolution.json');assert resolution['complete']
    for mode in ['off','on']:
        for kind in ['mono-ft','pa','c']:
            name=f'{kind}-{mode}'
            result=Path(resolution['result']) if name=='pa-on' else ROOT/'results'/name
            status=read(result/'status.json');assert status['stage']=='complete' and status['epoch']==2000,name
            finals[name]=dict(status=status,checkpoint=record(status['checkpoint']))
    commands={mode:[sys.executable,'-B','-u',str(Path(__file__)),'--worker',mode] for mode in GPUS}
    write(OUT/'launch.json',dict(unix=time.time(),python=sys.executable,gpus=GPUS,commands=commands,finals=finals,
        code=record(__file__),evaluator=record(ROOT/'evaluation-20260923/evaluate.py'),
        prior_partial_test_preserved=str(ROOT/'evaluation-20260923/off'),
        test_policy='all six final epoch2000; kitchen only; 32 stereo pairs per reuse; no checkpoint selection'))
    jobs={};logs={}
    try:
        for mode in GPUS:
            env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=GPUS[mode]
            logs[mode]=(OUT/f'{mode}.log').open('x')
            jobs[mode]=subprocess.Popen(commands[mode],env=env,stdout=logs[mode],stderr=subprocess.STDOUT)
        while True:
            state={mode:dict(pid=p.pid,exit_code=p.poll(),gpu_uuid=GPUS[mode]) for mode,p in jobs.items()}
            write(OUT/'status.json',dict(stage='testing',unix=time.time(),jobs=state))
            if all(p.poll() is not None for p in jobs.values()):break
            time.sleep(10)
        assert all(p.returncode==0 for p in jobs.values()),state
        results={mode:read(OUT/mode/'summary.json') for mode in GPUS}
        assert all(r['complete'] and not r['missing'] for r in results.values())
        assert all(v['pairs']==32 and v['eye_images']==64 for r in results.values() for v in r['results'].values())
        write(OUT/'summary.json',dict(complete=True,unix=time.time(),summaries=results))
        write(OUT/'status.json',dict(stage='complete',unix=time.time(),jobs=state))
    finally:
        for f in logs.values():f.close()

if __name__=='__main__':
    if len(sys.argv)>1:worker(sys.argv[2])
    else:
        try:main()
        except BaseException as e:
            write(OUT/'status.json',dict(stage='failed',error=repr(e),traceback=traceback.format_exc(),unix=time.time()));raise
