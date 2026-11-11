"""Resume PA/on epoch1980 into a new result directory; leave original untouched."""
import sys,importlib.util,time,fcntl
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from core import *
P=Path(__file__).resolve().parent
NAME='pa-on-recovery-20260923'

def main():
    lock=(ROOT/'pipeline.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    original=ROOT/'parallel-20260922'
    for rel,h in read(original/'approved.json')['files'].items():assert sha(ROOT/rel)==h,rel
    src=original/'single_train.py'
    spec=importlib.util.spec_from_file_location('single_train_recovery',src)
    module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
    module.check_source(True)
    old=ROOT/'results/pa-on';result=ROOT/'results'/NAME
    assert read(old/'status.json')['epoch']==1984
    assert not result.exists(),result
    state=old/'checkpoints/epoch-1980.training.pth'
    saved=torch.load(state,map_location='cpu',weights_only=True)
    assert saved['epoch']==1980 and len(saved['ranks'])==1
    assert sha(saved['checkpoint']['path'])==saved['checkpoint']['sha256']
    row=next(json.loads(s) for s in (old/'history.jsonl').read_text().splitlines() if json.loads(s)['epoch']==1980)
    cfg=read(original/'config/pa-on.json')
    cfg.update(name=NAME,output=str(result),gpu_uuid=os.environ['CUDA_VISIBLE_DEVICES'],
               resume_training_checkpoint=str(state),execution='single-GPU recovery of PA/on from epoch1980; original outputs retained')
    write(P/'config'/f'{NAME}.json',cfg)
    write(P/'approved.json',dict(complete=True,files={str(p.relative_to(ROOT)):sha(p) for p in [src,Path(__file__),P/'config'/f'{NAME}.json']}))
    result.mkdir();(result/'checkpoints').mkdir()
    write(result/'status.json',row)
    write(P/'launch.json',dict(unix=time.time(),command=sys.argv,python=sys.executable,
        gpu=os.environ['CUDA_VISIBLE_DEVICES'],original_status=read(old/'status.json'),resume=record(state),
        output=str(result),reason='original PA/on SIGKILL -9; user approved full-state recovery',
        original_1981_1984_preserved=True,test_results_not_used=True))
    module.P=P
    module.main(NAME)
    final=read(result/'status.json');assert final['stage']=='complete' and final['epoch']==2000
    write(P/'resolution.json',dict(complete=True,model='pa-on',result=str(result),status=final,
        final_checkpoint=record(final['checkpoint']),original_result=str(old)))

if __name__=='__main__':main()
