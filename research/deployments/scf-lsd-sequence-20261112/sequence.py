"""Persistent local training queue. Stop on pause/failure; never skip a model.

All four stages require epoch 2000 and final evaluation before advancing.
Restarting this controller resumes the first unfinished stage from full state.
"""
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parent
ACTIVE=None
STOP=False


def read(path):return json.loads(Path(path).read_text())


def write(path,value):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def status(stage,**kw):
    write(ROOT/'status.json',dict(stage=stage,pid=os.getpid(),active=str(ACTIVE) if ACTIVE else None,
          time_shanghai=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),**kw))


def request_pause(*_):
    global STOP
    STOP=True;(ROOT/'PAUSE').touch()
    if ACTIVE is not None:(ACTIVE/'PAUSE_AFTER_EPOCH').touch()


def controller_audit():
    for path,digest in read(ROOT/'execution-sources.json').items():assert sha(path)==digest,path


def gpu_processes(uuids):
    rows=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
    return [r for r in rows.splitlines() if any(u in r for u in uuids)]


def run_command(command,run,env,label):
    log=run/'logs'/f'{label}.log'
    status(label,command=command,log=str(log))
    with log.open('a') as f:
        f.write('\nSTART '+datetime.datetime.now(datetime.timezone.utc).isoformat()+' '+repr(command)+'\n');f.flush()
        process=subprocess.Popen(command,cwd=run,env=env,stdout=f,stderr=subprocess.STDOUT)
        while process.poll() is None:
            if (ROOT/'PAUSE').exists():request_pause()
            status(label,command=command,log=str(log),child_pid=process.pid,pause_requested=STOP)
            time.sleep(5)
    if process.returncode:raise RuntimeError(f'{label} exited {process.returncode}; see {log}')


def complete_training(run,stage):
    path=run/'results/status.json'
    if not path.exists():return False
    s=read(path)
    if s['epoch']!=stage['epochs'] or s['stage']!='complete':return False
    assert s['world_size']==2 and s['global_pair_batch']==8 and len(s['ranks'])==2
    assert len({r['model_sha256'] for r in s['ranks']})==1
    assert sha(s['checkpoint'])==s['checkpoint_sha256']
    return True


def main():
    global ACTIVE
    lease=(ROOT/'controller.lock').open('a');fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
    gpu_lease=(ROOT.parent/'scf-lsd-gpu0-gpu1.lock').open('a');fcntl.flock(gpu_lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
    signal.signal(signal.SIGTERM,request_pause);signal.signal(signal.SIGINT,request_pause)
    controller_audit();plan=read(ROOT/'plan.json')
    done=[]
    for stage in plan['stages']:
        ACTIVE=Path(stage['run'])
        if STOP or (ROOT/'PAUSE').exists() or (ACTIVE/'PAUSE_AFTER_EPOCH').exists():
            status('paused',completed=done);return
        controller_audit()
        cfg=read(ACTIVE/'config.json');gate=read(ACTIVE/'audits/approved.json')
        assert cfg['reuse']==stage['reuse'] and cfg['source_scale']==stage['scale'] and cfg['epochs']==stage['epochs']
        assert gate['complete'] and gate['world_size']==2
        assert sha(ACTIVE/'audits/sources.json')==gate['sources']['sha256']
        for path,digest in read(ACTIVE/'audits/sources.json')['files'].items():assert sha(path)==digest,path
        env=os.environ.copy();env.update(H1_LSD_RUN=str(ACTIVE),CUDA_VISIBLE_DEVICES=','.join(plan['gpu_uuid']),
              TMPDIR=stage['tmp_dir'],XDG_CACHE_HOME=str(ACTIVE/'cache'),
              TRITON_CACHE_DIR=str(ACTIVE/'cache/triton'),CUDA_CACHE_PATH=str(ACTIVE/'cache/cuda'),
              TORCHINDUCTOR_CACHE_DIR=str(ACTIVE/'cache/inductor'),TORCH_EXTENSIONS_DIR=str(ACTIVE/'cache/extensions'))
        assert len(env['TMPDIR'])<65 and Path(env['TMPDIR']).is_dir(), 'Short TMPDIR required for multiprocessing Unix sockets'
        while True:
            foreign=gpu_processes(plan['gpu_uuid'])
            if not foreign:break
            if STOP or (ROOT/'PAUSE').exists():status('paused',completed=done);return
            status('waiting_for_gpus',foreign_processes=foreign,completed=done);time.sleep(15)
        if not complete_training(ACTIVE,stage):
            # New stages re-check their immutable data before starting days later.
            if stage['audit_data_on_entry']:
                run_command([sys.executable,'-u','audit_data.py'],ACTIVE,env,'entry-data-audit')
            if STOP or (ROOT/'PAUSE').exists():status('paused',completed=done);return
            cmd=[sys.executable,'-m','torch.distributed.run','--standalone','--nproc_per_node=2','train.py']
            if stage['allow_world_size_change']:cmd+=['--allow-world-size-change']
            run_command(cmd,ACTIVE,env,'train-dual')
            if not complete_training(ACTIVE,stage):
                status('paused',completed=done,reason='Training stopped before epoch 2000; downstream stages held');return
        if STOP or (ROOT/'PAUSE').exists():status('paused',completed=done);return
        evaluation=ACTIVE/'evaluation/epoch-2000/summary.json'
        if not evaluation.exists():
            run_command([sys.executable,'-u','evaluate.py'],ACTIVE,env,'evaluate')
        ev=read(evaluation);assert ev['complete'] and set(ev['results'])=={'kitchen','oldnoise','newnoise','newpose'}
        s=read(ACTIVE/'results/status.json')
        assert ev['protocol']['checkpoint']['sha256']==s['checkpoint_sha256']
        done.append(stage['name'])
        write(ROOT/'completed.json',dict(completed=done,last_checkpoint=s['checkpoint'],unix=time.time()))
        if STOP or (ROOT/'PAUSE').exists() or (ROOT/'STOP_AFTER_CURRENT').exists():
            status('paused',completed=done);return
    ACTIVE=None;status('complete',completed=done)


if __name__=='__main__':
    try:main()
    except BlockingIOError:
        sys.exit('A controller already holds the queue/GPU lease; existing status left intact.')
    except Exception:
        error=traceback.format_exc();status('failed',error=error);print(error,file=sys.stderr,flush=True);raise
