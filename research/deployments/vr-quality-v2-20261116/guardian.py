"""Persistent GPU supervisor, independent of the quality worker's lifetime."""
import fcntl, importlib.util, json, os, subprocess, sys, time, traceback
from pathlib import Path

HERE=Path(__file__).resolve().parent
OUT=Path('/ssd8/syq/vr-quality-v2-20261116')
QUEUE=Path('/ssd7/syq/stereo-oidn-migration/outputs/scf-h16-off-sequence-20261115')
PY='/ssd7/syq/stereo-oidn-migration/environment/rtx4090/bin/python'
GPU1='GPU-0d08d9a0-26aa-35c8-9ab3-3464a45a8633'
GPU0='GPU-46fa602c-5e20-1bdb-5260-8d3c6bd76bad'
spec=importlib.util.spec_from_file_location('approved_controller',QUEUE/'controller.py')
c=importlib.util.module_from_spec(spec);spec.loader.exec_module(c)

def alive(pid):
    try: return Path(f'/proc/{pid}/stat').read_text().split()[2]!='Z'
    except (OSError,IndexError): return False

def reserved():
    try:
        s=c.read(OUT/'supervisor.json')
        return s['quality_state'] in ('preparing','running') and alive(s['pid']) and not (OUT/'GPU_RELEASED').exists()
    except (OSError,KeyError,ValueError): return False

def wrap(preferred):
    # Keep all audited source files unchanged; only override device scheduling.
    original_read=c.read;original_idle=c.idle
    def read(p):
        value=original_read(p)
        if Path(p)==QUEUE/'plan.json':
            value['gpu_uuid']=[preferred,GPU0 if preferred==GPU1 else GPU1]
            value['gpu0_uuid']=value['gpu_uuid'][1]
        return value
    c.read=read
    c.idle=lambda cards,u: original_idle(cards,u) and not (u==GPU1 and reserved())
    original_watch=c.Watch
    class Watch(original_watch):
        def __init__(self,plan):
            super().__init__(plan)
            try:
                s=original_read(OUT/'supervisor.json')
                elapsed=s['continuous_idle_seconds'][plan['gpu0_uuid']]
                if time.time()-s['unix']<120 and elapsed>=plan['continuous_idle_seconds']:
                    self.since=time.monotonic()-elapsed
            except (OSError,KeyError,ValueError):pass
    c.Watch=Watch
    c.main()

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    lock=(OUT/'supervisor.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    owned=[QUEUE/'PAUSE',QUEUE/'h16-off/PAUSE_AFTER_EPOCH']
    marker_file=OUT/'owned-pause-markers.json'
    if not marker_file.exists():
        c.write(marker_file,{str(p):p.stat().st_mtime_ns for p in owned if p.exists()})
    markers=c.read(marker_file)
    quality=None;trainer=None;quality_state='preparing';train_state='awaiting_free_gpu'
    since={GPU0:None,GPU1:None};released=False
    while True:
        now=time.time();error=None
        if (OUT/'STOP_SUPERVISOR').exists(): break
        try: cards=c.snapshot()
        except Exception as ex: cards={};error=str(ex)
        if quality is None and quality_state=='preparing' and (OUT/'quality-request.json').exists():
            req=c.read(OUT/'quality-request.json')
            if c.idle(cards,GPU1):
                with (OUT/'quality.log').open('a') as log:
                    quality=subprocess.Popen(req['argv'],cwd=HERE,stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=GPU1))
                quality_state='running'
        if quality is not None and quality.poll() is not None and quality_state=='running':
            quality_state='complete' if quality.returncode==0 else 'failed'
            c.write(OUT/'quality-exit.json',dict(code=quality.returncode,unix=now))
        if trainer is not None and trainer.poll() is not None:
            state=c.read(QUEUE/'status.json')
            train_state='complete' if state['stage']=='complete' else 'stopped_needs_review'
            # Never clear a new user pause or repeatedly relaunch a failing trainer.
        for u in since:
            available=c.idle(cards,u) and not (u==GPU1 and quality_state in ('preparing','running') and not (OUT/'GPU_RELEASED').exists())
            since[u]=(since[u] or now) if available else None
        candidates=[u for u in (GPU1,GPU0) if since[u] is not None and now-since[u]>=600]
        hold_path=OUT/'training-hold.json'
        training_held=hold_path.exists() and c.read(hold_path).get('hold',False)
        if training_held:
            candidates=[]
            if trainer is None:train_state='paused_for_quality_priority'
        if trainer is None and candidates:
            if not released:
                if any(not Path(p).exists() or Path(p).stat().st_mtime_ns!=stamp for p,stamp in markers.items()):
                    train_state='pause_marker_changed_needs_review'
                else:
                    for p in markers:Path(p).unlink()
                    released=True
            if released:
                with (OUT/'training-supervisor.log').open('a') as log:
                    trainer=subprocess.Popen([PY,'-u',str(HERE/'guardian.py'),'--controller',candidates[0]],cwd=QUEUE,stdout=log,stderr=subprocess.STDOUT)
                train_state='controller_running'
        row=dict(pid=os.getpid(),unix=now,quality_state=quality_state,quality_pid=quality.pid if quality else None,
                 training_state=train_state,training_controller_pid=trainer.pid if trainer else None,
                 cards=cards,continuous_idle_seconds={u:0 if t is None else now-t for u,t in since.items()},
                 check_interval_seconds=60,idle_required_seconds=600,monitor_after_quality=True,training_held=training_held,error=error)
        c.write(OUT/'supervisor.json',row)
        with (OUT/'gpu-checks.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        time.sleep(60)

if __name__=='__main__':
    if len(sys.argv)>1:wrap(sys.argv[2])
    else:main()
