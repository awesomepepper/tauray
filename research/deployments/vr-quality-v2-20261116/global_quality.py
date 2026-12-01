"""Run all unfinished seven-scene quality workflows against one GPU dispatcher."""
import contextlib
import os
import fcntl
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
import traceback
from common import HERE, KITCHEN, PY, REPO, read, write
from gpu_dispatch import ROOT, live_records
from reference_pool import CARDS, QUEUE, SCENES, approved_batch, assist, lock, slot, verify, YieldDevice, plan_directory, scene_location
from scene_queue import NAME, accepted, compact, joined_report

def output_for(scene):
    marker=QUEUE/'locations'/f'{scene}.json'
    if marker.exists():return Path(read(marker)['output'])
    roots=[Path(s) for s in ('/ssd3','/ssd8','/ssd9') if os.path.ismount(s) and os.access(s,os.W_OK)]
    # Account for growing scenes when assigning the remaining directories.
    def headroom(root):
        concurrent=sum(root in p.parents and not (p/'summary.json').exists()
                       for f in (QUEUE/'locations').glob('*.json') for p in [Path(read(f)['output'])])
        return shutil.disk_usage(root).free/2**30-40*concurrent
    root=max(roots,key=headroom)
    dest=root/'syq'/NAME/'scenes'/scene
    dest.mkdir(parents=True,exist_ok=True)
    write(marker,dict(output=str(dest)))
    return dest

def spawn(out,archive=False):
    plan=read(plan_directory(out.name)/'protocol.json')
    env=dict(os.environ,VR_GLOBAL_DISPATCH='1',VR_QUALITY_SCENE=out.name,
             VR_QUALITY_OUTPUT=str(out),VR_QUALITY_FOCUS=str(plan['geometry']['zero_disparity_distance_world']))
    for key in ('VR_QUALITY_LOOKAHEAD','VR_QUALITY_STATIC_ONLY','VR_ADAPTIVE_TAG','VR_REFERENCE_VIEW',
                'VR_EVAL_FRAMES','VR_VIDEO_MODEL','VR_VIDEO_EYE','VR_JOB_KIND'):
        env.pop(key,None)
    cmd=[PY,'-u',str(HERE/'global_quality.py'),'--compact',str(out)] if archive else [PY,'-u',str(HERE/'scene_quality.py')]
    with (out/('global-archive.log' if archive else 'global-quality.log')).open('a') as log:
        return subprocess.Popen(cmd,cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT)

def help_when_free(card,paths,stop):
    while not stop.is_set():
        try:
            if not live_records(ROOT/'waiting'):
                for out in paths.values():
                    if (out/'references-accepted.json').exists() or (out/'summary.json').exists():continue
                    if approved_batch(card,out) or assist(card,out):break
                else:stop.wait(2)
            else:stop.wait(1)
        except YieldDevice:
            stop.wait(1)
        except Exception:
            traceback.print_exc()
            stop.wait(5)

def run():
    if (QUEUE/'complete.json').exists():return
    from storage_monitor import ensure_running
    ensure_running()
    paths={scene:output_for(scene) for scene in SCENES}
    running={};archives={};retry={};completed=set()
    stop=threading.Event()
    threads=[threading.Thread(target=help_when_free,args=(card,paths,stop),daemon=True) for card in CARDS]
    for thread in threads:thread.start()
    while True:
        for registry,kind in ((running,'validation_or_metrics'),(archives,'archive')):
            for scene,child in list(registry.items()):
                code=child.poll()
                if code is None:continue
                del registry[scene]
                if code:
                    retry[scene,kind]=time.monotonic()+30
                    print(scene,kind,'exit',code,flush=True)
        for scene,out in paths.items():
            if scene not in running and scene not in archives:
                current=output_for(scene)
                if current!=out:
                    paths[scene]=out=current
                    completed.discard(scene)
                    scene_location.cache_clear()
            if scene in completed or scene in running or scene in archives:continue
            try:
                if (out/'summary.json').exists() and accepted(out):
                    if (out/'scratch-released.json').exists():
                        completed.add(scene)
                    elif not archives and time.monotonic()>=retry.get((scene,'archive'),0):
                        archives[scene]=spawn(out,True)
                elif time.monotonic()>=retry.get((scene,'validation_or_metrics'),0):
                    running[scene]=spawn(out)
            except Exception:
                traceback.print_exc()
        write(ROOT/'status.json',dict(unix=time.time(),scenes=list(paths),completed=sorted(completed|{'kitchen'}),
              scene_workers={s:c.pid for s,c in running.items()},archives={s:c.pid for s,c in archives.items()},
              accepted_references=[s for s,out in paths.items() if (out/'references-accepted.json').exists() or s in completed],
              running=live_records(ROOT/'running'),waiting=live_records(ROOT/'waiting')))
        if len(completed)==len(paths):break
        time.sleep(2)
    stop.set()
    for thread in threads:thread.join()
    assert accepted(KITCHEN)
    joined_report(dict(kitchen=KITCHEN,**paths))
    write(QUEUE/'status.json',dict(phase='complete',unix=time.time()))

def reserve_cards(stack):
    # During a live handover the stopped, identified legacy controller still
    # holds the same exclusive training lease until its child has drained.
    legacy=ROOT/'legacy-reservations.json'
    holders=read(legacy) if legacy.exists() else {}
    def acquire(stream):
        fcntl.flock(stream,fcntl.LOCK_EX)
    for card in CARDS:
        path=Path('/ssd8/syq/gpu-training-leases')/(card+'.lock')
        stream=stack.enter_context(path.open('a'))
        try:fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            pid=holders.get(card)
            owner=Path('/proc',str(pid))
            stat=path.stat()
            lock_id=f'{os.major(stat.st_dev):02x}:{os.minor(stat.st_dev):02x}:{stat.st_ino}'
            match=any(line.split()[4:6]==[str(pid),lock_id] for line in Path('/proc/locks').read_text().splitlines())
            if match and owner.exists():
                threading.Thread(target=acquire,args=(stream,),daemon=True).start()
            else:acquire(stream)
        verify(card)

if __name__=='__main__':
    if sys.argv[1:2]==['--compact']:
        compact(Path(sys.argv[2]))
    else:
        with contextlib.ExitStack() as locks:
            if not locks.enter_context(lock(ROOT/'service.lock',False)):raise SystemExit('already running')
            reserve_cards(locks)
            os.environ['VR_QUALITY_ASSIST_STATUS']='global-assist-status'
            run()
