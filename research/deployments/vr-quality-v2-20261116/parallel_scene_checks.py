"""Overlap subsequent scenes' reference gates with the foreground quality run."""
import os
import shutil
import subprocess
import time
import traceback
from pathlib import Path
import threading

from common import HERE, PY, REPO, read, write
from reference_pool import CARDS, POOL, QUEUE, SCENES, approved_batch, assist, lock, YieldDevice
from scene_queue import NAME, allocate

def location(scene):
    marker = QUEUE/'locations'/f'{scene}.json'
    return Path(read(marker)['output']) if marker.exists() else None

def choose_output(scene, static_only, foreground):
    with lock(POOL/'lookahead-allocation.lock'):
        out = location(scene)
        if out:
            return out
        if not static_only:
            return allocate(scene, avoid_volume=Path(foreground).parents[3])
        # The measured static capture, both predictions, and metrics take about
        # 36 GiB. Reserve scratch for reference refinement and active producers.
        peers = [location(s) for s in SCENES]
        weights = {}
        for root in map(Path,('/ssd9','/ssd3','/ssd8')):
            if not os.path.ismount(root) or not os.access(root,os.W_OK):
                continue
            used_by_scene = any(p and root in p.parents and not (p/'summary.json').exists() for p in peers)
            free = shutil.disk_usage(root).free/2**30
            if free >= 55:
                weights[root] = free - (65 if used_by_scene else 0)
        if not weights:
            raise OSError('Insufficient space for a subsequent static capture')
        out = max(weights,key=weights.get)/'syq'/NAME/'scenes'/scene
        out.mkdir(parents=True,exist_ok=True)
        write(QUEUE/'locations'/f'{scene}.json',dict(output=str(out)))
        return out

def launch(card,scene,out,static_only):
    plan = read(QUEUE/'plans'/scene/'protocol.json')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=card, VR_QUALITY_LOOKAHEAD='1',
               VR_QUALITY_STATIC_ONLY=str(int(static_only)), VR_QUALITY_SCENE=scene,
               VR_QUALITY_OUTPUT=str(out), VR_QUALITY_FOCUS=str(plan['geometry']['zero_disparity_distance_world']))
    with (out/'lookahead.log').open('a') as log:
        return subprocess.Popen([PY,'-u',str(HERE/'scene_quality.py')],cwd=REPO,env=env,
                                stdout=log,stderr=subprocess.STDOUT)

def assist_future(card,stop):
    while not stop.is_set():
        try:
            active = read(QUEUE/'active.json')['scene']
            has_work = False
            for scene in SCENES[SCENES.index(active)+1:]:
                out = location(scene)
                if out and (out/'scene-worker.lock').exists() and not (out/'summary.json').exists():
                    if approved_batch(card,out) or assist(card,out):
                        has_work = True
                        break
            if has_work:continue
        except YieldDevice:
            pass
        except Exception:
            traceback.print_exc()
        stop.wait(3)

def run():
    stop = threading.Event()
    threads = [threading.Thread(target=assist_future,args=(card,stop)) for card in CARDS]
    for thread in threads:thread.start()
    running = {}
    retry_after = {}
    while not (QUEUE/'complete.json').exists():
        try:
            active = read(QUEUE/'active.json')
            for card,(scene,child) in list(running.items()):
                code = child.poll()
                if code is not None:
                    del running[card]
                    if code:
                        retry_after[scene] = time.monotonic()+30
                        print(f'{scene} exited {code}, retry scheduled',flush=True)
            future = []
            for s in SCENES[SCENES.index(active['scene'])+1:]:
                out = location(s)
                if not out or not (out/'summary.json').exists():
                    future.append(s)
            busy_scenes = {scene for scene,_ in running.values()}
            for card in CARDS[:-1]:
                if card in running:continue
                for i,s in enumerate(future[:2]):
                    if s in busy_scenes or time.monotonic()<retry_after.get(s,0):continue
                    out = location(s)
                    if i and out and (out/'decisions.json').exists():continue
                    out = choose_output(s,bool(i),active['output'])
                    running[card] = (s,launch(card,s,out,bool(i)))
                    busy_scenes.add(s)
                    break
            write(POOL/'parallel-scenes.json',dict(unix=time.time(),foreground=active['scene'],
                  workers={c:dict(scene=s,pid=p.pid) for c,(s,p) in running.items()}))
        except Exception:
            traceback.print_exc()
        time.sleep(3)
    stop.set()
    for thread in threads:thread.join()
    for _,child in running.values():
        child.wait()

if __name__=='__main__':
    with lock(POOL/'parallel-scenes.lock',False) as held:
        if held:
            os.environ['VR_QUALITY_ASSIST_STATUS']='cross-scene-status'
            run()
