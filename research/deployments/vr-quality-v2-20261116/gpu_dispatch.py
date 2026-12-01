"""Assign each ready GPU job a physical device, independently of its scene."""
import contextlib
import fcntl
import os
import time
from pathlib import Path
from common import read, write
from reference_pool import CARDS, POOL, lock, slot

ROOT = POOL/'global-dispatch'

def live_records(directory):
    records=[]
    for file in directory.glob('*.json'):
        try:
            record=read(file)
            if Path('/proc',str(record['pid'])).exists():
                records.append(record)
            else:
                file.unlink(missing_ok=True)
        except FileNotFoundError:
            pass
    return records

def next_job(waiting,running):
    if not waiting:return None
    classes={r['kind'] for r in waiting}
    if len(classes)>1:
        metrics=sum(r['kind']=='metrics' for r in running)
        kind='reference' if metrics else 'metrics'
        waiting=[r for r in waiting if r['kind']==kind]
    return min(waiting,key=lambda r:(r['submitted'],r['pid']))

@contextlib.contextmanager
def claim(scene,folder,kind):
    pid=os.getpid()
    request=ROOT/'waiting'/f'{pid}.json'
    ticket=dict(pid=pid,scene=scene,job=str(folder),kind=kind,submitted=time.time())
    handle=None
    owner=None
    write(request,ticket)
    try:
        while handle is None:
            with lock(ROOT/'dispatch.lock'):
                running=live_records(ROOT/'running')
                first=next_job(live_records(ROOT/'waiting'),running)
                if first and first['pid']==pid:
                    for card in CARDS:
                        path=slot(card)
                        path.parent.mkdir(parents=True,exist_ok=True)
                        stream=path.open('a')
                        try:fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
                        except BlockingIOError:
                            stream.close()
                            continue
                        handle=stream
                        owner=ROOT/'running'/f'{card}.json'
                        write(owner,dict(ticket,card=card,started=time.time()))
                        request.unlink(missing_ok=True)
                        break
            if handle is None:time.sleep(.4)
        yield card,handle.fileno()
    finally:
        with lock(ROOT/'dispatch.lock'):
            request.unlink(missing_ok=True)
            if owner:owner.unlink(missing_ok=True)
            if handle:handle.close()
