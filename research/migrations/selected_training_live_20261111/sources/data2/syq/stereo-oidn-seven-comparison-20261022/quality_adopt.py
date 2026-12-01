"""Continue supervising existing quality workers without restarting their GPU work."""
import os,signal,time
from pathlib import Path
from quality_parallel import P,GPUS,read,write,validate
def active(record):
    pid=record['pid'];stat=Path(f'/proc/{pid}/stat')
    if not stat.exists():return False
    fields=stat.read_text().split()
    assert fields[21]==record['start_ticks'],('PID reused',pid)
    if fields[2]=='Z':return False
    assert str(P/'quality_run.py').encode() in Path(f'/proc/{pid}/cmdline').read_bytes()
    return True
def finish_existing(expected):
    adoption=read(P/'quality/adopt-workers.json');workers=adoption['workers']
    plan=read(P/'quality/dual-plan.json')
    try:
        while True:
            live=[active(w) for w in workers]
            for i,running in enumerate(live):
                if not running:
                    r=read(P/f'quality/shards/{i}-complete.json')
                    assert r['complete'] and r['assigned']==plan['shards'][str(i)] and r['gpu']==GPUS[i]
            count=sum(len(list((P/'quality'/layer).glob('[0-9][0-9][0-9].json'))) for layer in ('kitchen','oldnoise','newnoise','newpose'))
            write(P/'status.json',dict(stage='quality_dual_gpu',completed=count,total=104,workers=[dict(**w,running=live[i]) for i,w in enumerate(workers)],supervision='adopted existing processes; no sample restart',pid=os.getpid(),unix=time.time()))
            if not any(live):break
            time.sleep(3)
        for dest,s in expected:validate(read(dest),s)
        assert count==104
        reports=[read(P/f'quality/shards/{i}-complete.json') for i in range(2)]
        # These are no longer children: don't invent an OS exit code.
        write(P/'quality/dual-barrier.json',dict(complete=True,workers=workers,quality_rows=104,exit_evidence='both processes exited; both post-synchronize completion reports present; all 104 results validated',unix=time.time()))
        write(P/'quality/complete.json',dict(complete=True,total=104,preserved=len(plan['preserved']),shard_reports=reports,barrier=str(P/'quality/dual-barrier.json'),unix=time.time()))
    finally:
        live=[w for w in workers if active(w)]
        for w in live:os.killpg(w['pid'],signal.SIGTERM)
        deadline=time.monotonic()+10
        while any(active(w) for w in live) and time.monotonic()<deadline:time.sleep(.1)
        for w in live:
            if active(w):os.killpg(w['pid'],signal.SIGKILL)
