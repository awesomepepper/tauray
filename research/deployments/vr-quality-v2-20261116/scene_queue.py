"""Durable follow-on queue. The first launch requires the complete kitchen report."""
import csv
import fcntl
import os
import shutil
import subprocess
import time
import traceback
from pathlib import Path
from common import *
from scoring_windows import VERSION, WINDOWS, scored
from scene_quality import QUEUE, SCENES, stage

GPU1='GPU-0d08d9a0-26aa-35c8-9ab3-3464a45a8633'
NAME='vr-quality-seven-scenes-20261118'

def accepted(path):
    summary=path/'summary.json'
    if not summary.exists():return False
    result=read(summary)
    if not (result.get('complete') and result.get('reference_sufficient') and result.get('protocol_version')==VERSION):return False
    for t in TRAJECTORIES:
        item=result['trajectories'][t]
        scores=read(item['numerical']);video=read(item['video'])
        if not (item['reference_sufficient'] and scores['frames']==scored(t) and scores['reference_acceptance']['passed'] and video['complete'] and (t!='static' or video['reference_stable'])):return False
        if t!='static':
            if set(scores.get('segments',{}))!=set(WINDOWS[t]):return False
            if any(scores['segments'][k]['frames']!=indices or not scores['segments'][k]['reference_acceptance']['passed']
                   for k,indices in WINDOWS[t].items()):return False
            if set(video['reference_view']['frames'])!={str(i) for i in FRAMES}:return False
    return (path/'final-quality-metrics.csv').is_file()

def allocate(scene, avoid_volume=None):
    marker=QUEUE/'locations'/f'{scene}.json'
    if marker.exists():return Path(read(marker)['output'])
    # Per-scene temp files and permanent results share a real, writable SSD.
    roots=[Path('/ssd9'),Path('/ssd3'),Path('/ssd8')]
    candidates=[r for r in roots if os.path.ismount(r) and os.access(r,os.W_OK) and shutil.disk_usage(r).free>=185*2**30]
    if not candidates:raise OSError('Waiting for 185 GiB of scene working space on SSD9, SSD3 or SSD8')
    separate = [r for r in candidates if r != avoid_volume]
    root=max(separate or candidates,key=lambda r:shutil.disk_usage(r).free)
    dest=root/'syq'/NAME/'scenes'/scene
    dest.mkdir(parents=True,exist_ok=True);write(marker,dict(output=str(dest)));return dest

def compact(out):
    if (out/'scratch-released.json').exists():return
    with (out/'capture-storage.lock').open('a') as mutex:
        fcntl.flock(mutex,fcntl.LOCK_EX)
        _compact_locked(out)

def _compact_locked(out):
    # These are newly generated, reproducible scratch for this queue only.
    # Keep model outputs, accepted references (both halves), metrics, masks,
    # visuals, per-block seeds, and capture manifests/commands.
    assert out.parent.name=='scenes' and out.parent.parent.name==NAME and accepted(out)
    if (out/'scratch-released.json').exists():return
    final=read(out/'summary.json')['trajectories']
    keep=set()
    static=final['static']['spp']
    keep.add(out/'reference/static'/f'spp{static}'/'000030')
    if static==92160:keep.add(out/'reference/static')
    for t in ('lateral','turn_stop'):
        keep.update(Path(r['directory']) for r in read(final[t]['reference_view'])['frames'].values())
        keep.update(Path(r['directory']) for r in read(final[t]['video'])['reference_view']['frames'].values())
    for d in keep:
        assert all((d/f'{kind}.npy').is_file() for kind in ('mean','split0','split1'))
    archive_receipt=out/'capture-archive.json'
    if not archive_receipt.exists():
        # Preserve captured inputs losslessly before releasing their working copies.
        # Capture trajectories may live on a different SSD behind a directory link.
        stats = [(Path(parent)/name).stat()
                 for parent, _, files in os.walk(out/'capture', followlinks=True) for name in files]
        size=sum({(s.st_dev,s.st_ino):s.st_size for s in stats}.values())
        import storage_monitor as storage
        devices, _ = storage.disks()
        roots = list(devices.values())
        working = storage.working_disks(storage.scenes(), roots)
        request = storage.STATE/'archive-space'/f'{out.name}.json'
        primary = QUEUE.parent.parent
        def available(root):
            return shutil.disk_usage(root).free - (15 if root in working else 2)*2**30
        root = primary if primary in roots else max(roots, key=available)
        if available(root) < size:
            with subprocess.Popen(['tar','--dereference','-I','zstd -T2 -3','-cf','-','-C',str(out),'capture'],stdout=subprocess.PIPE) as tar:
                size=sum(len(chunk) for chunk in iter(lambda:tar.stdout.read(4*2**20),b''))
                if tar.wait():raise RuntimeError('Cannot measure compressed capture')
        if available(root) < size:
            root=max(roots,key=available)
        if available(root) < size:
            request_disk = primary if primary in roots else root
            write(request, dict(disk=str(request_disk), bytes=size+16*2**30))
            raise OSError(f'Waiting for SSD space to preserve {size} compressed capture bytes')
        request.unlink(missing_ok=True)
        target=root/'syq'/NAME/'archives'
        target.mkdir(parents=True,exist_ok=True)
        revision=read(out/'protocol.json').get('scene_revision')
        archive_stem=f'{out.name}-{revision}' if revision else out.name
        archive=target/(archive_stem+'-capture.tar.zst')
        tmp=archive.with_suffix('.partial')
        try:
            subprocess.run(['tar','--dereference','-I','zstd -T2 -3','-cf',str(tmp),'-C',str(out),'capture'],check=True)
            subprocess.run(['tar','--dereference','-I','zstd','--compare','-f',str(tmp),'-C',str(out)],check=True)
            tmp.replace(archive)
        finally:
            tmp.unlink(missing_ok=True)
        write(archive_receipt,dict(path=str(archive),size=archive.stat().st_size,verified_against_capture=True))
    assert Path(read(archive_receipt)['path']).is_file()
    released=0
    for t in TRAJECTORIES:
        for model in MODELS:
            cap=out/'capture'/t/model/'capture'
            for row in read(cap/'manifest.json')['frames']:
                for eye in EYES:
                    for filename in row['files'][eye].values():
                        if not isinstance(filename,str):continue
                        file=(cap/filename).resolve()
                        assert file.is_relative_to(cap.resolve())
                        if file.is_file():released+=file.stat().st_size;file.unlink()
    for sub in ('adaptive-reference','reference'):
        for file in (out/sub).rglob('*.npy'):
            if file.parent not in keep:
                released+=file.stat().st_size;file.unlink()
    write(out/'scratch-released.json',dict(scratch_logical_bytes=released,retained_final_reference_directories=len(keep)))

def joined_report(paths):
    rows=[]
    for scene,path in paths.items():
        with (path/'final-quality-metrics.csv').open() as f:rows.extend(dict(scene=scene,**r) for r in csv.DictReader(f))
    file=QUEUE/'seven-scenes-quality.csv';tmp=file.with_suffix('.tmp')
    with tmp.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    tmp.replace(file)
    write(QUEUE/'complete.json',dict(complete=True,scene_count=len(paths),reports={s:str(p/'summary.json') for s,p in paths.items()},metrics=str(file)))

def main():
    mutex=(QUEUE/'queue.lock').open('a');fcntl.flock(mutex,fcntl.LOCK_EX|fcntl.LOCK_NB)
    lease=(Path('/ssd8/syq/gpu-training-leases')/(GPU1+'.lock')).open('a');fcntl.flock(lease,fcntl.LOCK_EX)
    paths={'kitchen':KITCHEN}
    write(QUEUE/'status.json',dict(phase='waiting_for_kitchen',scenes=list(SCENES),unix=time.time()))
    while not accepted(KITCHEN):time.sleep(30)
    for scene in SCENES:
        while True:
            try:
                out=allocate(scene);paths[scene]=out
                if not accepted(out):
                    focus=stage(scene,out)
                    cache=out/'cache/torch';cache.parent.mkdir(exist_ok=True)
                    if not cache.exists():cache.symlink_to((KITCHEN/'cache/torch').resolve(),target_is_directory=True)
                    write(QUEUE/'active.json',dict(scene=scene,output=str(out)))
                    write(QUEUE/'status.json',dict(phase='testing',scene=scene,output=str(out),unix=time.time()))
                    env=dict(os.environ,VR_QUALITY_SCENE=scene,VR_QUALITY_OUTPUT=str(out),VR_QUALITY_FOCUS=str(focus),CUDA_VISIBLE_DEVICES=GPU1)
                    with (out/'test.log').open('a') as log:subprocess.run([PY,'-u',str(HERE/'scene_quality.py')],cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
                    if not accepted(out):raise RuntimeError('scene ended without acceptance')
                compact(out);break
            except Exception:
                write(QUEUE/'status.json',dict(phase='retry',scene=scene,unix=time.time(),error=traceback.format_exc()))
                time.sleep(60)
    joined_report(paths);write(QUEUE/'status.json',dict(phase='complete',unix=time.time()))
if __name__=='__main__':main()
