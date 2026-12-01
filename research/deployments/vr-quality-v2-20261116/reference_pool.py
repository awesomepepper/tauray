"""Shared, persistent queue of independent binocular references."""
import contextlib
import fcntl
import functools
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import traceback

import numpy as np
from common import ROOT, REPO, KITCHEN, H, W, EYES, FRAMES, read, write, sha
from reference_blocks import lighting_args, reference, refinement_queue, schedule
from scoring_windows import support

QUEUE = Path('/ssd9/syq/vr-quality-seven-scenes-20261118')
POOL = QUEUE/'reference-pool'
SCENES = ('bathroom','living-room-2','modern-hall','staircase','bathroom2','living-room')
CARDS = ('GPU-7b2f3b15-f67f-60df-029f-e11c6da9a225','GPU-46fa602c-5e20-1bdb-5260-8d3c6bd76bad','GPU-0d08d9a0-26aa-35c8-9ab3-3464a45a8633')
PRIMARY = CARDS[-1]
STATIC = 92160

@functools.lru_cache(None)
def device(uuid):
    info = ROOT/'environment/sysroot/usr/bin/vulkaninfo'
    output = subprocess.check_output([str(info),'--summary'],stderr=subprocess.DEVNULL,text=True)
    import re
    pairs = re.findall(r'^GPU(\d+):(?:(?!^GPU\d+:).)*?deviceUUID\s*=\s*([\da-f-]+)',output,re.M|re.S)
    return {f'GPU-{u}':int(i) for i,u in pairs}[uuid]

@contextlib.contextmanager
def lock(path, blocking=True):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a') as handle:
        try:
            fcntl.flock(handle,fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        except BlockingIOError:
            yield False
        else:
            yield True

def slot(uuid):
    return POOL/'devices'/f'{uuid}.lock'

def describe(uuid, **fields):
    write(POOL/os.environ.get('VR_QUALITY_ASSIST_STATUS','status')/f'{uuid}.json',dict(unix=time.time(),uuid=uuid,**fields))

@functools.lru_cache(None)
def template(scene):
    return read(ROOT/'outputs/seven-scenes-rtx4090'/f'{scene}-p00-scf-h16-on/command.json')['command']

@functools.lru_cache(None)
def replay(path):
    return read(path)['frames']

def pose(frame):
    return json.dumps([frame[e] for e in EYES],sort_keys=True,separators=(',',':'))

@functools.lru_cache(None)
def scene_location(scene):
    marker=QUEUE/'locations'/f'{scene}.json'
    return read(marker) if marker.exists() else {}

def plan_directory(scene):
    return Path(scene_location(scene).get('plan_directory', QUEUE/'plans'/scene))

@functools.lru_cache(None)
def plan(scene):
    config = plan_directory(scene)/'config'
    assert not read(template(scene)[-1]).get('animations')
    entries = {}
    frames = {}
    for t in ('static','lateral','turn_stop'):
        rows = replay(config/f'{t}.json')
        for i in ([30] if t=='static' else FRAMES):
            key = pose(rows[i])
            if key not in entries:
                n = STATIC if t=='static' else 4096
                offset = 1000000 + 10000*SCENES.index(scene) + 32*len(entries)
                counts = schedule(n)
                seeds = [[offset+half*len(counts)+b for b in range(len(counts))] for half in range(2)]
                if t=='static':
                    # Same seed identity as previously started static reference batches.
                    for half in range(2):
                        for b in range(len(counts)):
                            name=f'{scene}/static-initial/{half}/{b}'
                            seeds[half][b]=100000000+int.from_bytes(hashlib.sha256(name.encode()).digest()[:8],'big')%1900000000
                entries[key]=(t,i,n,seeds)
            frames[t,i]=entries[key]
    ordered = [frames['static',30]]
    for t in ('lateral','turn_stop'):
        ordered.extend(frames[t,i] for i in support(t))
    ordered.extend(entries.values())
    unique = {(t,i):(t,i,n,seeds) for t,i,n,seeds in ordered}
    return list(unique.values()), frames

def identity(scene,item):
    t,i,n,seeds = item
    frame = replay(plan_directory(scene)/'config'/f'{t}.json')[i]
    lights = lighting_args(template(scene))
    return dict(**({'lighting_args': lights} if lights else {}),
                scene_sha256=scene_hash(scene),pose_sha256=hashlib.sha256(pose(frame).encode()).hexdigest(),
                trajectory=t,frame=i,spp=n,seeds=seeds)

@functools.lru_cache(None)
def scene_hash(scene):
    return sha(template(scene)[-1])

def key_path(scene,item):
    t,i,_,_=item
    namespace=scene_location(scene).get('reference_namespace',scene)
    return POOL/'poses'/namespace/f'{t}-{i:03}'

def place(key):
    pointer=key/'storage.json'
    if pointer.exists():
        return Path(read(pointer)['path'])
    roots=[Path(r) for r in ('/ssd9','/ssd8','/ssd3') if os.path.ismount(r)]
    primary = QUEUE.parent.parent
    root = primary if primary in roots and shutil.disk_usage(primary).free >= 15*2**30 else max(roots,key=lambda r:shutil.disk_usage(r).free)
    out=root/'syq'/QUEUE.name/'reference-cache'/key.parent.name/key.name
    out.mkdir(parents=True,exist_ok=True)
    write(pointer,dict(path=str(out)))
    return out

def route(cmd,uuid):
    return [f'--devices={device(uuid)}' if s.startswith('--devices=') else s for s in cmd]

class YieldDevice(Exception):
    pass

def worker_job(uuid,scene):
    def job(folder,cmd):
        if (folder/'complete.json').exists():
            return
        with lock(slot(uuid),False) as available:
            request = POOL/f'lookahead-wants-{uuid}.json'
            try:
                requested = Path('/proc',str(read(request)['pid'])).exists()
            except FileNotFoundError:
                requested = False
            if not available or requested or (uuid==PRIMARY and primary_busy()):
                raise YieldDevice
            if shutil.disk_usage(folder.parent if folder.parent.exists() else POOL).free < 2*2**30:
                raise OSError('Reference volume has less than 2 GiB free')
            folder.mkdir(parents=True,exist_ok=True)
            cmd=route(cmd,uuid)
            write(folder/'command.json',dict(argv=cmd,gpu_uuid=uuid,execution_timeout=None))
            describe(uuid,phase='reference',scene=scene,target=str(folder))
            with (folder/'run.log').open('a') as log:
                subprocess.run(cmd,cwd=REPO,env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuid),
                               stdout=log,stderr=subprocess.STDOUT,check=True)
            write(folder/'complete.json',dict(complete=True,gpu_uuid=uuid))
    return job

def primary_busy():
    marker=POOL/'primary-wants-device.json'
    if not marker.exists():return False
    return Path('/proc',str(read(marker)['pid'])).exists()

def verify(uuid):
    receipt=POOL/'parity'/f'{uuid}.json'
    if receipt.exists() and read(receipt)['bitwise_equal']:return
    src=KITCHEN/'reference/lateral/spp1024/000029'
    cmd=read(src/'split0-blocks/0000/command.json')['argv']
    with tempfile.TemporaryDirectory(dir=POOL) as tmp:
        folder=Path(tmp)
        cmd=[f'--headless={folder}/eye_' if a.startswith('--headless=') else a for a in cmd]
        worker_job(uuid,'kitchen-parity')(folder,cmd)
        expected=np.load(src/'split0.npy',mmap_mode='r')
        delta=[]
        for eye in (0,1):
            a=np.memmap(folder/f'eye_{eye}_0.raw',np.float32,'r',shape=(H,W,4))
            delta.append(float(np.max(np.abs(a[:,:,:3].transpose(2,0,1)-expected[eye]))))
        write(receipt,dict(uuid=uuid,vulkan_device=device(uuid),max_abs_rgb=delta,bitwise_equal=delta==[0,0],spp=512))
        if delta!=[0,0]:raise ValueError(f'Render parity failed on {uuid}: {delta}')

def baseline(scene,t,i,n,folder,job,official_replay):
    item=plan(scene)[1][t,i]
    source_t,source_i,target,seeds=item
    assert target==n
    planned_replay=plan_directory(scene)/'config'/f'{source_t}.json'
    assert pose(replay(official_replay)[i])==pose(replay(planned_replay)[source_i])
    key=key_path(scene,item)
    with lock(key/'worker.lock'):
        if (folder/'complete.json').exists():return
        expected=identity(scene,item)
        pointer=key/'storage.json'
        cache=Path(read(pointer)['path']) if pointer.exists() else None
        if cache and (cache/'block-plan.json').exists() and not (cache/'complete.json').exists():
            assert read(cache/'identity.json')==expected
            reference(source_t,source_i,n,cache,job,seeds,True,template(scene),planned_replay)
        if cache and (cache/'complete.json').exists() and all((cache/f'{k}.npy').exists() for k in ('split0','split1','mean')):
            meta=read(cache/'complete.json')
            assert read(cache/'identity.json')==expected and meta['seeds']==seeds and meta['total_spp']==n
            folder.mkdir(parents=True,exist_ok=True)
            for name in ('split0','split1','mean'):
                src=cache/f'{name}.npy';dest=folder/src.name;tmp=dest.with_suffix('.import')
                tmp.unlink(missing_ok=True)
                try:os.link(src,tmp)
                except OSError:shutil.copyfile(src,tmp)
                if name!='mean':assert sha(tmp)==read(cache/f'{name}-complete.json')['sha256']
                os.replace(tmp,dest)
            write(folder/'complete.json',dict(meta,prefetched_from=str(cache),identity=expected))
        else:
            prior=folder/'block-plan.json'
            if prior.exists():seeds=read(prior)['seeds']
            reference(t,i,n,folder,job,seed_override=seeds,stream_accumulator=True)
        write(key/'consumed.json',dict(directory=str(folder),identity=expected))
        if cache and (folder/'complete.json').exists():
            for name in ('split0','split1','mean'):
                (cache/f'{name}.npy').unlink(missing_ok=True)

def pending_scene(scene):
    loc=QUEUE/'locations'/f'{scene}.json'
    if not loc.exists():return True
    return not (Path(read(loc)['output'])/'summary.json').exists()

def prefetch(uuid,scene):
    for item in plan(scene)[0]:
        key=key_path(scene,item)
        if (key/'ready.json').exists() or (key/'consumed.json').exists():continue
        with lock(key/'worker.lock',False) as held:
            if not held or (key/'ready.json').exists() or (key/'consumed.json').exists():continue
            t,i,n,seeds=item
            loc=QUEUE/'locations'/f'{scene}.json'
            canonical=Path(read(loc)['output'])/'reference/static' if t=='static' and loc.exists() else None
            if canonical and (canonical/'block-plan.json').exists():
                reference(t,i,n,canonical,worker_job(uuid,scene),seeds,True,template(scene),plan_directory(scene)/'config'/f'{t}.json')
                write(key/'consumed.json',dict(directory=str(canonical),identity=identity(scene,item)))
                return True
            cache=place(key)
            expected=identity(scene,item)
            if (cache/'identity.json').exists():assert read(cache/'identity.json')==expected
            else:write(cache/'identity.json',expected)
            cfg=plan_directory(scene)/'config'/f'{t}.json'
            reference(t,i,n,cache,worker_job(uuid,scene),seeds,True,template(scene),cfg)
            write(key/'ready.json',dict(path=str(cache),spp=n,seeds=seeds))
            return True
    return False

def assist(uuid,out):
    """Fill later halves/blocks of an approved refinement before the serial reducer reaches them."""
    path=out/'current-job.json'
    if not path.exists():return False
    cmd=read(path)['argv']
    if '--renderer=path-tracer' not in cmd:return False
    d=Path(next(a.split('=',1)[1] for a in cmd if a.startswith('--headless='))).parent
    batch=d.parent.parent
    if not batch.is_relative_to(out) or (batch/'complete.json').exists() or not (batch/'block-plan.json').exists():return False
    spec=read(batch/'block-plan.json');counts=spec['block_spp'];n=len(counts)
    start=int(d.parent.name[5])*n+int(d.name)+1
    for j in reversed(range(start,2*n)):
        half,b=divmod(j,n);dest=batch/f'split{half}-blocks'/f'{b:04d}'
        if dest.exists():continue
        with lock(batch/f'.claim-{half}-{b}.lock',False) as held:
            if not held or dest.exists():continue
            dest.parent.mkdir(parents=True,exist_ok=True)
            with tempfile.TemporaryDirectory(dir=batch) as tmp:
                stage=Path(tmp)/'ready';opts={'--headless':str(stage/'eye_'),'--rng-seed':str(spec['seeds'][half][b]),'--samples-per-pixel':str(counts[b])}
                args=[a.split('=')[0]+'='+opts[a.split('=')[0]] if a.split('=')[0] in opts else a for a in cmd]
                worker_job(uuid,out.name)(stage,args)
                for eye in range(2):
                    raw=np.memmap(stage/f'eye_{eye}_0.raw',np.float32,'r',shape=(H,W,4))
                    assert np.isfinite(raw[:,:,:3]).all()
                import ctypes,errno
                libc=ctypes.CDLL(None,use_errno=True)
                if libc.renameat2(-100,os.fsencode(stage),-100,os.fsencode(dest),1) and ctypes.get_errno()!=errno.EEXIST:
                    raise OSError(ctypes.get_errno(),'publish reference block')
            return True
    return False

def approved_batch(uuid,out):
    directory = out/'adaptive-reference'/refinement_queue(template(out.name))
    for ticket in sorted(directory.glob('*/*.json')):
        task=read(ticket)
        batch=Path(task['batch'])
        if (batch/'complete.json').exists():
            continue
        with lock(batch.parent/'render-batch.lock',False) as held:
            if not held or (batch/'complete.json').exists():
                continue
            old=read(task['state'])
            if old['generation']!=task['previous_generation'] or old['spp']!=task['previous_spp']:
                continue
            t=task['trajectory']
            reference(t,task['frame'],task['spp'],batch,worker_job(uuid,out.name),
                      task['seeds'],True,template(out.name),out/'config'/f'{t}.json')
            return True
    return False

def serve(uuid):
    POOL.mkdir(parents=True,exist_ok=True)
    lease=Path('/ssd8/syq/gpu-training-leases')/f'{uuid}.lock'
    # The foreground queue already owns the training lease for PRIMARY.
    owned=lock(lease) if uuid!=PRIMARY else contextlib.nullcontext()
    with owned, lock(POOL/f'worker-{uuid}.lock',False) as unique:
        if not unique:raise RuntimeError('duplicate reference worker')
        while not (QUEUE/'complete.json').exists():
            try:
                if uuid==PRIMARY and primary_busy():raise YieldDevice
                verify(uuid)
                active=read(QUEUE/'active.json');out=Path(active['output'])
                start=SCENES.index(active['scene'])
                future=[s for s in SCENES[start+1:] if pending_scene(s)]
                if uuid==CARDS[1] and len(future)>1:
                    future=future[1:2]+future[:1]+future[2:]
                if uuid==PRIMARY and pending_scene(active['scene']):
                    future.insert(0,active['scene'])
                if any(prefetch(uuid,s) for s in future):continue
                if pending_scene(active['scene']) and (prefetch(uuid,active['scene']) or approved_batch(uuid,out) or assist(uuid,out)):continue
                describe(uuid,phase='awaiting_accepted_refinement_or_queue_completion')
                time.sleep(3)
            except YieldDevice:
                describe(uuid,phase='foreground_quality');time.sleep(2)
            except Exception:
                describe(uuid,phase='retry',error=traceback.format_exc())
                traceback.print_exc();time.sleep(8)
        describe(uuid,phase='seven_scenes_complete')

if __name__=='__main__':
    import sys
    serve(sys.argv[1])
