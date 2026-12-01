"""Fill independent, already planned reference blocks on the second physical GPU."""
import ctypes
import errno
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import traceback
import numpy as np
from common import H, W, REPO, HERE, PY, read, write

KITCHEN=Path('/ssd8/syq/vr-quality-v2-20261116')
QUEUE=Path('/ssd9/syq/vr-quality-seven-scenes-20261118')
GPU0='GPU-46fa602c-5e20-1bdb-5260-8d3c6bd76bad'
LIBC=ctypes.CDLL(None,use_errno=True)

def run_block(template, directory, spp, seed):
    options={'--rng-seed':str(seed),'--devices':'0','--headless':str(directory/'eye_'),'--samples-per-pixel':str(spp)}
    cmd=[arg.split('=')[0]+'='+options[arg.split('=')[0]] if arg.split('=')[0] in options else arg for arg in template]
    write(directory/'command.json',dict(argv=cmd,physical_gpu=0,execution_timeout=None))
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=GPU0)
    with (directory/'run.log').open('w') as log:
        subprocess.run(cmd,cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    for eye in (0,1):
        a=np.memmap(directory/f'eye_{eye}_0.raw',mode='r',dtype=np.float32,shape=(H,W,4))
        if not np.isfinite(a[:,:,:3]).all():raise ValueError('nonfinite reference')

def verify():
    source=KITCHEN/'reference/lateral/spp1024/000029'
    plan=read(source/'block-plan.json')
    assert plan['block_spp']==[512]
    cmd=read(source/'split0-blocks/0000/command.json')['argv']
    expected=np.load(source/'split0.npy',mmap_mode='r')
    with tempfile.TemporaryDirectory(dir=QUEUE) as tmp:
        d=Path(tmp);run_block(cmd,d,512,plan['seeds'][0][0])
        errors=[]
        for eye in (0,1):
            rgb=np.memmap(d/f'eye_{eye}_0.raw',mode='r',dtype=np.float32,shape=(H,W,4))[:,:,:3].transpose(2,0,1)
            errors.append(float(np.max(abs(rgb-expected[eye]))))
    write(QUEUE/'gpu-parity.json',dict(max_abs_rgb=errors,bitwise_equal=errors==[0,0],spp=512))
    if errors!=[0,0]:raise RuntimeError(f'GPU0/GPU1 render parity {errors}')

def next_block(out):
    f=out/'current-job.json'
    if not f.exists():return
    cmd=read(f)['argv']
    if '--renderer=path-tracer' not in cmd:return
    block=Path(next(a.split('=',1)[1] for a in cmd if a.startswith('--headless='))).parent
    if not block.is_relative_to(out) or block.parent.name not in ('split0-blocks','split1-blocks'):return
    batch=block.parent.parent
    if (batch/'complete.json').exists() or not (batch/'block-plan.json').is_file():return
    plan=read(batch/'block-plan.json');counts=plan['block_spp'];n=len(counts)
    first=n*int(block.parent.name[5])+int(block.name)
    for j in reversed(range(first+1,min(2*n,first+7))):
        half,idx=divmod(j,n);dest=batch/f'split{half}-blocks'/f'{idx:04d}'
        if dest.exists():continue
        dest.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=batch,prefix='.gpu0-') as temp:
            stage=Path(temp)/'ready';stage.mkdir();start=time.time()
            write(QUEUE/'gpu0-status.json',dict(phase='render',scene=out.name,target=str(dest),seed=plan['seeds'][half][idx],unix=start))
            run_block(cmd,stage,counts[idx],plan['seeds'][half][idx])
            write(stage/'complete.json',dict(complete=True,physical_gpu=0,seconds=time.time()-start,seed=plan['seeds'][half][idx]))
            # Never replace a directory claimed by the primary worker.
            rc=LIBC.renameat2(-100,os.fsencode(stage),-100,os.fsencode(dest),1)
            if rc and ctypes.get_errno()!=errno.EEXIST:raise OSError(ctypes.get_errno(),'publish reference block')
            print('published' if not rc else 'primary already claimed',dest,flush=True)
        return True

def work_ahead(active):
    from scene_queue import SCENES, accepted, allocate

    scene = active['scene']
    upcoming = SCENES if scene == 'kitchen' else SCENES[SCENES.index(scene)+1:]
    for candidate in upcoming:
        location = QUEUE/'locations'/f'{candidate}.json'
        if location.exists() and accepted(Path(read(location)['output'])):
            continue
        current_volume = Path('/' + Path(active['output']).parts[1])
        out = allocate(candidate, avoid_volume=current_volume)
        plan = read(QUEUE/'plans'/candidate/'protocol.json')
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=GPU0, VR_QUALITY_LOOKAHEAD='1',
                   VR_QUALITY_ACTIVE=str(QUEUE/'active.json'), VR_QUALITY_SCENE=candidate,
                   VR_QUALITY_OUTPUT=str(out),
                   VR_QUALITY_FOCUS=str(plan['geometry']['zero_disparity_distance_world']))
        write(QUEUE/'gpu0-status.json', dict(phase='next_scene_quality', scene=candidate,
              output=str(out), foreground=scene, unix=time.time()))
        with (out/'lookahead.log').open('a') as log:
            subprocess.run([PY, '-u', str(HERE/'scene_quality.py')], cwd=REPO,
                           env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        return True
    return False

def main():
    lease=Path('/ssd8/syq/gpu-training-leases')/(GPU0+'.lock')
    with lease.open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not (QUEUE/'gpu-parity.json').exists() or not read(QUEUE/'gpu-parity.json')['bitwise_equal']:verify()
        while not (QUEUE/'complete.json').exists():
            try:
                active=QUEUE/'active.json';out=Path(read(active)['output']) if active.exists() else KITCHEN
                if next_block(out):continue
                if active.exists() and work_ahead(read(active)):continue
                write(QUEUE/'gpu0-status.json',dict(phase='waiting_for_parallel_block',output=str(out),unix=time.time()))
                time.sleep(3)
            except Exception:
                write(QUEUE/'gpu0-status.json',dict(phase='retry',error=traceback.format_exc(),unix=time.time()));time.sleep(15)
if __name__=='__main__':main()
