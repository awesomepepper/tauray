"""Reference-noise controlled quality protocol. No execution timeouts."""
import fcntl,subprocess,signal,shutil,traceback,sys
from common import *
TIERS=[1024,4096,16384,32768]
STATIC_TIERS=[92160,262144,524288,1048576]
PILOT=[30,*range(52,60),90,119]
SUPPORT=sorted(set(PILOT+[i-1 for i in PILOT]))
CHILD=None

def stop(signum,*_):
    if CHILD is not None and CHILD.poll() is None:os.killpg(CHILD.pid,signal.SIGTERM)
    status('paused',reason='explicit termination signal',signal=signum)
    raise SystemExit(128+signum)
class ForegroundHandoff(Exception):
    """The main queue is ready to resume this scene on GPU1."""

def job(folder,cmd,cpu=False):
    if os.environ.get('VR_GLOBAL_DISPATCH')=='1':
        if (folder/'complete.json').exists():return
        if cpu:return execute_job(folder,cmd,True)
        from gpu_dispatch import claim
        from reference_pool import route
        kind=os.environ.get('VR_JOB_KIND','reference')
        if kind=='metrics' and not (OUT/'references-accepted.json').exists():
            raise RuntimeError('Final metrics require the accepted scene reference manifest')
        with claim(SCENE,folder,kind) as (uuid,fd):
            actual=route(cmd,uuid) if any(arg.startswith('--devices=') for arg in cmd) else cmd
            return execute_job(folder,actual,False,uuid,fd)
    from reference_pool import CARDS, POOL, PRIMARY, QUEUE, lock, slot, route
    ahead = os.environ.get('VR_QUALITY_LOOKAHEAD') == '1'
    if ahead and read(QUEUE/'active.json')['scene'] == SCENE:
        raise ForegroundHandoff
    if (folder/'complete.json').exists():return
    if cpu or SCENE=='kitchen':
        return execute_job(folder,cmd,cpu)
    card = os.environ.get('CUDA_VISIBLE_DEVICES')
    if card not in (CARDS[:-1] if ahead else (PRIMARY,)):
        raise RuntimeError(f'Unexpected device for scene {SCENE}: {card}')
    marker = POOL/(f'lookahead-wants-{card}.json' if ahead else 'primary-wants-device.json')
    write(marker,dict(pid=os.getpid(),scene=SCENE,job=str(folder),unix=time.time()))
    try:
        with lock(slot(card)):
            if ahead and read(QUEUE/'active.json')['scene'] == SCENE:
                raise ForegroundHandoff
            if any(arg.startswith('--devices=') for arg in cmd):cmd=route(cmd,card)
            return execute_job(folder,cmd,cpu)
    finally:
        marker.unlink(missing_ok=True)

def execute_job(folder,cmd,cpu,uuid=None,device_fd=None):
    global CHILD
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/'complete.json').exists():return
    # Numeric reports and JOD stream the existing captures and predictions.
    # Only previews, inference and renders need the larger working reserve.
    scoring=any(Path(arg).name in ('evaluate.py','video.py') for arg in cmd) and '--previews' not in cmd
    reserve_gib=2 if scoring else 15
    if shutil.disk_usage(folder).free < reserve_gib*1024**3:
        raise RuntimeError(f'Less than {reserve_gib} GiB free on test volume for {folder}')
    status('running',job=os.path.relpath(folder,OUT))
    write(folder/'command.json',dict(argv=cmd,execution_timeout=None,
          cuda_visible_devices='' if cpu else (uuid or os.environ.get('CUDA_VISIBLE_DEVICES'))));started=time.time();env=os.environ.copy()
    for k in ('TAURAY_SCF_SOCKET','TAURAY_FRAME_TIMING','TAURAY_WALL_MOTION_LOG'):env.pop(k,None)
    if uuid:env['CUDA_VISIBLE_DEVICES']=uuid
    if cpu:env['CUDA_VISIBLE_DEVICES']=''
    with (folder/'run.log').open('a') as log:
        CHILD=subprocess.Popen(cmd,cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,pass_fds=(() if device_fd is None else (device_fd,)))
        write((folder if os.environ.get('VR_VIDEO_MODEL') else OUT)/'current-job.json',dict(pid=CHILD.pid,pgid=CHILD.pid,argv=cmd,unix=time.time(),execution_timeout=None))
        code=CHILD.wait();CHILD=None
    if code:raise RuntimeError(f'Job exited {code}: {folder}')
    write(folder/'complete.json',dict(complete=True,seconds=time.time()-started));print('PASS',os.path.relpath(folder,OUT),flush=True)

def capture(t,name):
    old=render_template();folder=OUT/'capture'/t/name
    remove=('--headless=','--timing-output=','--stereo-camera-replay=','--stereo-camera-replay-frame=','--frames=','--devices=','--preset=')
    cmd=[v for v in old[:-1] if not v.startswith(remove)];reuse='on' if name==MODELS[0] else 'off'
    cmd += [f'--preset=stereo-restir-v2.1-reuse-{reuse}',f'--headless={folder}/eye_',f'--timing-output={folder}/timing.log',f'--stereo-camera-replay={OUT}/config/{t}.json','--frames=120','--devices=1',f'--stereo-oidn.capture-directory={folder}/capture','--stereo-oidn.capture-frames='+','.join(map(str,FRAMES)),old[-1]]
    job(folder,cmd);m=read(folder/'capture/manifest.json');assert [x['frame'] for x in m['frames']]==FRAMES;assert m['renderer']['stereo_reuse']==(reuse=='on');return m

def reference(t,i,spp,folder=None):
    from reference_blocks import reference as render_blocks
    render_blocks(t,i,spp,folder or OUT/'reference'/t/f'spp{spp}'/f'{i:06d}',job)

def refine_static(previous_spp,total_spp):
    from core import reference_frame_dir
    dest=reference_frame_dir('static',total_spp,30)
    if (dest/'complete.json').exists():return
    added=total_spp-previous_spp
    batch=OUT/'reference/static/batches'/f'{previous_spp}-to-{total_spp}'
    reference('static',30,added,batch)
    prior=reference_frame_dir('static',previous_spp,30)
    for split in range(2):
        a=np.load(prior/f'split{split}.npy').astype(np.float64)
        b=np.load(batch/f'split{split}.npy').astype(np.float64)
        save_array(dest/f'split{split}.npy',((a*previous_spp+b*added)/total_spp).astype(np.float32))
    a=np.load(dest/'split0.npy');b=np.load(dest/'split1.npy')
    save_array(dest/'mean.npy',(a+b)*.5)
    write(dest/'complete.json',dict(complete=True,total_spp=total_spp,previous_total_spp=previous_spp,added_total_spp=added,prior=str(prior),independent_batch=str(batch),independent_halves=True,constant_across_frames=True))

def evaluate(t,spp,pilot):
    phase='pilot' if pilot else 'full'
    job(OUT/'jobs'/f'metrics-{t}-{spp}-{phase}',[PY,'-u',str(HERE/'evaluate.py'),t,str(spp)]+(['--pilot'] if pilot else []))
    return read(OUT/'metrics'/t/('pooled' if t=='static' and spp==92160 else f'spp{spp}')/phase/'summary.json')
def video(t,spp):
    job(OUT/'jobs'/f'jod-{t}-{spp}',[PY,'-u',str(HERE/'video.py'),t,str(spp)])
    return read(OUT/'video-metrics'/t/f'spp{spp}/summary.json')
def validate_captures(t,ms):
    status('shared_geometry_validation',trajectory=t)
    assert all(a['cameras']==b['cameras'] for a,b in zip(ms[0]['frames'],ms[1]['frames']))
    for i in (29,60,119):
        a=next(f for f in ms[0]['frames'] if f['frame']==i);b=next(f for f in ms[1]['frames'] if f['frame']==i)
        for eye in EYES:
            for key in ('depth','flat_normal','material','surface_key'):
                pa=OUT/'capture'/t/MODELS[0]/'capture'/a['files'][eye][key];pb=OUT/'capture'/t/MODELS[1]/'capture'/b['files'][eye][key]
                if key=='surface_key':assert pa.read_bytes()==pb.read_bytes(),(t,i,eye,key)
                else:assert np.array_equal(exr(pa),exr(pb)),(t,i,eye,key)
    from capture_storage import deduplicate
    deduplicate(OUT)
    write(OUT/'capture'/t/'shared-geometry.json',dict(passed=True,camera_check_all_frames=True,aov_frames=[29,60,119]))

def main():
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    lock=(ROOT/'outputs/gpu-benchmark.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    (OUT/'GPU_RELEASED').unlink(missing_ok=True)
    decisions={}
    job(OUT/'jobs/static-reference',[PY,'-u',str(HERE/'static_reference.py')],cpu=True)
    job(OUT/'jobs/preflight',[PY,'-u',str(HERE/'preflight.py')])
    for t in TRAJECTORIES:
        ms=[capture(t,name) for name in MODELS];validate_captures(t,ms)
        if t=='static':
            for name in MODELS:job(OUT/'jobs'/f'infer-{t}-{name}-full',[PY,'-u',str(HERE/'infer.py'),name,t])
            history=[]
            for index,spp in enumerate(STATIC_TIERS):
                if index:refine_static(STATIC_TIERS[index-1],spp)
                r=read(OUT/'metrics/static/pooled/pilot/summary.json') if index==0 else evaluate(t,spp,True)
                history.append(dict(spp=spp,frames=r['frames'],passed=r['reference_acceptance']['passed']))
                write(OUT/'reference/static/pilot-selection.json',dict(history=history,selected=spp if r['reference_acceptance']['passed'] else None))
                if not r['reference_acceptance']['passed'] and spp<STATIC_TIERS[-1]:continue
                r=evaluate(t,spp,False)
                if not r['reference_acceptance']['passed'] and spp<STATIC_TIERS[-1]:continue
                v=video(t,spp);accepted=r['reference_acceptance']['passed'] and v['reference_stable']
                if accepted or spp==STATIC_TIERS[-1]:
                    metric_path=OUT/'metrics/static'/('pooled' if spp==92160 else f'spp{spp}')/'full/summary.json'
                    decisions[t]=dict(spp=spp,reference_sufficient=accepted,numerical=str(metric_path),video=str(OUT/'video-metrics/static'/f'spp{spp}/summary.json'),pilot_history=history);break
        else:
            for name in MODELS:job(OUT/'jobs'/f'infer-{t}-{name}-pilot',[PY,'-u',str(HERE/'infer.py'),name,t,'--frames='+','.join(map(str,SUPPORT))])
            selected=TIERS[-1];history=[]
            for spp in TIERS:
                for i in SUPPORT:reference(t,i,spp)
                r=evaluate(t,spp,True);history.append(dict(spp=spp,passed=r['reference_acceptance']['passed']))
                write(OUT/'reference'/t/'pilot-selection.json',dict(history=history,selected=spp if r['reference_acceptance']['passed'] else None))
                if r['reference_acceptance']['passed']:selected=spp;break
            for name in MODELS:job(OUT/'jobs'/f'infer-{t}-{name}-full',[PY,'-u',str(HERE/'infer.py'),name,t])
            for spp in TIERS[TIERS.index(selected):]:
                for i in FRAMES:reference(t,i,spp)
                r=evaluate(t,spp,False)
                if not r['reference_acceptance']['passed'] and spp<TIERS[-1]:continue
                v=video(t,spp)
                accepted=r['reference_acceptance']['passed'] and v['reference_stable']
                if accepted or spp==TIERS[-1]:
                    decisions[t]=dict(spp=spp,reference_sufficient=accepted,numerical=str(OUT/'metrics'/t/f'spp{spp}/full/summary.json'),video=str(OUT/'video-metrics'/t/f'spp{spp}/summary.json'),pilot_history=history);break
        write(OUT/'decisions.json',decisions)
    # Remaining work is CPU-only. Training may now use GPU1 while previews export.
    (OUT/'GPU_RELEASED').touch();status('previews_cpu',gpu_released=True)
    for t,d in decisions.items():job(OUT/'jobs'/f'previews-{t}-{d["spp"]}',[PY,'-u',str(HERE/'video.py'),t,str(d['spp']),'--previews'],cpu=True)
    write(OUT/'summary.json',dict(complete=True,reference_sufficient=all(d['reference_sufficient'] for d in decisions.values()),trajectories=decisions,protocol=str(OUT/'protocol.json')))
    status('complete',reference_sufficient=all(d['reference_sufficient'] for d in decisions.values()))

if __name__=='__main__':
    try:main()
    except Exception:
        status('failed',error=traceback.format_exc());raise
