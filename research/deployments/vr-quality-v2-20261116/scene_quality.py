"""Scene-specific initialization for the same reference-controlled VR sequence test."""
import copy
import fcntl
import json
import math
import signal
import sys
from pathlib import Path
import numpy as np
from common import *
import adaptive_reference as refs
from scoring_windows import apply_protocol, RETURN
from paired_return import make_replay
import adaptive_run
import run as jobs
from reference_blocks import reference

SCENES=('bathroom','living-room-2','modern-hall','staircase','bathroom2','living-room')
QUEUE=Path('/ssd9/syq/vr-quality-seven-scenes-20261118')
INITIAL_STATIC=92160

def gpu_policy():
    from reference_pool import CARDS, PRIMARY, POOL
    return dict(reference_uuids=list(CARDS), inference_uuids=list(CARDS), foreground_uuid=PRIMARY, parity_checks=str(POOL/'parity'))

def configuration(scene, origin_offset_world=None, turn_degrees=20):
    template=read(ROOT/'outputs/seven-scenes-rtx4090'/f'{scene}-p00-scf-h16-on/command.json')['command']
    scene_file=Path(template[-1]); rig=read(next(arg.split('=',1)[1] for arg in template if arg.startswith('--stereo-camera-replay=')))
    if read(scene_file).get('animations'):raise ValueError(f'cannot share reference poses in animated {scene_file}')
    base=rig['frames'][16]
    eyes={e:np.linalg.inv(np.array(base[e]['view']).reshape(4,4,order='F')) for e in EYES}
    if origin_offset_world is not None:
        for eye in eyes.values():
            eye[:3,3] += origin_offset_world
    head=eyes['left'].copy();head[:3,3]=(eyes['left'][:3,3]+eyes['right'][:3,3])/2
    scale=rig['data_classification']['units_per_meter']
    smooth=lambda u:u**3*(10+u*(-15+6*u))
    trajectories={}
    for t in TRAJECTORIES:
        frames=[]
        for i in range(120):
            j=max(0,i-30);x=yaw=0.
            if t=='lateral':
                anchors=(0,.1,-.1,0);seg=min(j//30,2)
                x=anchors[seg]+(anchors[seg+1]-anchors[seg])*smooth(min((j-seg*30)/29,1))
            if t=='turn_stop':yaw=math.radians(turn_degrees)*smooth(min(j/44,1))
            a=np.eye(4);a[:3,:3]=[[math.cos(yaw),0,math.sin(yaw)],[0,1,0],[-math.sin(yaw),0,math.cos(yaw)]];a[0,3]=x*scale
            delta=head@a@np.linalg.inv(head)
            f=dict(id=f'{t}-{i:04d}',scene_time_seconds=i/90)
            for eye in EYES:
                f[eye]=dict(projection=base[eye]['projection'],view=np.linalg.inv(delta@eyes[eye]).flatten(order='F').tolist())
            frames.append(f)
        replay=copy.deepcopy(rig);replay.update(trajectory_id=f'vr-motion-{t}-90hz-v1',frames=frames)
        replay['data_classification'].update(measurement_source='synthetic',physical_headset_trace=False,motion_quality_test=True)
        trajectories[t]=replay
    return scene_file,trajectories

def stage(scene,dest,origin_offset_world=None,turn_degrees=20):
    scene_file,trajectories=configuration(scene,origin_offset_world,turn_degrees)
    for t,replay in trajectories.items():write(dest/'config'/f'{t}.json',replay)
    write(dest/'config'/f'{RETURN}.json',make_replay(trajectories['lateral']))
    protocol=read(KITCHEN/'protocol.json')
    focus=trajectories['static']['data_classification']['focus_distance_world']
    protocol.update(scene=scene,scene_file=str(scene_file),active_workflow=str(dest/'paired-windows-workflow.json'),prior_outputs_reused='verified same-scene, equal-camera reference pools')
    protocol['geometry']['zero_disparity_distance_world']=focus
    protocol['reference']=dict(initial_static_spp=INITIAL_STATIC,initial_moving_pose_spp=4096,
        independent_halves=True,exact_camera_and_static_scene_match=True,linear_hdr_spp_weighted=True,
        noise_floor_max_fraction=.05,maximum_total_spp=None,execution_timeout=None,
        adaptive_continuation=protocol['reference']['adaptive_continuation'])
    protocol['gpu']=gpu_policy()
    write(dest/'protocol.json',apply_protocol(protocol))
    return focus

def render_independent(t,i,n,folder,identity):
    if (folder/'complete.json').exists():return
    if identity=='static-initial' or identity.startswith('pose/'):
        from reference_pool import baseline
        baseline(SCENE,t,i,n,folder,jobs.job,OUT/'config'/f'{t}.json')
        return
    reference(t,i,n,folder,jobs.job,seed_override=refs.seeds(f'{SCENE}/{identity}',n),stream_accumulator=True)

def static_quality():
    base=OUT/'reference/static';render_independent('static',30,INITIAL_STATIC,base,'static-initial')
    n=INITIAL_STATIC
    while True:
        path=base if n==INITIAL_STATIC else base/f'spp{n}'/'000030'
        pilot=jobs.evaluate('static',n,True)
        if pilot['reference_acceptance']['passed']:
            full=jobs.evaluate('static',n,False)
            if full['reference_acceptance']['passed'] and jobs.video('static',n)['reference_stable']:
                # The shared-anchor loader uses a tier directory, even for the initial tier.
                if n==INITIAL_STATIC:
                    tier=base/f'spp{n}'/'000030'
                    refs.merge([dict(directory=str(base),spp=n)],tier)
                name='pooled' if n==INITIAL_STATIC else f'spp{n}'
                write(OUT/'decisions.json',dict(static=dict(spp=n,reference_sufficient=True,
                    numerical=str(OUT/'metrics/static'/name/'full/summary.json'),
                    video=str(OUT/'video-metrics/static'/f'spp{n}/summary.json'))));return
        next_n=n*2
        extra=base/'batches'/f'{n}-to-{next_n}'
        render_independent('static',30,n,extra,f'static-{next_n}')
        refs.merge([dict(directory=str(path),spp=n),dict(directory=str(extra),spp=n)],base/f'spp{next_n}'/'000030')
        n=next_n

def bootstrap(t,static_camera,static_ref,static_n):
    destination=refs.BASE/t/'plan.json'
    if destination.exists():return
    scene=Path(render_template()[-1])
    records=read(OUT/'capture'/t/MODELS[0]/'capture/manifest.json')['frames']
    groups={};by_frame={}
    for f in records:
        # Match complete renderer camera payloads on both eyes, not frame indices.
        camera=f['cameras'];i=f['frame'];gid=hashlib.sha256(json.dumps(camera,sort_keys=True).encode()).hexdigest()[:20]
        if gid not in groups:
            directory=OUT/'reference/poses'/gid
            if camera==static_camera:directory=static_ref;n=static_n
            else:
                n=4096
                identity=dict(scene_sha256=sha(scene),camera=camera)
                if (directory/'pose.json').exists():assert read(directory/'pose.json')==identity
                else:write(directory/'pose.json',identity)
                render_independent(t,i,n,directory,f'pose/{gid}')
            groups[gid]=dict(frames=[],camera=camera,sources=[dict(directory=str(directory),spp=n,frame=i)])
        assert groups[gid]['camera']==camera
        groups[gid]['frames'].append(i);by_frame[str(i)]=gid
    assert list(map(int,by_frame))==FRAMES
    write(destination,dict(trajectory=t,groups=groups,by_frame=by_frame,scene=str(scene),scene_sha256=sha(scene)))

def test_scene():
    assert SCENE in SCENES and OUT!=KITCHEN
    signal.signal(signal.SIGTERM,jobs.stop);signal.signal(signal.SIGINT,jobs.stop)
    lookahead = os.environ.get('VR_QUALITY_LOOKAHEAD') == '1' or os.environ.get('VR_GLOBAL_DISPATCH') == '1'
    if lookahead:
        render_independent('static', 30, INITIAL_STATIC, OUT/'reference/static', 'static-initial')
    for t in TRAJECTORIES:
        captures=[jobs.capture(t,m) for m in MODELS]
        if not (OUT/'capture'/t/'shared-geometry.json').exists():jobs.validate_captures(t,captures)
        if lookahead and t != 'static':
            static = read(OUT/'decisions.json')['static']['spp']
            anchor = read(OUT/'capture/static'/MODELS[0]/'capture/manifest.json')['frames'][0]['cameras']
            bootstrap(t, anchor, OUT/'reference/static'/f'spp{static}'/'000030', static)
        for m in MODELS:jobs.job(OUT/'jobs'/f'infer-{t}-{m}',[PY,'-u',str(HERE/'infer.py'),m,t])
        if lookahead and t == 'static' and not (OUT/'decisions.json').exists():
            static_quality()
        if t == 'static' and os.environ.get('VR_GLOBAL_DISPATCH') != '1' and lookahead and os.environ.get('VR_QUALITY_STATIC_ONLY') == '1':
            return
    static_frames=read(OUT/'capture/static'/MODELS[0]/'capture/manifest.json')['frames']
    static_camera=static_frames[0]['cameras'];assert all(f['cameras']==static_camera for f in static_frames)
    if not (OUT/'decisions.json').exists():static_quality()
    n=read(OUT/'decisions.json')['static']['spp']
    for t in ('lateral','turn_stop'):bootstrap(t,static_camera,OUT/'reference/static'/f'spp{n}'/'000030',n)
    adaptive_run.main()
def main():
    if os.environ.get('VR_GLOBAL_DISPATCH')!='1' and (QUEUE/'reference-pool/global-dispatch/status.json').exists():
        # The live legacy supervisor may still wake once during its handover.
        return
    with (OUT/'scene-worker.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        hold = OUT/'invalid-reference-input.json'
        if hold.exists():
            status('blocked_on_reference_input', detail=read(hold))
            while hold.exists():
                time.sleep(10)

        if (OUT/'summary.json').exists():
            from scene_queue import accepted
            if accepted(OUT):
                return
        if os.environ.get('VR_GLOBAL_DISPATCH') == '1' or os.environ.get('VR_QUALITY_LOOKAHEAD') == '1':
            if os.environ.get('VR_GLOBAL_DISPATCH') != '1' and Path(read(QUEUE/'active.json')['output']) == OUT:
                return
            if not (OUT/'protocol.json').exists():
                stage(SCENE, OUT)
            cache = OUT/'cache/torch'
            cache.parent.mkdir(exist_ok=True)
            if not cache.exists():
                cache.symlink_to((KITCHEN/'cache/torch').resolve(), target_is_directory=True)
        protocol = read(OUT/'protocol.json')
        if protocol['gpu'] != gpu_policy():
            protocol['gpu'] = gpu_policy()
            write(OUT/'protocol.json', protocol)
        try:
            test_scene()
        except jobs.ForegroundHandoff:
            print('GPU0 handed scene to foreground at a job boundary', flush=True)

if __name__=='__main__':main()
