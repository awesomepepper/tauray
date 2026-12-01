"""Chronological return replay and exact correspondence to the outward capture."""
from common import *
from scoring_windows import RETURN, RETURN_POSES
import run as jobs

def make_replay(original, revision=None):
    # Continue the original warmup and outward leg, then traverse it backwards.
    trajectory_id = 'lateral-paired-return-v2'
    if revision:
        trajectory_id += '-' + revision
    replay=dict(original,trajectory_id=trajectory_id)
    frames=original['frames']
    replay['frames']=[dict(frames[i],**{e:frames[119-i][e] for e in EYES}) if i>=60 else frames[i] for i in range(78)]
    for i,j in RETURN_POSES.items():
        assert all(replay['frames'][i][e]==frames[j][e] for e in EYES)
    return replay

def prepare():
    original=OUT/'config/lateral.json'
    path=OUT/'config'/f'{RETURN}.json'
    revision = read(OUT/'protocol.json').get('scene_revision')
    replay=make_replay(read(original), revision)
    if path.exists():assert read(path)==replay
    else:write(path,replay)
    for model in MODELS:
        old=read(OUT/'capture/lateral'/model/'command.json')['argv']
        folder=OUT/'capture'/RETURN/model
        replacements={'--frames':'78','--stereo-camera-replay':str(path),'--timing-output':str(folder/'timing.log'),
                      '--headless':str(folder/'eye_'),'--stereo-oidn.capture-directory':str(folder/'capture'),
                      '--stereo-oidn.capture-frames':','.join(map(str,RETURN_POSES))}
        assert all(sum(arg.startswith(k+'=') for arg in old)==1 for k in replacements)
        cmd=[arg.split('=',1)[0]+'='+replacements[arg.split('=',1)[0]] if arg.split('=',1)[0] in replacements else arg for arg in old]
        jobs.job(folder,cmd)
        src=OUT/'capture/lateral'/model/'capture'
        orig={f['frame']:f for f in read(src/'manifest.json')['frames']}
        manifest=read(folder/'capture/manifest.json')
        assert [f['frame'] for f in manifest['frames']]==list(RETURN_POSES)
        for f in manifest['frames']:
            assert f['cameras']==orig[RETURN_POSES[f['frame']]]['cameras'],(model,f['frame'])
        jobs.job(OUT/'jobs'/f'infer-{RETURN}-{model}',[PY,'-u',str(HERE/'infer.py'),model,RETURN])
    write(OUT/'capture'/RETURN/'paired-cameras.json',dict(passed=True,return_to_outward=RETURN_POSES,verified_renderer_cameras_both_eyes_and_models=True,history_frames=78))

