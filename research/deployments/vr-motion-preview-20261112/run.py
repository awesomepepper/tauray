import os,sys,json,time,subprocess,fcntl,math
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[2];ROOT=REPO.parent;OUT=ROOT/'outputs/vr-motion-preview-20261112'
SCENES=['kitchen','bathroom','living-room-2','modern-hall','staircase','bathroom2','living-room']
MODELS=['H1','H2','H4','H8','H16','RT Balanced']
FRAMES=[34,38,42,45,48,52,56,60]
def read(p):return json.loads(Path(p).read_text())
def write(p,v):
 p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,indent=2)+'\n')
def status(**v):write(OUT/'status.json',dict(updated=time.time(),**v))
def capture(scene):
 dst=OUT/scene;dst.mkdir(parents=True,exist_ok=True)
 if (dst/'capture-complete.json').exists():return
 old=read(ROOT/f'outputs/seven-scenes-rtx4090/{scene}-p00-scf-h16-on/command.json')['command']
 rp=next(v.split('=',1)[1] for v in old if v.startswith('--stereo-camera-replay='));rig=read(rp);base=rig['frames'][16]
 eyes={e:np.linalg.inv(np.array(base[e]['view']).reshape(4,4,order='F')) for e in ('left','right')}
 head=eyes['left'].copy();head[:3,3]=(eyes['left'][:3,3]+eyes['right'][:3,3])/2
 scale=rig['data_classification']['units_per_meter'];frames=[]
 for i in range(62):
  u=min(max((i-30)/30,0),1);s=u*u*u*(10+u*(-15+6*u));yaw=math.radians(8)*s
  a=np.eye(4);a[:3,:3]=[[math.cos(yaw),0,math.sin(yaw)],[0,1,0],[-math.sin(yaw),0,math.cos(yaw)]];a[0,3]=.05*scale*s
  delta=head@a@np.linalg.inv(head);f=dict(id=f'{scene}-motion-{i}',scene_time_seconds=i/90)
  for e in eyes:f[e]=dict(projection=base[e]['projection'],view=np.linalg.inv(delta@eyes[e]).flatten(order='F').tolist())
  frames.append(f)
 rig.update(trajectory_id=f'{scene}-preview-5cm-8deg-90hz',frames=frames);write(dst/'replay.json',rig)
 remove=('--headless=','--timing-output=','--stereo-camera-replay=','--stereo-camera-replay-frame=','--frames=')
 cmd=[v for v in old[:-1] if not v.startswith(remove)]+[f'--headless={dst}/eye_',f'--timing-output={dst}/timing.log',f'--stereo-camera-replay={dst}/replay.json','--frames=62',f'--stereo-oidn.capture-directory={dst}/capture','--stereo-oidn.capture-frames=45,60',old[-1]]
 write(dst/'command.json',cmd);status(phase='capture',scene=scene)
 if not (dst/'capture/manifest.json').exists() or [f['frame'] for f in read(dst/'capture/manifest.json')['frames']]!=[45,60]:
  with (dst/'render.log').open('w') as log:subprocess.run(cmd,cwd=REPO,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=600)
 m=read(dst/'capture/manifest.json');assert [f['frame'] for f in m['frames']]==[45,60]
 for f in m['frames']:
  assert f['camera_sequence_index']==f['frame']
  for eye in eyes:assert np.allclose(f['cameras'][eye]['view'],frames[f['frame']][eye]['view'],atol=1e-3,rtol=0)
 write(dst/'capture-complete.json',dict(complete=True,camera_view_max_abs=max(float(np.max(np.abs(np.array(f['cameras'][eye]['view'])-frames[f['frame']][eye]['view']))) for f in m['frames'] for eye in eyes),inference_uses_actual_renderer_cameras=True));print('CAPTURE',scene,flush=True)
def capture_extra(scene):
 dst=OUT/scene;folder=dst/'capture';original=folder/'manifest-original.json'
 if not original.exists():write(original,read(folder/'manifest.json'))
 base=read(original)
 if (dst/'capture-extra-complete.json').exists():return
 extra=dst/'capture-extra';wanted=[f for f in FRAMES if f not in [r['frame'] for r in base['frames']]]
 cmd=read(dst/'command.json')
 cmd=[f'--stereo-oidn.capture-directory={extra}' if v.startswith('--stereo-oidn.capture-directory=') else '--stereo-oidn.capture-frames='+','.join(map(str,wanted)) if v.startswith('--stereo-oidn.capture-frames=') else f'--timing-output={dst}/timing-extra.log' if v.startswith('--timing-output=') else v for v in cmd]
 write(dst/'command-extra.json',cmd);status(phase='capture_extra',scene=scene,frames_per_scene=8)
 if not (extra/'manifest.json').exists() or [f['frame'] for f in read(extra/'manifest.json')['frames']]!=wanted:
  with (dst/'render-extra.log').open('w') as log:subprocess.run(cmd,cwd=REPO,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=900)
 rows=read(extra/'manifest.json')['frames'];assert [r['frame'] for r in rows]==wanted
 replay=read(dst/'replay.json')
 for row in rows:
  assert row['camera_sequence_index']==row['frame']
  for eye in ['left','right']:
   assert np.allclose(row['cameras'][eye]['view'],replay['frames'][row['frame']][eye]['view'],atol=1e-3,rtol=0)
   for key,path in row['files'][eye].items():
    assert (extra/path).is_file()
    row['files'][eye][key]='../capture-extra/'+path
 combined=dict(base);combined['frames']=sorted(base['frames']+rows,key=lambda x:x['frame'])
 assert [r['frame'] for r in combined['frames']]==FRAMES
 write(dst/'preview-manifest.json',combined);write(dst/'capture-extra-complete.json',dict(complete=True,frames=FRAMES,original_preserved=str(original)))
 print('EXTRA CAPTURE',scene,flush=True)

def main():
 OUT.mkdir(exist_ok=True);lock=(ROOT/'outputs/gpu-benchmark.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 os.environ['CUDA_VISIBLE_DEVICES']='GPU-46fa602c-5e20-1bdb-5260-8d3c6bd76bad'
 os.environ.pop('TAURAY_SCF_SOCKET',None);os.environ.pop('TAURAY_FRAME_TIMING',None)
 try:
  for scene in SCENES:capture(scene)
  for scene in SCENES:capture_extra(scene)
  for model in MODELS:
   status(phase='inference',model=model)
   with (OUT/(model.replace(' ','-')+'.log')).open('a') as log:subprocess.run([sys.executable,str(HERE/'infer.py'),model],cwd=REPO,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=1800)
   print('INFERENCE',model,flush=True)
  subprocess.run([sys.executable,str(HERE/'gallery.py')],check=True)
  for cached in OUT.glob('*/frame-*/inputs.npz'):cached.unlink()
  status(phase='complete',frames_per_scene=len(FRAMES),stereo_samples=len(FRAMES)*len(SCENES),models=MODELS,scenes=SCENES,reference_generated=False,metrics_run=False)
 except Exception as ex:status(phase='failed',error=str(ex));raise
if __name__=='__main__':main()
