import os,sys,json,time,subprocess,fcntl,math
from pathlib import Path
import numpy as np
import imageio_ffmpeg
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[2];ROOT=REPO.parent;OUT=ROOT/'outputs/vr-fullres-20261112'
SCENES=['kitchen','bathroom','living-room-2','modern-hall','staircase','bathroom2','living-room'];MODELS=['H8','H16','RT Balanced'];GPU='GPU-46fa602c-5e20-1bdb-5260-8d3c6bd76bad'
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,indent=2)+'\n')
def status(**kw):write(OUT/'status.json',dict(unix=time.time(),**kw))
def idle():
 lines=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
 return GPU not in lines

def replay(scene):
 src=ROOT/'outputs/vr-motion-preview-20261112'/scene;rig=read(src/'replay.json');base=rig['frames'][0]
 eyes={e:np.linalg.inv(np.array(base[e]['view']).reshape(4,4,order='F')) for e in ['left','right']}
 head=eyes['left'].copy();head[:3,3]=(eyes['left'][:3,3]+eyes['right'][:3,3])/2;scale=rig['data_classification']['units_per_meter'];frames=[]
 for i in range(10001):
  t=i/1000;phase=2*math.pi*t/4;yaw=math.radians(8)*math.sin(phase)
  move=np.eye(4);move[:3,:3]=[[math.cos(yaw),0,math.sin(yaw)],[0,1,0],[-math.sin(yaw),0,math.cos(yaw)]];move[0,3]=.05*scale*math.sin(phase)
  delta=head@move@np.linalg.inv(head);f=dict(id=f'wall-{i}',scene_time_seconds=t)
  for eye in eyes:f[eye]=dict(projection=base[eye]['projection'],view=np.linalg.inv(delta@eyes[eye]).flatten(order='F').tolist())
  frames.append(f)
 rig.update(frames=frames,trajectory_id='wall-clock-10sec-sinusoid-5cm-8deg-1ms-table');write(OUT/scene/'replay.json',rig)
 return read(src/'command.json')
def encode(out):
 rows=[json.loads(x) for x in (out/'motion.jsonl').read_text().splitlines()]
 assert len(rows)>=6 and rows[0]['pose_time_s']==0
 for a,b in zip(rows,rows[1:]):assert b['pose_time_s']>=a['complete_time_s'] and b['complete_time_s']>b['pose_time_s']
 rec=read(out/'recording.json');assert [r['frame'] for r in rec['frames']]==[29]+[r['frame'] for r in rows]
 expected=len(rec['frames'])*2*1760*1680*3
 assert all((out/f'{name}.rgb').stat().st_size==expected for name in ['noisy','output'])
 write(out/'complete.json',dict(frames=len(rows),duration=10,render_per_eye=[1680,1760],stored_per_eye=[1680,1760],raw_format='uint8 display RGB; frame,eye,y,x,channel',video_encoding_pending=True))
def main():
 OUT.mkdir(parents=True,exist_ok=True)
 lock=(OUT/'job.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 for scene in SCENES:
  (OUT/scene).mkdir(exist_ok=True);base=replay(scene)
  for model in MODELS:
   out=OUT/scene/model.replace(' ','-');out.mkdir(exist_ok=True)
   if (out/'complete.json').exists():
    encode(out);continue
   while not idle():status(phase='waiting_for_idle_gpu',scene=scene,model=model,gpu=GPU);time.sleep(20)
   gpu_lock=(ROOT/'outputs/gpu-benchmark.lock').open('a');fcntl.flock(gpu_lock,fcntl.LOCK_EX)
   if not idle():gpu_lock.close();raise RuntimeError('GPU became busy while acquiring lock; resume job later')
   status(phase='recording',scene=scene,model=model)
   (out/'frame-timing.jsonl').unlink(missing_ok=True)
   sock=ROOT/'tmp'/f'vr-wall-{os.getpid()}.sock';sock.unlink(missing_ok=True)
   env=dict(os.environ,CUDA_VISIBLE_DEVICES=GPU,TAURAY_SCF_SOCKET=str(sock),TAURAY_FRAME_TIMING=str(out/'frame-timing.jsonl'),TAURAY_WALL_MOTION_LOG=str(out/'motion.jsonl'))
   cmd=[v for v in base if not v.startswith(('--frames=','--stereo-camera-replay=','--stereo-camera-replay-frame=','--stereo-oidn.capture-','--timing-output=','--headless='))]
   cmd=cmd[:-1]+['--frames=1000',f'--stereo-camera-replay={OUT/scene}/replay.json',f'--headless={out}/eye_',f'--timing-output={out}/timing.log']+cmd[-1:]
   write(out/'command.json',cmd);children=[]
   try:
    with (out/'worker.log').open('w') as wl,(out/'renderer.log').open('w') as rl:
     worker=subprocess.Popen([sys.executable,str(HERE/'worker.py'),model,str(out),str(sock)],env=env,cwd=REPO,stdout=wl,stderr=subprocess.STDOUT);children.append(worker)
     for _ in range(1800):
      if sock.exists():break
      if worker.poll() is not None:raise RuntimeError('Worker failed to start')
      time.sleep(.1)
     else:raise TimeoutError('Worker startup')
     renderer=subprocess.Popen(cmd,env=env,cwd=REPO,stdout=rl,stderr=subprocess.STDOUT);children.append(renderer)
     assert renderer.wait(timeout=600)==0,'Renderer failed'
     assert worker.wait(timeout=600)==0,'Worker failed'
   finally:
    for child in reversed(children):
     if child.poll() is None:child.terminate();child.wait(timeout=20)
    sock.unlink(missing_ok=True);gpu_lock.close()
   encode(out)
 status(phase='complete')
if __name__=='__main__':
 try:main()
 except Exception as ex:status(phase='failed',error=str(ex));raise
