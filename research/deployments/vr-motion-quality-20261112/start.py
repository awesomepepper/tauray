"""Bounded VR motion quality preflight. No training or full scene matrix."""
import os,json,subprocess,time,fcntl,hashlib,math
from pathlib import Path
import numpy as np
REPO=Path(__file__).resolve().parents[3];ROOT=REPO.parent
OUT=ROOT/'outputs/vr-motion-quality-20261112';OUT.mkdir(exist_ok=True)
def write(p,v):
 p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix('.tmp');q.write_text(json.dumps(v,indent=2)+'\n');q.replace(p)
def read(p):return json.loads(p.read_text())
def smooth(x):return x*x*x*(10+x*(-15+6*x))
def generate():
 old=read(ROOT/'outputs/scf-h16-nsight-20261111/final/kitchen-p00-scf-h16-on/command.json')
 path=next(v.split('=',1)[1] for v in old['command'] if v.startswith('--stereo-camera-replay='));rig=read(Path(path));base=rig['frames'][16]
 eyes={e:np.linalg.inv(np.array(base[e]['view']).reshape(4,4,order='F')) for e in ('left','right')}
 head=eyes['left'].copy();head[:3,3]=(eyes['left'][:3,3]+eyes['right'][:3,3])/2
 scale=rig.get('data_classification',{}).get('units_per_meter',5.8/4.5)
 summaries=[]
 for name in ('static','lateral','turn_stop'):
  frames=[];motions=[]
  for i in range(120):
   j=max(0,i-30);x=yaw=0.
   if name=='lateral':
    anchors=[0,.10,-.10,0];seg=min(j//30,2);u=min((j-seg*30)/29,1);x=anchors[seg]+(anchors[seg+1]-anchors[seg])*smooth(u)
   if name=='turn_stop':yaw=math.radians(20)*smooth(min(j/44,1))
   a=np.eye(4);a[:3,:3]=[[math.cos(yaw),0,math.sin(yaw)],[0,1,0],[-math.sin(yaw),0,math.cos(yaw)]];a[0,3]=x*scale
   delta=head@a@np.linalg.inv(head)
   frame=dict(id=f'{name}-{i:04d}',scene_time_seconds=i/90)
   for e in eyes:frame[e]=dict(projection=base[e]['projection'],view=np.linalg.inv(delta@eyes[e]).flatten(order='F').tolist())
   frames.append(frame);motions.append([x,yaw])
  replay={k:v for k,v in rig.items() if k!='frames'};replay.update(trajectory_id=f'vr-motion-{name}-90hz-v1',frames=frames)
  replay['data_classification'].update(measurement_source='synthetic',physical_headset_trace=False,motion_quality_test=True)
  write(OUT/'config'/f'{name}.json',replay)
  velocity=np.diff(motions,axis=0)*90
  summaries.append(dict(name=name,frames=120,warmup_frames=30,measured_frames=90,max_translation_speed_m_s=float(abs(velocity[:,0]).max()),max_angular_speed_deg_s=float(abs(velocity[:,1]).max()*180/math.pi)))
 write(OUT/'plan.json',dict(models=['H1','H2','H4','H8','H16','RT Balanced'],scene='kitchen',resolution=[1680,1760],hz=90,units_per_meter=scale,trajectories=summaries,metrics=['PSNR','SSIM','LPIPS','HDR relative error','FovVideoVDP/JOD','custom masked stereo and temporal diagnostics'],phase='capture and independent-reference convergence preflight',no_training=True))
 return old

def run_job(name,cmd,env):
 folder=OUT/name;folder.mkdir(parents=True,exist_ok=True)
 if (folder/'complete.json').exists():return
 write(OUT/'status.json',dict(phase='running',job=name,updated_unix=time.time()))
 write(folder/'command.json',dict(argv=cmd));start=time.time()
 with (folder/'render.log').open('w') as log:subprocess.run(cmd,cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=1800)
 write(folder/'complete.json',dict(complete=True,seconds=time.time()-start))
 print('PASS',name,round(time.time()-start,2),flush=True)

def main():
 old=generate();lock=(ROOT/'outputs/gpu-benchmark.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 env=dict(os.environ,CUDA_VISIBLE_DEVICES='GPU-46fa602c-5e20-1bdb-5260-8d3c6bd76bad');env.pop('TAURAY_SCF_SOCKET',None);env.pop('TAURAY_FRAME_TIMING',None)
 try:
  name='preflight/lateral';folder=OUT/name
  remove=('--headless=','--timing-output=','--stereo-camera-replay=','--stereo-camera-replay-frame=','--frames=')
  cmd=[v for v in old['command'][:-1] if not v.startswith(remove)]
  cmd += [f'--headless={folder}/eye_',f'--timing-output={folder}/timing.log',f'--stereo-camera-replay={OUT}/config/lateral.json','--frames=120',f'--stereo-oidn.capture-directory={folder}/capture','--stereo-oidn.capture-frames=30,60,90,119',old['command'][-1]]
  run_job(name,cmd,env)
  for seed in (940001,940002):
   name=f'preflight/reference-f60-spp256-seed{seed}';folder=OUT/name
   cmd=[old['command'][0],'--preset=reference','--renderer=path-tracer','--sampler=uniform-random','--film=point','--samples-per-pixel=256','--samples-per-pass=8',f'--rng-seed={seed}',f'--headless={folder}/eye_','--display=headless','--devices=0','--width=1680','--height=1760','--frames=1','--force-double-sided=on','--tonemap=linear','--exposure=1','--filetype=raw','--accumulation=off','--warmup-frames=0','--denoiser=none','--taa.sequence-length=1',f'--stereo-camera-replay={OUT}/config/lateral.json','--stereo-camera-replay-frame=60','--max-ray-depth=8',old['command'][-1]]
   run_job(name,cmd,env)
  write(OUT/'status.json',dict(phase='preflight_render_complete',updated_unix=time.time(),quality_test_complete=False,next='Validate AOV camera sequence and reference convergence before full sequence references'))
 except Exception as ex:
  write(OUT/'status.json',dict(phase='failed',error=str(ex),updated_unix=time.time()));raise
if __name__=='__main__':main()
