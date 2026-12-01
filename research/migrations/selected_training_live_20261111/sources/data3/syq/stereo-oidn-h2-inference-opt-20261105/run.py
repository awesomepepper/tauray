"""Sequential matched comparison; resume authorized training on exit."""
import os,sys,json,time,subprocess,hashlib,shutil,traceback,shlex,fcntl
from pathlib import Path
P=Path(__file__).resolve().parent
R=Path('/data2/syq/code/tauray-stereo-oidn-rig-replay-data')
OLD=Path('/data2/syq/stereo-oidn-h8-optimized-fullframe-20261102')
TRAIN=Path('/data3/syq/stereo-oidn-dual-gpu-handoff-20261105')
RESULT=Path('/data2/syq/stereo-oidn-missing-off-20261101/h8/results/scf-h8-off')
PY='/data3/syq/mono-oidn-official-20260918/env/bin/python'
UUID='GPU-9b007ef7-fb93-d395-3913-b87617b626b3'
SCENES=['kitchen','bathroom','living-room-2','modern-hall','staircase','bathroom2','living-room']
MODELS=['h2','rt-balanced','h8','h8-local','h16','h16-local']
def read(p):return json.loads(Path(p).read_text())
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,d):
 p=Path(p);q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n');q.replace(p)
def gpu():return subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
def idle():return all(int(v[2])<256 and int(v[3])<=5 for v in (r.split(',') for r in gpu().splitlines()))
def wait_idle():
 stable=0
 for _ in range(90):
  stable=stable+1 if idle() else 0
  if stable>=2:return
  time.sleep(2)
 raise RuntimeError('GPU did not become stably idle: '+gpu())
def wait_pause():
 for _ in range(240):
  if (TRAIN/'status.json').exists() and read(TRAIN/'status.json')['stage']=='paused' and idle():break
  time.sleep(5)
 else:raise RuntimeError('training did not checkpoint/pause within 20 minutes')
 state=read(RESULT/'paused.json');assert sha(RESULT/'latest.training.pth')==state['checkpoint']['sha256']
 shutil.copy2(RESULT/'latest.training.pth',P/'paused.training.pth')
 write(P/'training-paused.json',dict(record=state,status=read(RESULT/'status.json'),gpu=gpu(),full_checkpoint_sha256=sha(P/'paused.training.pth')))
def task(scene,model):
 out=P/'live'/f'{scene}-p00-{model}'
 if (out/'complete.json').exists():return
 wait_idle()
 out.mkdir(parents=True,exist_ok=False);sock=str(P/f's{os.getpid()}.sock');worker=None;renderer=None
 env=dict(os.environ,CUDA_VISIBLE_DEVICES=UUID,SCF_BENCH_MODEL=model if model!='rt-balanced' else 'h16',PYTHONDONTWRITEBYTECODE='1',NUMPY_MADVISE_HUGEPAGE='0',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1')
 env.pop('TAURAY_SCF_SOCKET',None)
 try:
  with (out/'worker.log').open('x') as f:
   worker=subprocess.Popen([PY,str(P/'worker.py'),'--socket',sock,'--output',str(out),'--model',model,'--scene',scene],cwd=R,env=env,stdout=f,stderr=subprocess.STDOUT)
   for _ in range(1800):
    if Path(sock).exists():break
    assert worker.poll() is None,'worker startup failure';time.sleep(.1)
   else:raise TimeoutError('worker startup')
   cmd=read(OLD/'live'/f'{scene}-p00-scf-h8-wide'/'command.json')['command']
   cmd=[('--frames=116' if v.startswith('--frames=') else '--headless='+str(out/'eye_') if v.startswith('--headless=') else '--timing-output='+str(out/'vulkan-timing.log') if v.startswith('--timing-output=') else v) for v in cmd]
   env.update(TAURAY_SCF_SOCKET=sock,TAURAY_FRAME_TIMING=str(out/'frame-timing.jsonl'))
   write(out/'command.json',dict(command=cmd,uuid=UUID,model=model,renderer_sha256=sha(cmd[0]),training_paused=True))
   print('START',out.name,flush=True)
   with (out/'renderer.log').open('x') as log:
    renderer=subprocess.Popen(cmd,cwd=R,env=env,stdout=log,stderr=subprocess.STDOUT)
    assert renderer.wait(timeout=1800)==0,'renderer failed'
   assert worker.wait(timeout=60)==0,'worker failed'
   assert len((out/'frame-timing.jsonl').read_text().splitlines())==116
   write(out/'complete.json',dict(complete=True,unix=time.time()));print('DONE',out.name,flush=True)
 except Exception:
  write(out/'failed.json',dict(error=traceback.format_exc(),unix=time.time()));raise
 finally:
  for child in (renderer,worker):
   if child and child.poll() is None:
    child.terminate()
    try:child.wait(timeout=20)
    except subprocess.TimeoutExpired:child.kill();child.wait()
  Path(sock).unlink(missing_ok=True)
  for _ in range(30):
   if idle():break
   time.sleep(2)
def resume():
 marker=TRAIN/'PAUSE_AFTER_EPOCH'
 assert marker.read_text().startswith('User-approved pause for H2 optimization and matched-six profiling')
 wait_idle()
 marker.rename(P/'released-pause-marker.txt')
 session='scf-matched-six-resume-'+str(int(time.time()))
 cmd=['env','PYTHONDONTWRITEBYTECODE=1','NUMPY_MADVISE_HUGEPAGE=0',PY,'-u',str(TRAIN/'controller.py'),'worker']
 subprocess.run(['tmux','new-session','-d','-s',session,'-c',str(TRAIN),'exec '+shlex.join(cmd)+' >> '+shlex.quote(str(P/'training-resume.log'))+' 2>&1'],check=True)
 paused=read(P/'training-paused.json')['status']['epoch']
 for _ in range(240):
  s=read(RESULT/'status.json')
  if s['epoch']>paused:
   attempt=Path(s['checkpoint']).parent.parent
   r=read(attempt/'resume.json');assert r['epoch']==paused and r['optimizer_scheduler_scaler_exact'] and r['ranks_rng_restored']==2
   write(P/'training-resumed.json',dict(verified=True,status=s,resume=r,session=session,gpu=gpu(),unix=time.time()));return
  time.sleep(5)
 raise RuntimeError('training resume not verified within 20 minutes; inspect training-resume.log')
def main():
 lock=(P/'run.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 wait_pause();error=None
 with (P/'gpu-telemetry.csv').open('a') as f:
  monitor=subprocess.Popen(['nvidia-smi','--query-gpu=timestamp,index,uuid,utilization.gpu,memory.used,power.draw,clocks.sm,temperature.gpu','--format=csv','-l','2'],stdout=f,stderr=subprocess.STDOUT)
  try:
   files=list((R/'research/stereo_oidn/stereo_oidn').glob('*.py'))+list(P.glob('*.py'))
   hashes={str(f):sha(f) for f in files};write(P/'source-audit.json',hashes)
   tasks=[(s,m) for i,s in enumerate(SCENES) for m in MODELS[i%len(MODELS):]+MODELS[:i%len(MODELS)]]
   for i,(s,m) in enumerate(tasks):
    write(P/'status.json',dict(stage='testing',completed=i,total=len(tasks),task=[s,m],unix=time.time()))
    task(s,m)
   assert all(sha(f)==h for f,h in hashes.items()),'source changed during benchmark'
   subprocess.run([PY,str(P/'report.py')],check=True)
   write(P/'status.json',dict(stage='testing_complete',complete=True,total=len(tasks),unix=time.time()))
  except Exception:
   error=traceback.format_exc();write(P/'status.json',dict(stage='failed',error=error,unix=time.time()));print(error,flush=True)
  finally:
   monitor.terminate();monitor.wait()
   resume()
  if error:raise RuntimeError(error)
if __name__=='__main__':main()
