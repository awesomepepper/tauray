#!/usr/bin/env python3
"""Run the source server's seven-scene p00 protocol serially on one GPU.

Only subprocesses created here are terminated. Never signal archived task IDs.
"""
import argparse,fcntl,hashlib,json,os,shutil,subprocess,sys,time
from pathlib import Path
REPO=Path(__file__).resolve().parents[1];ROOT=REPO.parent
DEP=REPO/'research/deployments/rtx4090';BENCH=REPO/'research/deployments/rtx4090-benchmark'
SCENES=['kitchen','bathroom','living-room-2','modern-hall','staircase','bathroom2','living-room']
PROTOCOL=dict(warmup=16,headline_frames=80,event_frames=16,cupti_frames=4,eyes=2)
def read(p):return json.loads(p.read_text())
def write(p,v):
 q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n');q.replace(p)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def command_for(scene,model,out):
 original=DEP/f'data3/syq/stereo-oidn-h2-inference-opt-20261105/live/{scene}-p00-h2/command.json'
 template=read(original)['command'];command=list(template);command[0]=str(ROOT/'build/renderer/tauray')
 command=[('--headless='+str(out/'eye_') if v.startswith('--headless=') else '--timing-output='+str(out/'vulkan-timing.log') if v.startswith('--timing-output=') else v) for v in command]
 reuse='off' if model.endswith('-off') else 'on'
 if reuse=='off':command=[v.replace('stereo-restir-v2.1-reuse-on','stereo-restir-v2.1-reuse-off') for v in command]
 assert '--restir.temporal-reuse=on' in command
 assert '--frames=116' in command and '--width=1680' in command and '--height=1760' in command
 replay=next(v.split('=',1)[1] for v in command if v.startswith('--stereo-camera-replay='))
 assert Path(replay).is_file() and Path(command[-1]).is_file()
 assert Path(replay).parent.name==scene
 return command,original,reuse

def normalized(command):return [v for v in command if not v.startswith(('--headless=','--timing-output='))]

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--output',type=Path,required=True);p.add_argument('--models',nargs='+')
 p.add_argument('--scenes',nargs='+',choices=SCENES,default=SCENES)
 p.add_argument('--gpu',default='GPU-46fa602c-5e20-1bdb-5260-8d3c6bd76bad')
 p.add_argument('--reuse-from',type=Path);p.add_argument('--refresh-profile-models',nargs='*',default=[]);p.add_argument('--retry-failed',action='store_true');p.add_argument('--plan-only',action='store_true');a=p.parse_args()
 inventory=read(REPO/'research/migrations/selected_training_live_20261111/inventory.json')
 names=[m['name'] for m in inventory['models']]+['official-weights','rt-fast','rt-balanced','rt-high']
 models=a.models or names;assert all(m in names for m in models)
 assert len(set(models))==len(models) and len(set(a.scenes))==len(a.scenes)
 a.output=a.output.resolve();a.output.mkdir(parents=True,exist_ok=True)
 # Rotate method order between scenes, as on the source server.
 tasks=[(scene,model) for i,scene in enumerate(a.scenes) for model in models[i%len(models):]+models[:i%len(models)]]
 renderer_sha=sha(ROOT/'build/renderer/tauray')
 for scene,model in tasks:command_for(scene,model,a.output/f'{scene}-p00-{model}')
 manifest=dict(scenes=a.scenes,models=models,cases=[dict(scene=s,model=m) for s,m in tasks],total=len(tasks),gpu_uuid=a.gpu,protocol=PROTOCOL,renderer_sha256=renderer_sha,source_files={str(f):sha(f) for f in [Path(__file__),BENCH/'worker.py',BENCH/'experiment.py',REPO/'tools/tune_rtx4090_convolutions.py',REPO/'research/stereo_oidn/stereo_oidn/inference_same_scale.py']})
 if a.plan_only:print(json.dumps(manifest,indent=2));return
 lock=(ROOT/'outputs/gpu-benchmark.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 if (a.output/'matrix.json').exists():
  previous=read(a.output/'matrix.json')
  assert previous['cases']==manifest['cases'] and previous['gpu_uuid']==a.gpu,'Use the same matrix when resuming'
 write(a.output/'matrix.json',manifest);status=[];monitor=None
 def progress(current=None,finished=False):write(a.output/'status.json',dict(cases=status,current=current,total=len(tasks),finished=finished,complete=finished and len(status)==len(tasks) and all(x['passed'] for x in status),unix=time.time()))
 try:
  telemetry=(a.output/'gpu-telemetry.csv').open('a')
  monitor=subprocess.Popen(['nvidia-smi','--query-gpu=timestamp,index,uuid,utilization.gpu,memory.used,power.draw,clocks.sm,temperature.gpu','--format=csv','-l','2'],stdout=telemetry,stderr=subprocess.STDOUT)
  for scene,model in tasks:
   out=a.output/f'{scene}-p00-{model}';command,original,reuse=command_for(scene,model,out)
   record=dict(scene=scene,model=model)
   if not out.exists() and a.reuse_from:
    source=a.reuse_from/out.name
    if (source/'complete.json').exists() and model not in a.refresh_profile_models:
     old=read(source/'command.json')
     assert old['gpu_uuid']==a.gpu and old['renderer_sha256']==renderer_sha and old['protocol']==PROTOCOL
     assert normalized(old['command'])==normalized(command),'Reused case has different renderer settings'
     assert len((source/'frame-timing.jsonl').read_text().splitlines())==116
     shutil.copytree(source,out);write(out/'reused-from.json',dict(path=str(source.resolve()),complete_sha256=sha(source/'complete.json'),command_sha256=sha(source/'command.json')))
   if (out/'complete.json').exists():
    status.append(dict(**record,passed=True,reused=True));progress();continue
   if out.exists():
    if not a.retry_failed:raise RuntimeError(f'Incomplete case {out}; use --retry-failed to preserve it and retry')
    archived=a.output/'failed-attempts';archived.mkdir(exist_ok=True);out.rename(archived/(out.name+'-'+str(time.time_ns())))
   for idle_poll in range(30):
    gpu=subprocess.check_output(['nvidia-smi','-i',a.gpu,'--query-gpu=utilization.gpu,memory.used','--format=csv,noheader,nounits'],text=True).strip().split(',')
    if int(gpu[0])<=5 and int(gpu[1])<=256:break
    time.sleep(1)
   else:raise RuntimeError('GPU busy; exclusive timing requires a free GPU. No external job was signaled.')
   out.mkdir(exist_ok=False);sock=ROOT/'tmp'/f'live-{os.getpid()}.sock';children=[]
   env=dict(os.environ,CUDA_VISIBLE_DEVICES=a.gpu,SCF_BENCH_MODEL=model if not model.startswith('rt-') else 'scf-h16-on',TAURAY_SCF_SOCKET=str(sock),TAURAY_FRAME_TIMING=str(out/'frame-timing.jsonl'))
   progress(record)
   try:
    write(out/'command.json',dict(command=command,**record,reuse=reuse,gpu_uuid=a.gpu,source_command=str(original),renderer_sha256=renderer_sha,protocol=PROTOCOL))
    print('START',scene,model,flush=True)
    with (out/'worker.log').open('w') as wlog:
     worker=subprocess.Popen([sys.executable,str(BENCH/'worker.py'),'--socket',str(sock),'--output',str(out),'--model',model,'--scene',scene],cwd=REPO,env=env,stdout=wlog,stderr=subprocess.STDOUT);children.append(worker)
     for _ in range(1800):
      if sock.exists():break
      if worker.poll() is not None:raise RuntimeError('Worker startup failed')
      time.sleep(.1)
     else:raise TimeoutError('Worker startup timed out')
     with (out/'renderer.log').open('w') as log:
      renderer=subprocess.Popen(command,cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT);children.append(renderer)
      if renderer.wait(timeout=1800):raise RuntimeError('Renderer failed')
     if worker.wait(timeout=60):raise RuntimeError('Worker failed')
     assert len((out/'frame-timing.jsonl').read_text().splitlines())==116
     write(out/'complete.json',dict(complete=True,frames=116,unix=time.time()));status.append(dict(**record,passed=True));print('PASS',scene,model,flush=True)
   except Exception as e:
    write(out/'failed.json',dict(error=str(e),unix=time.time()));status.append(dict(**record,passed=False,error=str(e)));print('FAIL',scene,model,str(e),flush=True)
   finally:
    for child in reversed(children):
     if child.poll() is None:
      child.terminate()
      try:child.wait(timeout=20)
      except subprocess.TimeoutExpired:child.kill();child.wait()
    sock.unlink(missing_ok=True);progress()
  assert all(sha(Path(f))==h for f,h in manifest['source_files'].items()),'Benchmark source changed during run'
  progress(finished=True)
 finally:
  if monitor:monitor.terminate();monitor.wait();telemetry.close()
 if not all(x['passed'] for x in status):raise SystemExit(1)
if __name__=='__main__':main()
