#!/usr/bin/env python3
"""Run the matched kitchen protocol sequentially on one target GPU.

Only subprocesses created here are terminated. Never signal archived task IDs.
"""
import argparse,fcntl,hashlib,json,os,subprocess,sys,time
from pathlib import Path
REPO=Path(__file__).resolve().parents[1];ROOT=REPO.parent
DEP=REPO/'research/deployments/rtx4090';BENCH=REPO/'research/deployments/rtx4090-benchmark'

def write(p,v):p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--models',nargs='+');p.add_argument('--gpu',default='GPU-46fa602c-5e20-1bdb-5260-8d3c6bd76bad');a=p.parse_args()
 inventory=json.loads((REPO/'research/migrations/selected_training_live_20261111/inventory.json').read_text());names=[m['name'] for m in inventory['models']]+['official-weights','rt-fast','rt-balanced','rt-high']
 models=a.models or names;assert all(m in names for m in models)
 a.output.mkdir(parents=True,exist_ok=True)
 lock=(ROOT/'outputs/gpu-benchmark.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 original=DEP/'data3/syq/stereo-oidn-h2-inference-opt-20261105/live/kitchen-p00-h2/command.json'
 template=json.loads(original.read_text())['command'];status=[]
 monitor=None
 try:
  telemetry=(a.output/'gpu-telemetry.csv').open('a')
  monitor=subprocess.Popen(['nvidia-smi','--query-gpu=timestamp,index,uuid,utilization.gpu,memory.used,power.draw,clocks.sm,temperature.gpu','--format=csv','-l','2'],stdout=telemetry,stderr=subprocess.STDOUT)
  for model in models:
   out=a.output/('kitchen-p00-'+model)
   if (out/'complete.json').exists():status.append(dict(model=model,passed=True,reused=True));continue
   for idle_poll in range(30):
    gpu=subprocess.check_output(['nvidia-smi','-i',a.gpu,'--query-gpu=utilization.gpu,memory.used','--format=csv,noheader,nounits'],text=True).strip().split(',')
    if int(gpu[0])<=5 and int(gpu[1])<=256:break
    time.sleep(1)
   else:raise RuntimeError('GPU busy; exclusive timing requires a free GPU. No external job was signaled.')
   out.mkdir(exist_ok=False);sock=ROOT/'tmp'/f'live-{os.getpid()}.sock';children=[]
   env=dict(os.environ,CUDA_VISIBLE_DEVICES=a.gpu,SCF_BENCH_MODEL=model if not model.startswith('rt-') else 'scf-h16-on',TAURAY_SCF_SOCKET=str(sock),TAURAY_FRAME_TIMING=str(out/'frame-timing.jsonl'))
   try:
    with (out/'worker.log').open('w') as wlog:
     worker=subprocess.Popen([sys.executable,str(BENCH/'worker.py'),'--socket',str(sock),'--output',str(out),'--model',model,'--scene','kitchen'],cwd=REPO,env=env,stdout=wlog,stderr=subprocess.STDOUT);children.append(worker)
     for _ in range(1800):
      if sock.exists():break
      if worker.poll() is not None:raise RuntimeError('Worker startup failed')
      time.sleep(.1)
     else:raise TimeoutError('Worker startup timed out')
     command=list(template);command[0]=str(ROOT/'build/renderer/tauray')
     command=[('--headless='+str(out/'eye_') if v.startswith('--headless=') else '--timing-output='+str(out/'vulkan-timing.log') if v.startswith('--timing-output=') else v) for v in command]
     reuse='off' if model.endswith('-off') else 'on'
     if reuse=='off':command=[v.replace('stereo-restir-v2.1-reuse-on','stereo-restir-v2.1-reuse-off') for v in command]
     write(out/'command.json',dict(command=command,model=model,reuse=reuse,gpu_uuid=a.gpu,source_command=str(original),renderer_sha256=hashlib.sha256(Path(command[0]).read_bytes()).hexdigest(),protocol=dict(warmup=16,headline_frames=80,event_frames=16,cupti_frames=4,eyes=2)))
     print('START',model,flush=True)
     with (out/'renderer.log').open('w') as log:
      renderer=subprocess.Popen(command,cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT);children.append(renderer)
      if renderer.wait(timeout=1800):raise RuntimeError('Renderer failed')
     if worker.wait(timeout=60):raise RuntimeError('Worker failed')
     assert len((out/'frame-timing.jsonl').read_text().splitlines())==116
     write(out/'complete.json',dict(complete=True,frames=116,unix=time.time()));status.append(dict(model=model,passed=True));print('PASS',model,flush=True)
   except Exception as e:
    write(out/'failed.json',dict(error=str(e),unix=time.time()));status.append(dict(model=model,passed=False,error=str(e)));print('FAIL',model,str(e),flush=True)
   finally:
    for child in reversed(children):
     if child.poll() is None:
      child.terminate()
      try:child.wait(timeout=20)
      except subprocess.TimeoutExpired:child.kill();child.wait()
    sock.unlink(missing_ok=True)
    write(a.output/'status.json',dict(models=status,finished=False))
  write(a.output/'status.json',dict(models=status,finished=True,complete=all(x['passed'] for x in status)))
 finally:
  if monitor:monitor.terminate();monitor.wait();telemetry.close()
 if not all(x['passed'] for x in status):raise SystemExit(1)
if __name__=='__main__':main()
