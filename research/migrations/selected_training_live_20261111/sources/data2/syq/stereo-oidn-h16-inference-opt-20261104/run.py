import os, sys, json, subprocess, time, hashlib, argparse
from pathlib import Path
P=Path(__file__).resolve().parent;R=Path('/data2/syq/code/tauray-stereo-oidn-rig-replay-data')
OLD=Path('/data2/syq/stereo-oidn-h8-optimized-fullframe-20261102')
PY='/data3/syq/mono-oidn-official-20260918/env/bin/python'
UUID='GPU-9b007ef7-fb93-d395-3913-b87617b626b3'
def write(p,d):p.write_text(json.dumps(d,indent=2)+'\n')
def task(scene,model,mode,group,pose):
 out=P/'live'/group/f'{scene}-{pose}-{model}-{mode}'
 if (out/'complete.json').exists():return True
 out.mkdir(parents=True,exist_ok=False);sock=str(P/f's{os.getpid()}.sock');worker=None
 env=dict(os.environ,CUDA_VISIBLE_DEVICES=UUID,SCF_BENCH_MODEL=model,PYTHONDONTWRITEBYTECODE='1',NUMPY_MADVISE_HUGEPAGE='0',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1')
 env.pop('TAURAY_SCF_SOCKET',None)
 try:
  with (out/'worker.log').open('w') as f:
   worker=subprocess.Popen([PY,str(P/'worker.py'),'--socket',sock,'--output',str(out),'--mode',mode,'--scene',scene,'--pose',pose],cwd=R,env=env,stdout=f,stderr=subprocess.STDOUT)
   for _ in range(1800):
    if Path(sock).exists():break
    assert worker.poll() is None,'worker startup failure';time.sleep(.1)
   else:raise TimeoutError('worker startup')
   cmd=json.loads((OLD/'live'/f'{scene}-{pose}-scf-h8-wide'/'command.json').read_text())['command']
   cmd=[('--frames=112' if v.startswith('--frames=') else '--headless='+str(out/'eye_') if v.startswith('--headless=') else '--timing-output='+str(out/'vulkan-timing.log') if v.startswith('--timing-output=') else v) for v in cmd]
   env.update(TAURAY_SCF_SOCKET=sock,TAURAY_FRAME_TIMING=str(out/'frame-timing.jsonl'))
   write(out/'command.json',dict(command=cmd,uuid=UUID,model=model,mode=mode,renderer_sha256=hashlib.sha256(Path(cmd[0]).read_bytes()).hexdigest(),gpu1_training_not_paused=True))
   print('START',out.name,flush=True)
   with (out/'renderer.log').open('w') as log:r=subprocess.run(cmd,cwd=R,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=1800)
   assert r.returncode==0,'renderer failed';assert worker.wait(timeout=60)==0,'worker failed'
   assert len((out/'frame-timing.jsonl').read_text().splitlines())==112
   write(out/'complete.json',dict(complete=True,unix=time.time()));print('DONE',out.name,flush=True);return True
 except Exception as e:
  write(out/'failed.json',dict(error=str(e),unix=time.time()));print('FAILED',out.name,str(e),flush=True);return False
 finally:
  if worker and worker.poll() is None:
   worker.terminate()
   try:worker.wait(timeout=20)
   except subprocess.TimeoutExpired:worker.kill();worker.wait()
  Path(sock).unlink(missing_ok=True)
def main():
 p=argparse.ArgumentParser();p.add_argument('--group',required=True);p.add_argument('--scenes',nargs='+',default=['kitchen']);p.add_argument('--models',nargs='+',default=['h16','h16-local','mono','h4','h4-local-direct','h4-local-residual','h8','h8-local']);p.add_argument('--modes',nargs='+',default=['optimized']);p.add_argument('--pose',default='p00');a=p.parse_args()
 tasks=[(s,m,v) for i,s in enumerate(a.scenes) for m in (a.models if i%2==0 else a.models[::-1]) for v in a.modes];failures=[]
 with (P/f'{a.group}-gpu-telemetry.csv').open('w') as tf:
  monitor=subprocess.Popen(['nvidia-smi','--query-gpu=timestamp,index,uuid,utilization.gpu,memory.used,power.draw,clocks.sm,temperature.gpu','--format=csv','-l','2'],stdout=tf,stderr=subprocess.STDOUT)
  try:
   for i,(s,m,v) in enumerate(tasks):
    write(P/f'{a.group}-status.json',dict(completed=i,total=len(tasks),task=[s,m,v],failures=failures))
    if not task(s,m,v,a.group,a.pose):failures.append([s,m,v])
   write(P/f'{a.group}-status.json',dict(complete=not failures,finished=True,total=len(tasks),failures=failures))
  finally:monitor.terminate();monitor.wait()
if __name__=='__main__':main()
