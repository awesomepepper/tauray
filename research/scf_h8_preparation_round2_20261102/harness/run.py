import os,sys,time,subprocess,json,argparse,hashlib
from pathlib import Path
P=Path(__file__).resolve().parent;OLD=Path('/data2/syq/stereo-oidn-h8-optimized-fullframe-20261102')
R=Path('/data2/syq/code/tauray-stereo-oidn-rig-replay-data');PY='/data3/syq/mono-oidn-official-20260918/env/bin/python'
UUID='GPU-9b007ef7-fb93-d395-3913-b87617b626b3'
def write(p,d):p.write_text(json.dumps(d,indent=2)+'\n')
def task(scene,pose,mode,group):
 out=P/'live'/group/f'{scene}-{pose}-{mode}'
 if (out/'complete.json').exists():return
 out.mkdir(parents=True,exist_ok=False);sock=str(P/f's{os.getpid()}.sock')
 env=dict(os.environ,CUDA_VISIBLE_DEVICES=UUID,PYTHONDONTWRITEBYTECODE='1',NUMPY_MADVISE_HUGEPAGE='0',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1')
 env.pop('SCF_WORKER_CPUS',None)
 if mode=='affinity':env['SCF_WORKER_CPUS']='8,9,10,11'
 if mode=='threads1':env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
 env.pop('TAURAY_SCF_SOCKET',None);worker=None
 try:
  with (out/'worker.log').open('w') as f:
   worker=subprocess.Popen([PY,str(P/'worker.py'),'--socket',sock,'--output',str(out),'--mode',mode],cwd=R,env=env,stdout=f,stderr=subprocess.STDOUT)
   for _ in range(1800):
    if Path(sock).exists():break
    assert worker.poll() is None,'worker startup failure';time.sleep(.1)
   else:raise TimeoutError('startup')
   cmd=json.loads((OLD/'live'/f'{scene}-{pose}-scf-h8-wide'/'command.json').read_text())['command']
   cmd=[('--frames=120' if v.startswith('--frames=') else '--headless='+str(out/'eye_') if v.startswith('--headless=') else '--timing-output='+str(out/'vulkan-timing.log') if v.startswith('--timing-output=') else v) for v in cmd]
   env.update(TAURAY_SCF_SOCKET=sock,TAURAY_FRAME_TIMING=str(out/'frame-timing.jsonl'))
   write(out/'command.json',dict(command=cmd,mode=mode,uuid=UUID,renderer_sha256=hashlib.sha256(Path(cmd[0]).read_bytes()).hexdigest()))
   print('START',group,scene,pose,mode,flush=True)
   with (out/'renderer.log').open('w') as log:r=subprocess.run(cmd,cwd=R,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=1800)
   assert r.returncode==0,'renderer failed: '+str(out)
   assert worker.wait(timeout=60)==0,'worker failed'
   assert len((out/'frame-timing.jsonl').read_text().splitlines())==120
   write(out/'complete.json',dict(complete=True,unix=time.time()));print('DONE',out.name,flush=True)
 finally:
  if worker and worker.poll() is None:
   worker.terminate()
   try:worker.wait(timeout=20)
   except subprocess.TimeoutExpired:worker.kill();worker.wait()
  Path(sock).unlink(missing_ok=True)
def main():
 p=argparse.ArgumentParser();p.add_argument('--group',required=True);p.add_argument('--scenes',nargs='+',default=['kitchen']);p.add_argument('--poses',nargs='+',default=['p00']);p.add_argument('--modes',nargs='+',default=['baseline','camera','raw','both']);a=p.parse_args()
 tasks=[(s,pose,m) for si,s in enumerate(a.scenes) for pose in a.poses for m in (a.modes if (si+(pose!='p00'))%2==0 else a.modes[::-1])]
 for i,(s,pose,m) in enumerate(tasks):
  if (P/'PAUSE_BENCHMARK').exists():print('PAUSED at task boundary',flush=True);return
  write(P/'status.json',dict(group=a.group,completed=i,total=len(tasks),task=[s,pose,m]));task(s,pose,m,a.group)
 write(P/'status.json',dict(group=a.group,complete=True,total=len(tasks)))
if __name__=='__main__':main()
