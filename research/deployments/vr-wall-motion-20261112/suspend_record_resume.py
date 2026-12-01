import os,sys,time,json,subprocess,signal
from pathlib import Path
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[2];ROOT=REPO.parent;OUT=ROOT/'outputs/vr-wall-motion-linux-20261112';QUEUE=ROOT/'outputs/scf-lsd-sequence-20261112';ACTIVE=ROOT/'outputs/scf-h1-lsd-on-20261111'
def save(**kw):(OUT/'training-control.json').write_text(json.dumps(dict(unix=time.time(),**kw),indent=2)+'\n')
def running(pid):
 p=Path(f'/proc/{pid}/stat')
 return p.exists() and p.read_text().split()[2]!='Z'
OUT.mkdir(parents=True,exist_ok=True)
controller_pid=json.loads((QUEUE/'status.json').read_text())['pid']
flags=[QUEUE/'PAUSE',ACTIVE/'PAUSE_AFTER_EPOCH'];created=[];video=None
try:
 assert all(not p.exists() for p in flags),'An earlier pause is already present; do not overwrite its intent'
 assert Path(f'/proc/{controller_pid}/cwd').resolve()==QUEUE
 for p in flags:p.touch();created.append(p)
 save(phase='waiting_for_training_checkpoint',controller_pid=controller_pid)
 while running(controller_pid):time.sleep(5)
 paused=json.loads((ACTIVE/'results/paused.json').read_text());save(phase='recording',training_pause=paused)
 with (ROOT/'logs/vr-wall-motion-20261112.log').open('a') as log:
  video=subprocess.Popen([sys.executable,str(HERE/'run.py')],cwd=REPO,stdout=log,stderr=subprocess.STDOUT)
  code=video.wait()
 if code:raise RuntimeError(f'Video job exited {code}; training will still resume')
 save(phase='videos_complete_resuming_training',training_pause=paused)
finally:
 if video is not None and video.poll() is None:video.send_signal(signal.SIGINT);video.wait(timeout=60)
 if created:
  for p in created:p.unlink(missing_ok=True)
  while running(controller_pid):time.sleep(5)
  log=(QUEUE/'automatic-resume-motion.log').open('a')
  child=subprocess.Popen([sys.executable,'-u','sequence.py'],cwd=QUEUE,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
  save(phase='training_restart_launched',controller_pid=child.pid,video_status=json.loads((OUT/'status.json').read_text()))
