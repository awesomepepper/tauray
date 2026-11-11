"""After testing, archive complete PA training state and release its reserved memory."""
from high_common import *
import signal
PA=Path('/data2/syq/stereo-oidn-pa-ablation-20261007')
def main():
    assert read(EXPORT/'status.json')['stage']=='complete'
    assert not (ROOT/'pa-released.json').exists()
    paused=read(EXPORT/'paused.json');assert len(paused)==2
    output={}
    for name,j in paused.items():
        s=j['status'];pid=j['pgid']
        assert os.getpgid(pid)==pid and b'controller.py' in Path(f'/proc/{pid}/cmdline').read_bytes()
        assert Path(f"/proc/{s['pid']}/stat").read_text().split()[2]=='T'
        src=PA/'results'/name/'latest.training.pth'
        state=torch.load(src,map_location='cpu',weights_only=True)
        assert state['epoch']==s['epoch'] and state['model_sha256']==s['model_sha256']
        assert all(k in state for k in ('optimizer','scheduler','scaler','cpu_rng','cuda_rng'))
        dest=ROOT/'pa-resume'/f"{name}-epoch{s['epoch']:04d}.training.pth"
        dest.parent.mkdir(exist_ok=True);assert not dest.exists();shutil.copy2(src,dest)
        assert sha(dest)==sha(src)
        output[name]=dict(epoch=s['epoch'],backup=record(dest),original=record(src),pgid=pid,job=j['job'])
    write(ROOT/'pa-resume-backups.json',output)
    for name,j in paused.items():
        pid=j['pgid'];os.killpg(pid,signal.SIGTERM);os.killpg(pid,signal.SIGCONT)
    deadline=time.time()+60
    while time.time()<deadline:
        running=[]
        for j in paused.values():
            pid=j['status']['pid'];f=Path(f'/proc/{pid}/stat')
            if f.exists() and f.read_text().split()[2]!='Z':running.append(pid)
        if not running:break
        time.sleep(.5)
    assert not running,running
    write(ROOT/'pa-released.json',dict(complete=True,backups=output,unix=time.time(),reason='user-approved High-FT priority; PA resumes from exact full state'))
    print('PA GPU memory released; all full-state backups verified',flush=True)
if __name__=='__main__':main()
