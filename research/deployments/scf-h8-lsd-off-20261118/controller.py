"""Persistent any-free-card launch, then validated single-to-dual continuation."""
import fcntl,json,os,signal,sys,time,traceback
from pathlib import Path
import control_core as c

ROOT=Path(__file__).resolve().parent
RUN=ROOT/'h8-lsd-off'
GPU0='GPU-46fa602c-5e20-1bdb-5260-8d3c6bd76bad'
GPU1='GPU-0d08d9a0-26aa-35c8-9ab3-3464a45a8633'
QUALITY=Path('/ssd8/syq/vr-quality-v2-20261116')
H16=Path('/ssd7/syq/stereo-oidn-migration/outputs/scf-h16-off-sequence-20261115')
LEASES=Path('/ssd8/syq/gpu-training-leases')
HELD={}
hardware_idle=c.idle

def alive(pid):
    try:return Path(f'/proc/{int(pid)}/stat').read_text().split()[2]!='Z'
    except (OSError,ValueError,TypeError,IndexError):return False

def reserved(uuid):
    if uuid==GPU1:
        try:
            s=c.read(QUALITY/'supervisor.json')
            return (s['quality_state'] in ('preparing','running') and
                    (alive(s.get('pid')) or alive(s.get('quality_pid'))) and
                    not (QUALITY/'GPU_RELEASED').exists())
        except (OSError,KeyError,ValueError):return True
    try:
        s=c.read(H16/'status.json')
        return s['stage']!='complete' and (alive(s.get('pid')) or alive(s.get('child_pid')))
    except (OSError,KeyError,ValueError):return True

def idle(cards,uuid):return hardware_idle(cards,uuid) and not reserved(uuid)
c.idle=idle

def claim(uuid):
    if uuid in HELD:return True
    LEASES.mkdir(exist_ok=True)
    f=(LEASES/(uuid+'.lock')).open('a')
    try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:f.close();return False
    HELD[uuid]=f
    return True

def release(uuid):
    f=HELD.pop(uuid,None)
    if f is not None:f.close()

def lease_free(uuid):
    if uuid in HELD:return True
    if not claim(uuid):return False
    release(uuid);return True

class Watch:
    def __init__(self,plan):
        self.plan=plan;self.since={u:None for u in (GPU0,GPU1)}
        self.last=-1e30;self.latest={};self.ready=False;self.ready_cards=[]
    def poll(self,force=False):
        now=time.monotonic()
        if not force and now-self.last<self.plan['check_interval_seconds']:return self.ready
        self.last=now
        try:self.latest=c.snapshot();error=None
        except Exception as e:self.latest={};error=str(e)
        reservations={u:reserved(u) for u in self.since}
        for u in self.since:
            free=hardware_idle(self.latest,u) and not reservations[u] and lease_free(u)
            self.since[u]=(now if self.since[u] is None else self.since[u]) if free else None
        elapsed={u:0 if t is None else now-t for u,t in self.since.items()}
        self.ready_cards=[u for u in self.since if self.since[u] is not None and elapsed[u]>=self.plan['continuous_idle_seconds']]
        self.ready=self.plan['gpu0_uuid'] in self.ready_cards
        row=dict(unix=time.time(),cards=self.latest,reservations=reservations,
                 continuous_idle_seconds=elapsed,ready_cards=self.ready_cards,
                 secondary_gpu=self.plan['gpu0_uuid'],dual_candidate=self.ready,
                 held_gpu_leases=list(HELD),error=error,monitor_continues_during_training=True)
        c.write(ROOT/'gpu-watch.json',row)
        with (ROOT/'gpu-checks.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        return self.ready

def paused():
    if c.STOP or (ROOT/'PAUSE').exists() or (RUN/'PAUSE_AFTER_EPOCH').exists():
        c.status('paused');return True
    return False

def run_command(cmd,world,plan,watch,label,auto=False):
    if paused():return False
    if not c.wait_devices(world,plan,watch):return False
    c.launch(cmd,RUN,world,plan,watch,label,auto_switch=auto)
    return not paused()

def preflight(plan,watch):
    if (RUN/'audits/approved.json').exists():c.audit(RUN);return True
    s=c.read(RUN/'smoke/status.json') if (RUN/'smoke/status.json').exists() else {'epoch':0}
    if s['epoch']==0:
        if not run_command(c.training_command(1,'--smoke','--end','2','--stop-after','1'),1,plan,watch,'smoke-first'):return False
    s=c.read(RUN/'smoke/status.json')
    if s['epoch']==1:
        if not run_command(c.training_command(1,'--smoke','--end','2'),1,plan,watch,'smoke-resume'):return False
    if not (RUN/'eval-smoke/summary.json').exists():
        if not run_command([sys.executable,'evaluate.py','--smoke'],1,plan,watch,'eval-smoke'):return False
    if not run_command([sys.executable,'validate_launch.py'],1,plan,watch,'validate-launch'):return False
    c.audit(RUN);return True

def try_dual(plan,watch,actual):
    secondary=plan['gpu_uuid'][1]
    if not watch.poll(force=True) or not c.ready_devices(2,plan,watch) or not claim(secondary):return False
    if not c.ready_devices(2,plan,watch):release(secondary);return False
    c.status('validating_dual',world_size=1,gpu_order=plan['gpu_uuid'])
    c.validate_dual(RUN,plan,watch,actual=actual)
    if paused():return False
    c.write(ROOT/'runtime.json',dict(world_size=2,gpu_uuid=plan['gpu_uuid'],unix=time.time(),validated=True))
    return True

def main():
    lock=(ROOT/'controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    c.ACTIVE=RUN
    for sig in (signal.SIGTERM,signal.SIGINT):signal.signal(sig,c.pause)
    for p,h in c.read(ROOT/'execution-sources.json').items():assert c.sha(p)==h,p
    assert c.read(RUN/'audits/model-tests.json')['complete']
    assert c.read(RUN/'audits/data.json')['complete']
    plan=c.read(ROOT/'plan.json');watch=Watch(plan)
    previous=c.read(ROOT/'runtime.json') if (ROOT/'runtime.json').exists() else None
    while not paused():
        watch.poll(force=True)
        candidates=watch.ready_cards
        if previous and (RUN/'results/latest.training.pth').exists():
            candidates=[previous['gpu_uuid'][0]] if previous['gpu_uuid'][0] in candidates else []
        if candidates and claim(candidates[0]):break
        c.status('waiting_for_free_gpu',cards=watch.latest,ready_cards=watch.ready_cards,check_interval_seconds=plan['check_interval_seconds'])
        time.sleep(plan['check_interval_seconds'])
    else:return
    primary=candidates[0];plan['gpu_uuid']=[primary,GPU1 if primary==GPU0 else GPU0];plan['gpu0_uuid']=plan['gpu_uuid'][1]
    watch.plan=plan
    c.write(ROOT/'selected-devices.json',dict(primary=primary,secondary=plan['gpu_uuid'][1],unix=time.time()))
    if not preflight(plan,watch):return
    world=1
    if (RUN/'results/status.json').exists():world=c.read(RUN/'results/status.json')['world_size']
    if world==2:
        # Restart a dual job only with both its cards available and leased.
        while not paused():
            if watch.poll(force=True) and c.ready_devices(2,plan,watch) and claim(plan['gpu_uuid'][1]):break
            c.status('waiting_for_dual_resume');time.sleep(plan['check_interval_seconds'])
        else:return
    elif not c.complete(RUN) and try_dual(plan,watch,actual=(RUN/'results/latest.training.pth').exists()):world=2
    c.write(ROOT/'runtime.json',dict(world_size=world,gpu_uuid=plan['gpu_uuid'],unix=time.time()))
    while not c.complete(RUN):
        if paused():return
        assert world in c.audit(RUN)['world_sizes']
        (RUN/'AUTO_DUAL_AFTER_EPOCH').unlink(missing_ok=True)
        if not run_command(c.training_command(world),world,plan,watch,'train-single' if world==1 else 'train-dual',auto=(world==1)):return
        if c.complete(RUN):break
        if world==1 and (RUN/'AUTO_DUAL_AFTER_EPOCH').exists():
            if try_dual(plan,watch,actual=True):world=2
            (RUN/'AUTO_DUAL_AFTER_EPOCH').unlink(missing_ok=True)
        else:raise RuntimeError('Trainer exited before epoch2000 without an authorized transition')
    if paused():return
    if not (RUN/'evaluation/epoch-2000/summary.json').exists():
        if not run_command([sys.executable,'evaluate.py'],1,plan,watch,'evaluate'):return
    ev=c.read(RUN/'evaluation/epoch-2000/summary.json')
    assert ev['complete'] and set(ev['results'])=={'kitchen','oldnoise','newnoise','newpose'}
    assert ev['protocol']['checkpoint']['sha256']==c.read(RUN/'results/status.json')['checkpoint_sha256']
    c.status('complete',completed=['h8-lsd-off'])

if __name__=='__main__':
    try:main()
    except BlockingIOError:sys.exit('Another H8 controller owns this queue.')
    except Exception:
        error=traceback.format_exc();c.status('failed',error=error);print(error,flush=True);raise
    finally:
        for u in list(HELD):release(u)
