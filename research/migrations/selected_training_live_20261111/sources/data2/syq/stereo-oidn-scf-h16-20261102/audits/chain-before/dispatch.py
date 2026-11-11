"""Completion-gated handoff, without changing any frozen training code."""
import json,time,hashlib,fcntl,subprocess,shlex,traceback
from pathlib import Path
P=Path(__file__).resolve().parent
SOURCE=Path('/data2/syq/stereo-oidn-scf-h8-localskip-direct-20261101')
H1=Path('/data3/syq/stereo-oidn-scf-h1-20261027')
QUEUE=Path('/data2/syq/stereo-oidn-missing-off-20261101')
PY='/data3/syq/mono-oidn-official-20260918/env/bin/python'
SESSION='scf-h1-after-h8-local-direct-20261102'
GPUS=('GPU-9b007ef7-fb93-d395-3913-b87617b626b3','GPU-8042e5e1-c09e-fb70-fa5f-60b7905fb625')
read=lambda p:json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,d):
    t=p.with_suffix('.tmp');t.write_text(json.dumps(d,indent=2)+'\n');t.replace(p)
def status(stage,**kw):write(P/'status.json',dict(stage=stage,unix=time.time(),**kw))
def completed(root,name):
    if not (root/'status.json').exists() or read(root/'status.json').get('stage')!='complete':return False
    t=read(root/'on/results'/name/'status.json');e=read(root/'on/results-summary.json')
    assert t['stage']=='complete' and t['epoch']==2000 and e['complete'] and e['epoch']==2000
    digest=sha(t['checkpoint']);assert digest==t['checkpoint_sha256']==e['checkpoint']['sha256']
    assert Path(t['checkpoint']).resolve()==Path(e['checkpoint']['path']).resolve()
    for cohort,count in (('kitchen',32),('oldnoise',24),('newnoise',24),('newpose',24)):
        q=read(root/'on/evaluation/epoch-2000'/cohort/'summary.json')
        assert q['complete'] and len(q['samples'])==len(set(q['samples']))==count
        assert q['checkpoint']['sha256']==digest
        assert q['results'][name]['pairs']==count
    return True
def inactive(root):
    with (root/'worker.lock').open('a') as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);return True
        except BlockingIOError:return False
def idle():
    try:
        raw=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True,timeout=15)
        rows={p[0].strip():(int(p[1]),int(p[2])) for p in (r.split(',') for r in raw.splitlines())}
        return all(g in rows and rows[g][0]<1000 and rows[g][1]<=5 for g in GPUS),rows
    except Exception as e:return False,str(e)
def release(root,expected):
    marker=root/'PAUSE_AFTER_EPOCH';archive=root/'PAUSE_AFTER_EPOCH.released-by-chain-20261102'
    if marker.exists():
        assert sha(marker)==expected,'Pause marker changed after scheduling; honor newer request'
        assert not archive.exists();marker.rename(archive)
    else:assert archive.exists() and sha(archive)==expected,'Pause ownership is not established'
def tick():
    with (P/'dispatch.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return
        if (P/'PAUSE_AFTER_EPOCH').exists():status('paused');return
        previous=read(P/'status.json') if (P/'status.json').exists() else {}
        if previous.get('stage') in ('blocked','complete'):return
        plan=read(P/'plan.json')
        if not completed(SOURCE,'scf-h8-local-direct-on'):
            status('waiting_h8_local_direct_training_and_tests');return
        if not inactive(SOURCE):status('waiting_source_worker_exit');return
        launched=(P/'h1-launch.json').exists()
        if not completed(H1,'scf-h1-on'):
            if launched:
                if not inactive(H1):status('h1_running');return
                rc=subprocess.run(['tmux','has-session','-t',SESSION],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode
                if rc==0:status('h1_starting');return
                status('blocked',detail='H1 worker ended before training/tests completed; inspect H1 logs, no blind restart');return
            if not inactive(H1):status('waiting_existing_h1_worker');return
            available,detail=idle()
            if not available:status('waiting_gpu_before_h1',detail=detail);return
            checkpoint=H1/'on/results/scf-h1-on/latest.training.pth'
            assert sha(checkpoint)==plan['h1_checkpoint']['sha256'],'H1 checkpoint changed; review before resume'
            assert read(H1/'on/audits/approved.json')['complete']
            release(H1,plan['pause_hashes'][str(H1)])
            command=['env','PYTHONDONTWRITEBYTECODE=1','NUMPY_MADVISE_HUGEPAGE=0',PY,'-u',str(H1/'workflow.py')]
            shell='exec '+shlex.join(command)+' >> '+shlex.quote(str(P/'h1-worker.log'))+' 2>&1'
            subprocess.run(['tmux','new-session','-d','-s',SESSION,'-c',str(H1),shell],check=True)
            write(P/'h1-launch.json',dict(unix=time.time(),session=SESSION,command=command,from_epoch=1308,checkpoint=plan['h1_checkpoint']))
            status('h1_launched',from_epoch=1308,session=SESSION);return
        if not inactive(H1):status('waiting_h1_worker_exit');return
        if not (P/'queue-release.json').exists():
            available,detail=idle()
            if not available:status('waiting_gpu_before_off_queue',detail=detail);return
            release(QUEUE,plan['pause_hashes'][str(QUEUE)])
            write(P/'queue-release.json',dict(unix=time.time(),order=['h8-off','2slot-off']))
        q=read(QUEUE/'status.json')
        if q.get('stage')=='blocked':status('blocked',detail='Existing off queue blocked',queue_status=q);return
        subprocess.run([PY,str(QUEUE/'workflow.py'),'tick'],check=True)
        q=read(QUEUE/'status.json')
        status('complete' if q.get('stage')=='complete' else 'off_queue_running',queue_status=q)
if __name__=='__main__':
    try:tick()
    except Exception:
        status('blocked',error=traceback.format_exc());raise
