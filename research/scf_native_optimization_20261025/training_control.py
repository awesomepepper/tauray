import json,time,hashlib,subprocess,sys
from pathlib import Path
P=Path(__file__).resolve().parent
T=Path('/data3/syq/stereo-oidn-scf-h2-20261024')
PY='/data3/syq/mono-oidn-official-20260918/env/bin/python'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,d):p.write_text(json.dumps(d,indent=2)+'\n')
def alive(pid):
    p=Path(f'/proc/{pid}/cmdline')
    return p.exists() and str(T/'workflow.py').encode() in p.read_bytes()
def pause():
    job=read(T/'worker.json');deadline=time.time()+600
    while time.time()<deadline:
        f=T/'on/results/scf-h2-on/paused.json'
        if f.exists() and not alive(job['pid']):
            s=read(f);assert sha(s['checkpoint']['path'])==s['checkpoint']['sha256']
            write(P/'training-paused.json',dict(job=job,paused=s,status=read(T/'on/results/scf-h2-on/status.json'),unix=time.time()))
            print('PAUSED',s['epoch'],flush=True);return
        time.sleep(2)
    raise TimeoutError('Training did not pause')
def resume():
    prior=read(P/'training-paused.json');assert not alive(prior['job']['pid'])
    marker=T/'PAUSE_AFTER_EPOCH';assert 'SCF native-inspired optimization 20261025' in marker.read_text()
    assert read(T/'worker.json')==prior['job']
    (T/'worker.json').rename(P/'training-worker-before.json')
    marker.unlink()
    subprocess.run([PY,str(T/'workflow.py'),'tick'],check=True)
    write(P/'training-resumed.json',dict(job=read(T/'worker.json'),from_epoch=prior['paused']['epoch'],unix=time.time()))
    print('RESUME DISPATCHED',flush=True)
if __name__=='__main__':globals()[sys.argv[1]]()
