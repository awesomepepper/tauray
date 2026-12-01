"""Persistent restartable worker; no execution deadline; explicit stop respected."""
import subprocess,signal,sys
from common import *
child=None;stopping=False
def stop(signum,*_):
    global stopping
    stopping=True
    if child is not None and child.poll() is None:child.send_signal(signum)

def main():
    global child
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    failures=0
    while not stopping:
        with (OUT/'adaptive-quality.log').open('a') as log:
            child=subprocess.Popen([PY,'-u',str(HERE/'adaptive_run.py')],cwd=REPO,stdout=log,stderr=subprocess.STDOUT)
            write(OUT/'adaptive-worker.json',dict(pid=child.pid,service_pid=os.getpid(),unix=time.time(),execution_timeout=None))
            code=child.wait()
        if stopping:return 128+signal.SIGTERM
        if code==0:
            assert read(OUT/'summary.json')['reference_sufficient']
            return 0
        failures+=1
        last=read(OUT/'status.json')
        event=dict(unix=time.time(),exit_code=code,attempt=failures,last_status=last)
        with (OUT/'adaptive-restarts.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')
        status('retry_wait',failure=event,retry_delay_seconds=60,execution_timeout=None)
        for _ in range(60):
            if stopping:return 128+signal.SIGTERM
            time.sleep(1)
    return 128+signal.SIGTERM

if __name__=='__main__':sys.exit(main())
