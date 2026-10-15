"""Persistent checked capture -> cache -> two independent formal trainings."""
from pt_common import *
from capture import authenticated
import subprocess,fcntl,traceback

def parallel(jobs):
    running=[]
    for name,args in jobs:
        path=ROOT/'logs'/f'{name}.log'
        with path.open('a') as log:p=subprocess.Popen([PY,'-u']+args,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        running.append((name,p))
    write(ROOT/'children.json',[dict(name=n,pid=p.pid) for n,p in running])
    errors=[]
    for name,p in running:
        code=p.wait()
        if code:errors.append((name,code))
    assert not errors,errors

def stage(name):
    write(ROOT/'status.json',dict(stage=name,unix=time.time(),pid=os.getpid()))
    print('STAGE',name,flush=True)

def main():
    with (ROOT/'pipeline.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);verify_sources(True)
        for r in read(ROOT/'plan.json')['assets']:authenticated(r)
        stage('pilot')
        parallel([(f'pilot-{i}',[str(ROOT/'capture.py'),'--gpu',str(i),'--pilot']) for i in range(2)])
        assert all(read(ROOT/'audits'/f'pilot-{i}.json')['complete'] for i in range(2))
        stage('numerical-audit')
        parallel([('numerical',[str(ROOT/'numerical.py')])])
        assert read(ROOT/'audits/numerical.json')['complete']
        stage('model-smoke')
        parallel([(f'smoke-{k}',[str(ROOT/'train_pt.py'),k,'--smoke']) for k in ['pa','mono-ft']])
        assert all(read(ROOT/'audits'/f'smoke-{k}.json')['complete'] for k in ['pa','mono-ft'])
        stage('full-capture-preprocessing')
        parallel([(f'capture-{i}',[str(ROOT/'capture.py'),'--gpu',str(i)]) for i in range(2)])
        stage('dataset-acceptance');verify_sources(True);states=[]
        for s in read(ROOT/'plan.json')['states']:
            m=read(cache_state(s)/'complete.json');assert m['complete'] and m['reference']['passed']
            authenticated(m['static']);static=read(m['static']['path'])
            for r in static['records']+m['colors']:authenticated(r)
            for sample in s['samples']:
                raw=read(Path(sample['raw'])/'complete.json');assert raw['sample']==sample
                for r in raw['outputs']:authenticated(r)
            states.append(record(cache_state(s)/'complete.json'))
        train=read(ROOT/'config/train.json')['samples'];test=read(ROOT/'config/test.json')['samples']
        assert len(train)==960 and len(test)==160 and not {s['state'] for s in train}&{s['state'] for s in test}
        write(ROOT/'dataset_manifest.json',dict(complete=True,train=train,test=test,states=states,
            layout='new linear RAW + official PU FP16 NPY cache; authenticated existing target/AOV/geometry',old_noisy_used=False))
        write(ROOT/'audits/ready-to-train.json',dict(complete=True,unix=time.time(),source_snapshot_sha256=sha(ROOT/'source-snapshot.json'),data_sha256=sha(ROOT/'dataset_manifest.json')))
        stage('formal-training')
        parallel([(f'formal-{k}',[str(ROOT/'train_pt.py'),k]) for k in ['pa','mono-ft']])
        assert all(read(ROOT/'formal'/(k+'-pt')/'status.json')['epoch']==400 for k in ['pa','mono-ft'])
        stage('complete')

if __name__=='__main__':
    try:main()
    except Exception as e:
        write(ROOT/'failure.json',dict(error=repr(e),traceback=traceback.format_exc(),unix=time.time()))
        stage('failed');raise
