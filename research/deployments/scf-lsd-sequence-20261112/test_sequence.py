"""Exercise transition, resume and pause/failure handling without GPU jobs."""
import importlib.util
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

ROOT=Path('/ssd7/syq/stereo-oidn-migration/outputs/scf-lsd-sequence-20261112')
spec=importlib.util.spec_from_file_location('queue_under_test',ROOT/'sequence.py')
q=importlib.util.module_from_spec(spec);spec.loader.exec_module(q)


def scenario(mode):
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        root=Path(tmp);events=[];stages=[]
        for i in range(4):
            r=root/f'run{i}';(r/'audits').mkdir(parents=True);(r/'results').mkdir();(r/'logs').mkdir()
            q.write(r/'config.json',dict(reuse='on' if i<2 else 'off',source_scale=1+i%2,epochs=2000))
            q.write(r/'audits/sources.json',dict(files={}))
            q.write(r/'audits/approved.json',dict(complete=True,world_size=2,sources=dict(sha256=q.sha(r/'audits/sources.json'))))
            stages.append(dict(name=f'run{i}',run=str(r),reuse='on' if i<2 else 'off',scale=1+i%2,
                               epochs=2000,allow_world_size_change=i==0,audit_data_on_entry=i>0,tmp_dir='/tmp'))
        q.write(root/'plan.json',dict(stages=stages,gpu_uuid=['GPU-a','GPU-b']))
        q.write(root/'execution-sources.json',{})

        def finish(r):
            cp=r/'results/epoch-2000.pth';cp.write_bytes(b'fixture checkpoint')
            q.write(r/'results/status.json',dict(epoch=2000,stage='complete',world_size=2,
                  global_pair_batch=8,ranks=[dict(model_sha256='same')]*2,checkpoint=str(cp),checkpoint_sha256=q.sha(cp)))

        def evaluate(r):
            path=r/'evaluation/epoch-2000';path.mkdir(parents=True)
            q.write(path/'summary.json',dict(complete=True,results={k:{} for k in ('kitchen','oldnoise','newnoise','newpose')},
                  protocol=dict(checkpoint=dict(sha256=q.read(r/'results/status.json')['checkpoint_sha256']))))

        if mode=='resume':finish(root/'run0');evaluate(root/'run0')

        def command(cmd,r,env,label):
            events.append((r.name,label))
            assert env['CUDA_VISIBLE_DEVICES']=='GPU-a,GPU-b'
            if label=='train-dual':
                if mode=='failure' and r.name=='run1':raise RuntimeError('simulated child failure')
                if mode=='pause':
                    q.write(r/'results/status.json',dict(epoch=221,stage='paused'));return
                finish(r)
            elif label=='evaluate':evaluate(r)

        with patch.object(q,'ROOT',root),patch.object(q,'ACTIVE',None),patch.object(q,'STOP',False),\
             patch.object(q,'gpu_processes',return_value=[]),patch.object(q,'run_command',side_effect=command):
            if mode=='failure':
                try:q.main()
                except RuntimeError as e:assert str(e)=='simulated child failure'
                else:raise AssertionError('failure was ignored')
                assert not any(r in ('run2','run3') for r,_ in events)
            else:
                q.main();s=q.read(root/'status.json')
                if mode=='pause':
                    assert s['stage']=='paused' and events==[('run0','train-dual')]
                else:
                    assert s['stage']=='complete' and s['completed']==[f'run{i}' for i in range(4)]
                    trained=[r for r,label in events if label=='train-dual']
                    assert trained==[f'run{i}' for i in range(1 if mode=='resume' else 0,4)]
                    for i in range(3):
                        if (f'run{i}','evaluate') in events:
                            assert events.index((f'run{i}','evaluate'))<events.index((f'run{i+1}','train-dual'))
        return dict(mode=mode,passed=True,events=events)


if __name__=='__main__':
    rows=[scenario(mode) for mode in ('normal','resume','pause','failure')]
    q.write(ROOT/'controller-tests.json',dict(complete=True,scenarios=rows))
    print('Controller order, evaluation gate, resume, pause, failure tests passed')
