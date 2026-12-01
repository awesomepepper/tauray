"""No CUDA used: test hidden workload detection and actual orchestration."""
import importlib.util,json,tempfile
from pathlib import Path
from unittest.mock import patch

DEP=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('controller_tested',DEP/'controller.py')
c=importlib.util.module_from_spec(spec);spec.loader.exec_module(c)
OUT=Path('/ssd7/syq/stereo-oidn-migration/outputs/scf-h16-off-sequence-20261115')


def detection():
    def card(mem=1,util=0,pids=None):return {'GPU0':dict(memory_mib=mem,utilization=util,pids=pids or [])}
    assert not c.idle(card(4560,0),'GPU0'),'Invisible PID must not imply idle'
    assert not c.idle(card(1,50),'GPU0')
    assert not c.idle(card(1,0,[123]),'GPU0')
    assert not c.idle({},'GPU0')
    with tempfile.TemporaryDirectory(dir=OUT) as temp,patch.object(c,'ROOT',Path(temp)):
        watch=c.Watch(dict(gpu0_uuid='GPU0',check_interval_seconds=60,continuous_idle_seconds=600))
        for now,data,expected in [(0,card(4560,70),False),(60,card(),False),(659,card(),False),
                                  (660,card(),True),(720,card(5000,0),False),(780,card(),False),(1380,card(),True)]:
            with patch.object(c.time,'monotonic',return_value=now),patch.object(c,'snapshot',return_value=data):
                assert watch.poll(force=True)==expected
        with patch.object(c.time,'monotonic',return_value=1440),patch.object(c,'snapshot',side_effect=RuntimeError('driver absent')):
            assert not watch.poll(force=True) and watch.since is None


def workflow(mode):
    with tempfile.TemporaryDirectory(dir=OUT) as temp:
        root=Path(temp);events=[];train_calls={};worlds={};done=set()
        names=['h16-off','h16-lsd-off']
        for n in names:
            (root/n/'results').mkdir(parents=True);(root/n/'logs').mkdir();worlds[n]=[1]
        c.write(root/'execution-sources.json',{})
        c.write(root/'plan.json',dict(stages=names,gpu_uuid=['GPU1','GPU0'],gpu0_uuid='GPU0',tmp_dirs={n:'/tmp' for n in names},check_interval_seconds=60,continuous_idle_seconds=600))
        class Watch:
            latest={}
            def __init__(self,*_):pass
            def poll(self,force=False):return mode=='stage_boundary'
        def complete(run):return run.name in done
        def launch(cmd,run,world,plan,watch,label,auto_switch=False):
            events.append((run.name,label,world));assert (world==1) if label=='train-single' else True
            if label.startswith('train-'):
                train_calls[run.name]=train_calls.get(run.name,0)+1
                if mode=='failure' and run.name==names[0]:raise RuntimeError('training failed')
                if mode=='pause':(run/'PAUSE_AFTER_EPOCH').touch();return
                if mode=='migrate' and run.name==names[0] and train_calls[run.name]==1:
                    assert auto_switch and world==1;(run/'AUTO_DUAL_AFTER_EPOCH').touch();return
                done.add(run.name);c.write(run/'results/status.json',dict(checkpoint_sha256='final',epoch=2000))
            elif label=='evaluate':
                p=run/'evaluation/epoch-2000';p.mkdir(parents=True)
                c.write(p/'summary.json',dict(complete=True,results={k:{} for k in ('kitchen','oldnoise','newnoise','newpose')},protocol=dict(checkpoint=dict(sha256='final'))))
        def validate(run,plan,watch,actual):
            events.append((run.name,'validate-actual' if actual else 'validate-smoke',2));worlds[run.name]=[1,2]
        with patch.object(c,'ROOT',root),patch.object(c,'ACTIVE',None),patch.object(c,'STOP',False),\
             patch.object(c,'Watch',Watch),patch.object(c,'audit',side_effect=lambda r:dict(world_sizes=worlds[r.name])),\
             patch.object(c,'wait_devices',return_value=True),patch.object(c,'ready_devices',return_value=True),\
             patch.object(c,'complete',side_effect=complete),patch.object(c,'launch',side_effect=launch),\
             patch.object(c,'validate_dual',side_effect=validate):
            if mode=='failure':
                try:c.main()
                except RuntimeError as e:assert str(e)=='training failed'
                else:raise AssertionError('failure ignored')
                assert not any(n==names[1] for n,_,_ in events)
            else:
                c.main();s=c.read(root/'status.json')
                if mode=='pause':assert s['stage']=='paused' and not done
                else:assert s['stage']=='complete' and done==set(names)
        if mode=='busy':assert not any(w==2 for _,_,w in events)
        if mode=='migrate':
            assert events.index((names[0],'validate-actual',2))<events.index((names[0],'train-dual',2))
            assert events.index((names[1],'validate-smoke',2))<events.index((names[1],'train-dual',2))
        if mode=='stage_boundary':
            assert (names[0],'train-single',1) in events and (names[1],'train-dual',2) in events
        return dict(mode=mode,passed=True,events=events)


if __name__=='__main__':
    # A paused two-rank checkpoint can resume on the available single card,
    # then return to two ranks after the existing validation gate.
    for world in (1,2):
        cmd=c.training_command(world)
        assert '--allow-world-size-change' in cmd
        assert ('--nproc_per_node=2' in cmd)==(world==2)
    detection();rows=[workflow(x) for x in ('busy','migrate','stage_boundary','pause','failure')]
    c.write(OUT/'controller-tests.json',dict(complete=True,hidden_process_memory_guard=True,
            idle_window_reset=True,missing_gpu_blocks=True,scenarios=rows))
    print('Controller GPU visibility, idle-window, migration, stage order, pause and failure tests passed')
