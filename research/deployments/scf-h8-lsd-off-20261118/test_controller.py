"""CPU-only tests of reservations, persistent polling and actual orchestration."""
import json,os,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import controller as g
c=g.c

def card(mem=1,util=0):return dict(memory_mib=mem,utilization=util,pids=[])

class Tests(unittest.TestCase):
    def test_idle_window_resets_and_reservations_block_render_gaps(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(g,'ROOT',Path(tmp)),patch.object(g,'lease_free',return_value=True):
            plan=dict(check_interval_seconds=60,continuous_idle_seconds=600,gpu0_uuid=g.GPU1)
            w=g.Watch(plan)
            for t,busy,reserved,expected in [(0,True,False,False),(60,False,True,False),
                    (700,False,True,False),(760,False,False,False),(1359,False,False,False),
                    (1360,False,False,True),(1420,True,False,False),(1480,False,False,False),(2080,False,False,True)]:
                cards={g.GPU0:card(5000,100),g.GPU1:card(1326,100) if busy else card()}
                with patch.object(g.time,'monotonic',return_value=t),patch.object(c,'snapshot',return_value=cards),patch.object(g,'reserved',side_effect=lambda u:reserved if u==g.GPU1 else False):
                    self.assertEqual(w.poll(force=True),expected)
                    self.assertNotIn(g.GPU0,w.ready_cards)
            with patch.object(c,'snapshot',side_effect=RuntimeError('telemetry unavailable')),patch.object(g,'reserved',return_value=False):
                self.assertFalse(w.poll(force=True));self.assertEqual(w.ready_cards,[])

    def test_quality_and_h16_ownership(self):
        with tempfile.TemporaryDirectory() as tmp:
            q=Path(tmp)/'quality';h=Path(tmp)/'h16';q.mkdir();h.mkdir()
            c.write(q/'supervisor.json',dict(quality_state='running',pid=os.getpid(),quality_pid=os.getpid()))
            c.write(h/'status.json',dict(stage='train-single',pid=os.getpid()))
            with patch.object(g,'QUALITY',q),patch.object(g,'H16',h):
                self.assertTrue(g.reserved(g.GPU0));self.assertTrue(g.reserved(g.GPU1))
                (q/'GPU_RELEASED').touch();self.assertFalse(g.reserved(g.GPU1))
                c.write(h/'status.json',dict(stage='complete',pid=os.getpid()));self.assertFalse(g.reserved(g.GPU0))

    def test_device_leases(self):
        import fcntl
        with tempfile.TemporaryDirectory() as tmp,patch.object(g,'LEASES',Path(tmp)),patch.object(g,'HELD',{}):
            f=(Path(tmp)/(g.GPU0+'.lock')).open('a');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            self.assertFalse(g.claim(g.GPU0));self.assertTrue(g.claim(g.GPU1))
            g.release(g.GPU1);f.close();self.assertTrue(g.claim(g.GPU0));g.release(g.GPU0)

    def test_polling_continues_after_training_starts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);run=root/'h8-lsd-off';(run/'logs').mkdir(parents=True);(run/'tmp').mkdir()
            class Process:
                pid=42;returncode=0
                def __init__(self,*a,**kw):self.count=0
                def poll(self):self.count+=1;return None if self.count<=3 else 0
            class Watch:
                count=0
                def poll(self):self.count+=1;return self.count>=2
            w=Watch();plan=dict(gpu_uuid=[g.GPU0,g.GPU1],tmp_dirs={run.name:str(run/'tmp')})
            # tempfile path is short enough for the multiprocessing socket limit.
            with patch.object(c,'ROOT',root),patch.object(c,'STOP',False),patch.object(c.subprocess,'Popen',Process),patch.object(c.time,'sleep'):
                c.launch(['fake-trainer'],run,1,plan,w,'train-single',auto_switch=True)
            self.assertEqual(w.count,3);self.assertTrue((run/'AUTO_DUAL_AFTER_EPOCH').exists())

    def workflow(self,initial):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);run=root/'h8-lsd-off';(run/'audits').mkdir(parents=True);(run/'results').mkdir()
            c.write(root/'execution-sources.json',{})
            c.write(root/'plan.json',dict(gpu_uuid=[g.GPU0,g.GPU1],gpu0_uuid=g.GPU1,check_interval_seconds=60,continuous_idle_seconds=600))
            for name in ['model-tests','data']:c.write(run/f'audits/{name}.json',dict(complete=True))
            events=[];done=[False];trained=[False]
            class Watch:
                latest={}
                def __init__(self,plan):self.plan=plan;self.ready_cards=list(initial)
                def poll(self,force=False):
                    if trained[0]:self.ready_cards=[g.GPU0,g.GPU1]
                    return self.plan['gpu0_uuid'] in self.ready_cards
            def launch(cmd,r,world,plan,watch,label,auto_switch=False):
                events.append((label,world,plan['gpu_uuid'][0]))
                if label=='train-single':
                    self.assertTrue(auto_switch);trained[0]=True
                    (run/'AUTO_DUAL_AFTER_EPOCH').touch();(run/'results/latest.training.pth').touch()
                elif label=='train-dual':done[0]=True;c.write(run/'results/status.json',dict(checkpoint_sha256='final'))
                elif label=='evaluate':
                    d=run/'evaluation/epoch-2000';d.mkdir(parents=True)
                    c.write(d/'summary.json',dict(complete=True,results={x:{} for x in ['kitchen','oldnoise','newnoise','newpose']},protocol=dict(checkpoint=dict(sha256='final'))))
            def validate(r,plan,watch,actual):events.append(('validate-actual' if actual else 'validate-smoke',2,plan['gpu_uuid'][0]))
            with patch.object(g,'ROOT',root),patch.object(g,'RUN',run),patch.object(c,'ROOT',root),patch.object(c,'STOP',False),\
                 patch.object(g,'Watch',Watch),patch.object(g,'claim',return_value=True),patch.object(g,'preflight',return_value=True),\
                 patch.object(c,'ready_devices',return_value=True),patch.object(c,'wait_devices',return_value=True),\
                 patch.object(c,'audit',return_value=dict(world_sizes=[1,2])),patch.object(c,'complete',side_effect=lambda _:done[0]),\
                 patch.object(c,'launch',side_effect=launch),patch.object(c,'validate_dual',side_effect=validate):
                g.main()
            self.assertEqual(c.read(root/'status.json')['stage'],'complete')
            self.assertTrue(all(e[2]==initial[0] for e in events))
            if len(initial)==1:
                self.assertEqual([e[0] for e in events],['train-single','validate-actual','train-dual','evaluate'])
            else:self.assertEqual([e[0] for e in events],['validate-smoke','train-dual','evaluate'])

    def test_free_gpu0_then_gpu1(self):self.workflow([g.GPU0])
    def test_free_gpu1_then_gpu0(self):self.workflow([g.GPU1])
    def test_both_free_before_formal_training(self):self.workflow([g.GPU0,g.GPU1])

if __name__=='__main__':unittest.main()
