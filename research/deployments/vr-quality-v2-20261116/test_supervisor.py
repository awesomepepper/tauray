"""CPU-only scheduler scenarios; no CUDA contexts or training processes."""
import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import guardian as g

class Done(Exception):pass
class TestSupervisor(unittest.TestCase):
    def test_explicit_training_hold_keeps_both_idle_cards_paused(self):
        with tempfile.TemporaryDirectory(dir='/ssd8/syq') as tmp:
            out=Path(tmp)/'out';q=Path(tmp)/'queue';out.mkdir();(q/'h16-off').mkdir(parents=True)
            (q/'PAUSE').touch();(q/'h16-off/PAUSE_AFTER_EPOCH').touch()
            (out/'training-hold.json').write_text(json.dumps(dict(hold=True)))
            clock=[1000]
            cards={u:dict(index=i,memory_mib=1,utilization=0,pids=[]) for i,u in enumerate((g.GPU0,g.GPU1))}
            def sleep(seconds):
                clock[0]+=seconds
                if clock[0]>1840:raise Done()
            with patch.object(g,'OUT',out),patch.object(g,'QUEUE',q),patch.object(g.c,'snapshot',return_value=cards),patch.object(g.time,'time',side_effect=lambda:clock[0]),patch.object(g.time,'sleep',side_effect=sleep),patch.object(g.subprocess,'Popen') as launch:
                with self.assertRaises(Done):g.main()
                launch.assert_not_called()
            self.assertTrue((q/'PAUSE').exists())
            self.assertEqual(json.loads((out/'supervisor.json').read_text())['training_state'],'paused_for_quality_priority')

    def test_hidden_process_occupancy(self):
        self.assertFalse(g.c.idle({g.GPU0:dict(memory_mib=4560,utilization=0,pids=[])},g.GPU0))
        self.assertFalse(g.c.idle({g.GPU0:dict(memory_mib=1,utilization=40,pids=[])},g.GPU0))
        self.assertFalse(g.c.idle({},g.GPU0))

    def test_quality_exit_does_not_stop_monitor_or_resume_early(self):
        with tempfile.TemporaryDirectory(dir='/ssd8/syq') as tmp:
            root=Path(tmp);out=root/'out';q=root/'queue';out.mkdir();(q/'h16-off').mkdir(parents=True)
            (q/'PAUSE').touch();(q/'h16-off/PAUSE_AFTER_EPOCH').touch()
            (out/'quality-request.json').write_text(json.dumps(dict(argv=['fake-quality'])))
            clock=[1000];launches=[]
            class Process:
                def __init__(self,kind):self.kind=kind;self.pid=123;self.returncode=0
                def poll(self):return 0 if self.kind=='quality' and clock[0]>=1120 else None
            def popen(argv,**kw):
                kind='quality' if argv==['fake-quality'] else 'training';launches.append((clock[0],kind,argv));return Process(kind)
            def sleep(seconds):
                clock[0]+=seconds
                if clock[0]>1840:raise Done()
            cards={g.GPU0:dict(index=0,memory_mib=4560,utilization=0,pids=[]),g.GPU1:dict(index=1,memory_mib=1,utilization=0,pids=[])}
            with patch.object(g,'OUT',out),patch.object(g,'QUEUE',q),patch.object(g.c,'snapshot',return_value=cards),patch.object(g.time,'time',side_effect=lambda:clock[0]),patch.object(g.time,'sleep',side_effect=sleep),patch.object(g.subprocess,'Popen',side_effect=popen):
                with self.assertRaises(Done):g.main()
            rows=[json.loads(s) for s in (out/'gpu-checks.jsonl').read_text().splitlines()]
            self.assertGreater(len([r for r in rows if r['quality_state']=='complete']),10)
            trains=[x for x in launches if x[1]=='training'];self.assertEqual(len(trains),1)
            self.assertEqual(trains[0][0],1720);self.assertEqual(trains[0][2][-1],g.GPU1)
            self.assertFalse((q/'PAUSE').exists())

    def test_either_free_gpu_and_dual_reservation(self):
        original_read=g.c.read;original_idle=g.c.idle
        plan=original_read(g.QUEUE/'plan.json')
        cards={u:dict(index=i,memory_mib=1,utilization=0,pids=[]) for i,u in enumerate((g.GPU0,g.GPU1))}
        def check():
            p=g.c.read(g.QUEUE/'plan.json')
            self.assertEqual(p['gpu_uuid'],[g.GPU0,g.GPU1]);self.assertEqual(p['global_pair_batch'],8)
            self.assertTrue(g.c.idle(cards,g.GPU0));self.assertFalse(g.c.idle(cards,g.GPU1))
            with patch.object(g,'reserved',return_value=False):self.assertTrue(g.c.idle(cards,g.GPU1))
        try:
            with patch.object(g.c,'main',side_effect=check),patch.object(g,'reserved',return_value=True):g.wrap(g.GPU0)
        finally:g.c.read=original_read;g.c.idle=original_idle

if __name__=='__main__':unittest.main()
