import multiprocessing as mp
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch
import gpu_dispatch as broker
from reference_pool import lock
import adaptive_run
import run as jobs

def take(root, scene, kind, release):
    with patch.object(broker,'ROOT',root), patch.object(broker,'slot',lambda c:root/'devices'/c):
        with broker.claim(scene,root/scene,kind):
            (root/f'{scene}.started').touch()
            release.wait()

def until(predicate):
    for _ in range(250):
        if predicate():return
        time.sleep(.04)
    raise AssertionError('workers did not reach expected state')

class GlobalDispatchTest(unittest.TestCase):
    def test_both_queues_and_stealing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            ctx=mp.get_context('spawn')
            refs=ctx.Event();metrics=ctx.Event()
            children=[]
            try:
                with lock(root/'dispatch.lock'):
                    for kind,count,event in [('reference',3,refs),('metrics',4,metrics)]:
                        for i in range(count):
                            p=ctx.Process(target=take,args=(root,kind+str(i),kind,event))
                            p.start();children.append(p)
                    until(lambda:len(list((root/'waiting').glob('*.json')))==7)
                until(lambda:len(list(root.glob('*.started')))==3)
                self.assertEqual(len(list(root.glob('metrics*.started'))),1)
                refs.set()
                until(lambda:len(list(root.glob('metrics*.started')))==3)
                self.assertEqual(len(list(root.glob('reference*.started'))),3)
                metrics.set()
                for p in children:
                    p.join(10)
                    self.assertEqual(p.exitcode,0)
                self.assertFalse(list((root/'running').glob('*.json')))
            finally:
                refs.set();metrics.set()
                for p in children:
                    if p.is_alive():p.terminate()
                    p.join()

    def test_all_references_can_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);ctx=mp.get_context('spawn');release=ctx.Event()
            ps=[ctx.Process(target=take,args=(root,str(i),'reference',release)) for i in range(3)]
            try:
                for p in ps:p.start()
                until(lambda:len(list(root.glob('*.started')))==3)
            finally:
                release.set()
                for p in ps:p.join(10)
            self.assertTrue(all(p.exitcode==0 for p in ps))

    def test_metrics_require_full_scene_receipt(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ,VR_GLOBAL_DISPATCH='1',VR_JOB_KIND='metrics'):
            root=Path(tmp)
            with patch.object(jobs,'OUT',root), self.assertRaisesRegex(RuntimeError,'accepted scene'):
                jobs.job(root/'unit',['/bin/false'])

    def test_missing_dynamic_window_cannot_freeze(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            def file(name,value):
                path=root/name;adaptive_run.write(path,value);return str(path)
            numerical=file('static',dict(reference_acceptance=dict(passed=True)))
            static=dict(numerical=numerical,video=file('video',dict(reference_stable=True)))
            entry=dict(numerical=file('lateral',dict(reference_acceptance=dict(passed=False))),reference_sufficient=True)
            with patch.object(adaptive_run,'OUT',root),self.assertRaises(AssertionError):
                adaptive_run.freeze_references(static,{'lateral':entry})
            self.assertFalse((root/'references-accepted.json').exists())

if __name__=='__main__':unittest.main()
