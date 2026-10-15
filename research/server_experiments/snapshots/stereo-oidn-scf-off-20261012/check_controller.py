"""Mock-only scheduler checks: no GPU launches or changes to other queues."""
import tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import controller as c

class Tests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(dir=c.P/'tmp');self.root=Path(self.temp.name)
        self.patch=patch.object(c,'P',self.root);self.patch.start()
    def tearDown(self):self.patch.stop();self.temp.cleanup()
    def approve(self):c.write(self.root/'audits/approved.json',dict(complete=True,files={}))
    def milestone(self):
        cp=self.root/'weights.pth';cp.write_bytes(b'weights')
        full=self.root/'full.training.pth';full.write_bytes(b'fullstate')
        c.write(self.root/'results/scf-off/milestones/epoch-2000.json',dict(stage='complete',epoch=2000,
            checkpoint=str(cp),checkpoint_sha256=c.hashlib.sha256(cp.read_bytes()).hexdigest(),
            training_checkpoint=dict(path=str(full),sha256=c.hashlib.sha256(full.read_bytes()).hexdigest())))
    def test_preflight_gate(self):
        with patch.object(c,'launch') as launch:c.tick();launch.assert_not_called()
    def test_initial_train(self):
        self.approve()
        with patch.object(c,'available',return_value=True),patch.object(c,'launch',return_value=7) as launch:
            c.tick();launch.assert_called_once_with('train-2000',1)
    def test_both_gpus_needed(self):
        self.approve()
        with patch.object(c,'available',return_value=False),patch.object(c,'launch') as launch:c.tick();launch.assert_not_called()
    def test_no_test_before_final(self):
        self.approve();c.write(self.root/'results/scf-off/status.json',dict(stage='complete',epoch=1999))
        with patch.object(c,'available',return_value=True),patch.object(c,'launch',return_value=7) as launch:
            c.tick();launch.assert_called_once_with('train-2000',1)
    def test_test_after_final(self):
        self.approve();self.milestone()
        with patch.object(c,'available',return_value=True),patch.object(c,'launch',return_value=7) as launch:
            c.tick();launch.assert_called_once_with('evaluate-2000',1)
    def test_live_worker_blocks(self):
        self.approve();self.milestone();c.write(self.root/'jobs/train-2000.json',dict(stage='running',attempt=1,pid=9))
        with patch.object(c,'alive',return_value=True),patch.object(c,'launch') as launch:c.tick();launch.assert_not_called()
    def test_pause(self):
        self.approve();(self.root/'PAUSED').touch()
        with patch.object(c,'launch') as launch:c.tick();launch.assert_not_called()
    def test_unknown_failure_blocks(self):
        self.approve();c.write(self.root/'jobs/train-2000.json',dict(stage='blocked',attempt=1,pid=9))
        with patch.object(c,'alive',return_value=False),patch.object(c,'launch') as launch:c.tick();launch.assert_not_called()
    def test_full_state_hash(self):
        self.milestone();(self.root/'full.training.pth').write_bytes(b'bad')
        self.assertFalse(c.complete('train-2000'))
    def test_final_test_checkpoint_binding(self):
        self.approve();self.milestone();m=c.read(self.root/'results/scf-off/milestones/epoch-2000.json')
        f=self.root/'evaluation/epoch-2000/results-summary.json'
        c.write(f,dict(complete=True,epoch=2000,checkpoint=dict(sha256='bad')))
        self.assertFalse(c.complete('evaluate-2000'))
        c.write(f,dict(complete=True,epoch=2000,checkpoint=dict(sha256=m['checkpoint_sha256'])))
        with patch.object(c,'launch') as launch:
            c.tick();launch.assert_not_called();self.assertEqual(c.read(self.root/'queue-status.json')['stage'],'complete')

if __name__=='__main__':
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    assert result.wasSuccessful()
    c.write(c.P/'audits/controller-check.json',dict(complete=True,tests=result.testsRun,failures=0))
