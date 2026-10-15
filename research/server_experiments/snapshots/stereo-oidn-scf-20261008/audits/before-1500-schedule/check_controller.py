"""No GPU or process mutation: mock scheduler transitions and restart guards."""
import tempfile,json,unittest
from pathlib import Path
from unittest.mock import patch
import controller as c
class Tests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(dir=c.P/'tmp');self.root=Path(self.temp.name)
        self.patch=patch.object(c,'P',self.root);self.patch.start()
    def tearDown(self):self.patch.stop();self.temp.cleanup()
    def approve(self):c.write(self.root/'audits/approved.json',dict(complete=True,files={}))
    def test_barrier(self):
        with patch.object(c,'launch') as launch:c.tick();launch.assert_not_called()
    def test_both_gpus_required(self):
        self.approve()
        with patch.object(c,'available',return_value=False),patch.object(c,'launch') as launch:
            c.tick();launch.assert_not_called()
    def test_train_first(self):
        self.approve()
        with patch.object(c,'available',return_value=True),patch.object(c,'launch',return_value=7) as launch:
            c.tick();launch.assert_called_once_with('train',1)
    def test_eval_only_final(self):
        self.approve();c.write(self.root/'results/scf-on/status.json',dict(stage='complete',epoch=1999))
        with patch.object(c,'available',return_value=True),patch.object(c,'launch',return_value=7) as launch:
            c.tick();launch.assert_called_once_with('train',1)
        c.write(self.root/'results/scf-on/status.json',dict(stage='complete',epoch=2000))
        with patch.object(c,'available',return_value=True),patch.object(c,'launch',return_value=7) as launch:
            c.tick();launch.assert_called_once_with('evaluate',1)
    def test_running_not_duplicated(self):
        self.approve();c.write(self.root/'jobs/train.json',dict(stage='running',attempt=1,pid=9))
        with patch.object(c,'alive',return_value=True),patch.object(c,'launch') as launch:
            c.tick();launch.assert_not_called()
    def test_unknown_failure_blocks(self):
        self.approve();c.write(self.root/'jobs/train.json',dict(stage='blocked',attempt=1,pid=9))
        with patch.object(c,'alive',return_value=False),patch.object(c,'launch') as launch:
            c.tick();launch.assert_not_called()
if __name__=='__main__':
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    assert result.wasSuccessful()
    c.write(c.P/'audits/controller-check.json',dict(complete=True,tests=result.testsRun,failures=0))
