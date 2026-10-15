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
    def milestone(self,epoch):
        cp=self.root/f'{epoch}.pth';cp.write_bytes(f'weights{epoch}'.encode())
        full=self.root/f'{epoch}.training.pth';full.write_bytes(f'fullstate{epoch}'.encode())
        c.write(self.root/'results/scf-on/milestones'/f'epoch-{epoch:04d}.json',dict(
            stage='complete' if epoch==2000 else 'paused_for_evaluation',epoch=epoch,checkpoint=str(cp),
            checkpoint_sha256=c.hashlib.sha256(cp.read_bytes()).hexdigest(),
            training_checkpoint=dict(path=str(full),sha256=c.hashlib.sha256(full.read_bytes()).hexdigest())))
    def evaluation(self,epoch):
        m=c.read(self.root/'results/scf-on/milestones'/f'epoch-{epoch:04d}.json')
        c.write(self.root/'evaluation'/f'epoch-{epoch:04d}'/'results-summary.json',dict(
            complete=True,epoch=epoch,checkpoint=dict(sha256=m['checkpoint_sha256'])))
    def expect_phase(self,phase):
        with patch.object(c,'available',return_value=True),patch.object(c,'launch',return_value=7) as launch:
            c.tick();launch.assert_called_once_with(phase,1)
    def test_barrier(self):
        with patch.object(c,'launch') as launch:c.tick();launch.assert_not_called()
    def test_both_gpus_required(self):
        self.approve()
        with patch.object(c,'available',return_value=False),patch.object(c,'launch') as launch:
            c.tick();launch.assert_not_called()
    def test_train_first(self):
        self.approve()
        with patch.object(c,'available',return_value=True),patch.object(c,'launch',return_value=7) as launch:
            c.tick();launch.assert_called_once_with('train-1500',1)
    def test_eval_only_final(self):
        self.approve();c.write(self.root/'results/scf-on/status.json',dict(stage='complete',epoch=1499))
        self.expect_phase('train-1500')
        self.milestone(1500);self.expect_phase('evaluate-1500')
        self.evaluation(1500);self.expect_phase('train-2000')
        self.milestone(2000);self.expect_phase('evaluate-2000')
        self.evaluation(2000)
        with patch.object(c,'launch') as launch:
            c.tick();launch.assert_not_called();self.assertEqual(c.read(self.root/'queue-status.json')['stage'],'complete')
    def test_running_not_duplicated(self):
        self.approve();c.write(self.root/'jobs/train-1500.json',dict(stage='running',attempt=1,pid=9))
        with patch.object(c,'alive',return_value=True),patch.object(c,'launch') as launch:
            c.tick();launch.assert_not_called()
    def test_unknown_failure_blocks(self):
        self.approve();c.write(self.root/'jobs/train-1500.json',dict(stage='blocked',attempt=1,pid=9))
        with patch.object(c,'alive',return_value=False),patch.object(c,'launch') as launch:
            c.tick();launch.assert_not_called()
    def test_eval_failure_never_resumes_training(self):
        self.approve();self.milestone(1500)
        c.write(self.root/'jobs/evaluate-1500.json',dict(stage='blocked',attempt=1,pid=9))
        with patch.object(c,'alive',return_value=False),patch.object(c,'launch') as launch:
            c.tick();launch.assert_not_called();self.assertEqual(c.read(self.root/'queue-status.json')['phase'],'evaluate-1500')
    def test_old_or_wrong_eval_not_reused(self):
        self.approve();self.milestone(1500);self.evaluation(1500)
        f=self.root/'evaluation/epoch-1500/results-summary.json';s=c.read(f);s['checkpoint']['sha256']='wrong';c.write(f,s)
        self.expect_phase('evaluate-1500')
    def test_pause_marker(self):
        self.approve();(self.root/'PAUSED').touch()
        with patch.object(c,'launch') as launch:c.tick();launch.assert_not_called()
    def test_live_previous_phase_blocks_next(self):
        self.approve();self.milestone(1500)
        c.write(self.root/'jobs/train-1500.json',dict(stage='running',attempt=1,pid=9))
        with patch.object(c,'alive',return_value=True),patch.object(c,'launch') as launch:c.tick();launch.assert_not_called()
    def test_corrupt_full_state_blocks_eval(self):
        self.approve();self.milestone(1500);(self.root/'1500.training.pth').write_bytes(b'corrupt')
        self.assertFalse(c.complete('train-1500'))
    def test_both_gpus_required_for_eval(self):
        self.approve();self.milestone(1500)
        with patch.object(c,'available',return_value=False),patch.object(c,'launch') as launch:c.tick();launch.assert_not_called()
if __name__=='__main__':
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    assert result.wasSuccessful()
    c.write(c.P/'audits/controller-stages-check.json',dict(complete=True,tests=result.testsRun,failures=0))
