import copy,tempfile,unittest
from unittest.mock import patch
from mono_ft_pt import *
import evaluate

class BaselineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)
        cls.net=load_baseline()
        cls.saved=torch.load(REGISTRY['weights']['path'],map_location='cpu',weights_only=True)

    def test_independent_baseline_identity_and_strict_keys(self):
        for other in ('mono-ft','mono-ft-on','mono-ft-off'):
            with self.assertRaises(KeyError):load_baseline(other)
        damaged=dict(self.saved,model_state=dict(self.saved['model_state']))
        damaged['model_state'].pop(next(iter(damaged['model_state'])))
        with self.assertRaises(RuntimeError):strict_restore(copy.deepcopy(self.net),damaged)
        damaged=dict(self.saved,model_state=dict(self.saved['model_state']))
        damaged['model_state']['unexpected_tensor']=torch.zeros(1)
        with self.assertRaises(RuntimeError):strict_restore(copy.deepcopy(self.net),damaged)

    def test_noisy_exposure_and_no_training_pu_clamp(self):
        rng=np.random.default_rng(42)
        noisy=rng.uniform(.01,3,(2,3,64,64)).astype(np.float32)
        noisy[1]*=12;noisy[0,:,0,0]=1e8
        alb=rng.uniform(-.5,1.5,noisy.shape).astype(np.float32)
        normal=rng.uniform(-2,2,noisy.shape).astype(np.float32)
        x,e,eyes=prepare_input(noisy,alb,normal)
        expected_e,expected_eyes=official.pair_exposure(noisy)
        self.assertEqual(e,expected_e);self.assertEqual(eyes,expected_eyes)
        expected=torch.cat((official.PUTransferFunction().forward(torch.from_numpy(noisy)*e),
            torch.from_numpy(np.clip(alb,0,1)),torch.from_numpy(np.clip(normal,-1,1)*.5+.5)),1)[None]
        self.assertTrue(torch.equal(x,expected))
        self.assertGreater(float(x[0,:,:3].max()),1.,'HDR highlights must not get the training PU max clamp')
        with self.assertRaises(ValueError):prepare_input(np.clip(noisy,0,10000).astype(np.float16),alb,normal)

    def test_paired_forward_has_independent_eyes_at_fixed_exposure(self):
        x=torch.rand((1,2,9,64,64),generator=torch.Generator().manual_seed(7))
        with torch.inference_mode():
            a=self.net(x,None)
            reference=torch.stack([self.net.network(x[:,eye]) for eye in range(2)],1)
            torch.testing.assert_close(a,reference,rtol=1e-5,atol=1e-6)
            changed=x.clone();changed[:,1]=0;b=self.net(changed,None)
            self.assertTrue(torch.equal(a[:,0],b[:,0]));self.assertTrue(torch.isfinite(a).all())
            self.assertEqual(a.shape,(1,2,3,64,64))
            self.assertTrue(torch.isfinite(infer(self.net,x,2.)).all())

    def test_training_cache_cannot_replace_missing_raw(self):
        sample=evaluate.cohort()[0][0]
        with tempfile.TemporaryDirectory(dir=REGISTRY['runtime']+'/tmp') as temp:
            folder=evaluate.raw_folder(temp,sample);folder.mkdir(parents=True)
            np.save(folder/'input.npy',np.zeros((2,9,8,8),np.float16))
            write(folder/'state.json',dict(exposure=1.,exposure_source='reference',color_cache='input.npy'))
            with self.assertRaises(FileNotFoundError):evaluate.authenticated_raw(sample,temp)

    def test_raw_provenance_rejects_a_different_sample(self):
        sample=evaluate.cohort()[0][0]
        with tempfile.TemporaryDirectory(dir=REGISTRY['runtime']+'/tmp') as temp:
            folder=evaluate.raw_folder(temp,sample);folder.mkdir(parents=True)
            wrong=dict(sample,seed=sample['seed']+100)
            write(folder/'complete.json',dict(complete=True,sample=wrong,outputs=[]))
            with self.assertRaises(AssertionError):evaluate.authenticated_raw(sample,temp)

    def test_authenticated_raw_relocation_eye_order_and_corruption(self):
        sample=evaluate.cohort()[0][0]
        with tempfile.TemporaryDirectory(dir=REGISTRY['runtime']+'/tmp') as temp:
            folder=evaluate.raw_folder(temp,sample);folder.mkdir(parents=True);recs=[]
            for eye in range(2):
                a=np.full((8,16,4),eye+1,dtype='<f4');a[...,3]=99
                p=folder/f'eye_{eye}_0.raw';a.tofile(p)
                rec=record(p);rec['path']=str(Path(sample['raw'])/p.name);recs.append(rec)
            write(folder/'complete.json',dict(complete=True,sample=sample,outputs=recs))
            with patch.object(evaluate,'HEIGHT',8),patch.object(evaluate,'WIDTH',16):
                pair,_=evaluate.authenticated_raw(sample,temp)
                self.assertEqual(pair.shape,(2,3,8,16))
                self.assertTrue((pair[0]==1).all());self.assertTrue((pair[1]==2).all())
                p=folder/'eye_0_0.raw';b=bytearray(p.read_bytes());b[0]^=1;p.write_bytes(b)
                with self.assertRaises(AssertionError):evaluate.authenticated_raw(sample,temp)

    def test_missing_raw_blocks_evaluation_before_model_or_gpu_use(self):
        with patch.object(evaluate,'preflight',return_value={'complete':False}),patch.object(evaluate,'load_baseline') as load,patch.object(evaluate.torch.cuda,'is_available') as gpu:
            with self.assertRaises(FileNotFoundError):evaluate.evaluate('/missing/raw','cuda:0')
            load.assert_not_called();gpu.assert_not_called()

if __name__=='__main__':unittest.main()
